"""Thor 统一内存权重 bank;槽位切换只更新元素偏移,不复制 LoRA 权重."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import torch

from multi_lora.pool import LoRAMemoryPool
from multi_lora.weights import AdapterWeights


@dataclass(frozen=True)
class ThorWeightView:
    """一个 module 的 A 或 B 在共享 bank 中的寻址信息."""

    bank: torch.Tensor
    slot_offsets: torch.Tensor
    shape: Tuple[int, int]


class _ThorWeightBank:
    """所有 adapter 共用一块 pinned bank,每个 module 持有一张槽位偏移视图."""

    def __init__(
        self,
        max_loras_per_batch: int,
        max_lora_rank: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> None:
        self.max_loras_per_batch = max_loras_per_batch
        self.max_lora_rank = max_lora_rank
        self.device = device
        self.dtype = dtype
        self._weights: Dict[int, AdapterWeights] = {}
        self._module_dims: Dict[str, Tuple[int, int]] = {}
        self._finalized = False
        self._bank: torch.Tensor | None = None
        self._adapter_offsets: Dict[int, Dict[str, Tuple[int, int]]] = {}
        self._offset_table_cpu: torch.Tensor | None = None
        self._offset_table_device: torch.Tensor | None = None
        self._views: Dict[str, Tuple[ThorWeightView, ThorWeightView]] = {}

    def ensure(self, weights: AdapterWeights) -> None:
        """登记 adapter 与 module 形状;finalize 后不接受新 adapter."""
        if self._finalized:
            if id(weights) not in self._weights:
                raise RuntimeError("Thor bank 已固定,请在首次 forward 前注册全部 adapter")
            return
        self._weights[id(weights)] = weights
        for module_key, (a_weight, b_weight) in weights.modules.items():
            dims = (int(a_weight.shape[1]), int(b_weight.shape[0]))
            previous_dims = self._module_dims.setdefault(module_key, dims)
            if previous_dims != dims:
                raise ValueError(f"module {module_key!r} 的输入输出形状不一致")

    def finalize(self) -> None:
        """注册结束后拼一次共享 bank,并释放原来的散张量."""
        if self._finalized:
            return
        module_keys = list(self._module_dims)
        adapter_offsets: Dict[int, Dict[str, Tuple[int, int]]] = {}
        total_elements = 0
        for weights in self._weights.values():
            rank = weights.rank
            offsets: Dict[str, Tuple[int, int]] = {}
            for module_key in module_keys:
                input_dim, _ = self._module_dims[module_key]
                offsets[module_key] = (total_elements, 0)
                total_elements += rank * input_dim
            for module_key in module_keys:
                _, output_dim = self._module_dims[module_key]
                a_offset, _ = offsets[module_key]
                offsets[module_key] = (a_offset, total_elements)
                total_elements += output_dim * rank
            adapter_offsets[id(weights)] = offsets

        use_pinned_memory = self.device.type == "cuda"
        bank = torch.empty(
            total_elements, dtype=self.dtype, pin_memory=use_pinned_memory
        )
        for weights in self._weights.values():
            offsets = adapter_offsets[id(weights)]
            for module_key in module_keys:
                input_dim, output_dim = self._module_dims[module_key]
                a_offset, b_offset = offsets[module_key]
                a_numel = weights.rank * input_dim
                b_numel = output_dim * weights.rank
                module_weights = weights.modules.get(module_key)
                if module_weights is None:
                    bank[a_offset : a_offset + a_numel].zero_()
                    bank[b_offset : b_offset + b_numel].zero_()
                    continue
                a_weight, b_weight = module_weights
                bank[a_offset : a_offset + a_numel].copy_(
                    a_weight.reshape(-1).to(dtype=self.dtype)
                )
                bank[b_offset : b_offset + b_numel].copy_(
                    b_weight.reshape(-1).to(dtype=self.dtype)
                )

        offset_table_cpu = torch.zeros(
            (2, len(module_keys), self.max_loras_per_batch),
            dtype=torch.int64,
            pin_memory=use_pinned_memory,
        )
        offset_table_device = offset_table_cpu.to(self.device)
        views: Dict[str, Tuple[ThorWeightView, ThorWeightView]] = {}
        for module_index, module_key in enumerate(module_keys):
            input_dim, output_dim = self._module_dims[module_key]
            views[module_key] = (
                ThorWeightView(
                    bank=bank,
                    slot_offsets=offset_table_device[0, module_index],
                    shape=(self.max_lora_rank, input_dim),
                ),
                ThorWeightView(
                    bank=bank,
                    slot_offsets=offset_table_device[1, module_index],
                    shape=(output_dim, self.max_lora_rank),
                ),
            )

        self._bank = bank
        self._adapter_offsets = adapter_offsets
        self._offset_table_cpu = offset_table_cpu
        self._offset_table_device = offset_table_device
        self._views = views
        self._finalized = True
        for weights in self._weights.values():
            weights.modules = {}
            weights.flattened = True

    def write_many(self, pairs) -> None:
        """换入只更新槽位偏移;整表一次拷贝,不搬运任何 LoRA 权重."""
        if not pairs:
            return
        if not self._finalized:
            raise RuntimeError("Thor bank 尚未 finalize")
        assert self._offset_table_cpu is not None
        assert self._offset_table_device is not None
        module_keys = list(self._module_dims)
        for slot, weights in pairs:
            offsets = self._adapter_offsets[id(weights)]
            for module_index, module_key in enumerate(module_keys):
                a_offset, b_offset = offsets[module_key]
                self._offset_table_cpu[0, module_index, slot] = a_offset
                self._offset_table_cpu[1, module_index, slot] = b_offset
        self._offset_table_device.copy_(self._offset_table_cpu)

    def wait_load(self) -> None:
        """偏移表使用同步拷贝,无需等待权重装载流."""

    def get(self, module_key: str) -> Tuple[ThorWeightView, ThorWeightView]:
        if not self._finalized:
            raise RuntimeError("Thor bank 尚未 finalize")
        if module_key not in self._views:
            raise KeyError(f"module {module_key!r} not in Thor bank")
        return self._views[module_key]


class ThorLoRAMemoryPool(LoRAMemoryPool):
    """复用槽位与 LRU 调度,替换掉 GPU 权重池和权重拷贝链路."""

    # 例:["a","b"] 换成 ["c",None] 时只更新槽位偏移,共享 bank 的内容和地址不变
    def __init__(
        self,
        max_loras_per_batch: int,
        max_lora_rank: int,
        device: torch.device,
        dtype: torch.dtype = torch.float16,
        eviction_policy: str = "lru",
    ) -> None:
        super().__init__(
            max_loras_per_batch=max_loras_per_batch,
            max_lora_rank=max_lora_rank,
            device=device,
            dtype=dtype,
            eviction_policy=eviction_policy,
        )
        self.buffers = _ThorWeightBank(
            max_loras_per_batch=max_loras_per_batch,
            max_lora_rank=max_lora_rank,
            device=device,
            dtype=dtype,
        )

    def finalize(self) -> None:
        self.buffers.finalize()

    def get_slot_weights(
        self, slot: int, module_key: str
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """返回共享 bank 中的 CPU 视图,供调试和参考计算使用."""
        a_view, b_view = self.get_module_buffers(module_key)
        rank, _ = self._slot_rank_scaling[slot]
        input_dim = a_view.shape[1]
        output_dim = b_view.shape[0]
        a_offset = int(a_view.slot_offsets[slot].item())
        b_offset = int(b_view.slot_offsets[slot].item())
        a_weight = a_view.bank[a_offset : a_offset + rank * input_dim].view(
            rank, input_dim
        )
        b_weight = b_view.bank[b_offset : b_offset + output_dim * rank].view(
            output_dim, rank
        )
        return a_weight, b_weight
