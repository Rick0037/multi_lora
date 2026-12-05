"""Thor Triton 后端;LoRA 权重从 pinned 统一内存 bank 直接读取."""

from __future__ import annotations

import torch

from multi_lora.backend.triton_backend import TritonLoRABackend
from multi_lora.kernels.thor_sgemm import thor_lora_a_fwd, thor_lora_b_fwd
from multi_lora.pool_thor import ThorWeightView


class ThorLoRABackend(TritonLoRABackend):
    """复用 segment 元数据与中间缓冲,替换权重寻址方式."""

    name = "thor"

    def run_lora_a_sgemm(self, x: torch.Tensor, weights: ThorWeightView) -> torch.Tensor:
        if not x.is_cuda:
            raise RuntimeError("Thor 后端要求 CUDA 输入")
        output = self.mid_buffer(x.shape[0], weights.shape[0], x)
        return thor_lora_a_fwd(
            x.contiguous(),
            weights.bank,
            weights.slot_offsets,
            self._int32_kernel_input_metadata(),
            output,
            max_rank=weights.shape[0],
            input_dim=weights.shape[1],
        )

    def run_lora_b_sgemm(
        self,
        x: torch.Tensor,
        weights: ThorWeightView,
        base_output: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if not x.is_cuda:
            raise RuntimeError("Thor 后端要求 CUDA 输入")
        return thor_lora_b_fwd(
            x.contiguous(),
            weights.bank,
            weights.slot_offsets,
            self._int32_kernel_input_metadata(),
            output_dim=weights.shape[0],
            base_output=base_output,
        )
