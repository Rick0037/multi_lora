"""从 PEFT 模型里把 LoRA 权重抽出来,存成 CPU 上的 AdapterWeights."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch
from peft import PeftModel
from peft.tuners.lora import LoraLayer

# linear_key -> (A [rank, in], B [out, rank])
ModuleWeights = Dict[str, Tuple[torch.Tensor, torch.Tensor]]


@dataclass
class AdapterWeights:
    """单个 adapter 的全部 LoRA 权重(在 CPU 上)."""

    rank: int
    scaling: float
    # * 单个的adapter的所有权重
    modules: ModuleWeights
    # T18:已拼成 bank 并释放了 modules;此后布局变更无法再重建
    flattened: bool = False


def normalize_module_key(module_name: str) -> str:
    """去掉 PEFT 加的前缀,让模块名和 pool 的 buffer key 对得上."""
    for prefix in ("base_model.model.", "model."):
        if module_name.startswith(prefix):
            return module_name[len(prefix) :]
    return module_name


def extract_adapter_weights(model: PeftModel, adapter_name: str) -> AdapterWeights:
    """遍历模型里的 LoraLayer,取出指定 adapter 的 A/B(会切换当前 adapter)."""
    model.set_adapter(adapter_name)

    # linear_key -> (A [rank, in], B [out, rank])
    modules: ModuleWeights = {}
    rank: Optional[int] = None
    scaling: Optional[float] = None

    for full_name, module in model.named_modules():
        if not isinstance(module, LoraLayer):
            continue
        # lora_A 是 ModuleDict,key 为 adapter 名;该 adapter 没训这一层时 key 不存在,
        # getattr 用 {} 兜底防止某些 LoraLayer 子类没有 lora_A 属性
        if adapter_name not in getattr(module, "lora_A", {}):
            continue

        # PEFT 里 A 是 [rank, in],B 是 [out, rank]
        a = module.lora_A[adapter_name].weight.detach().cpu().clone()
        b = module.lora_B[adapter_name].weight.detach().cpu().clone()
        module_rank = int(module.r[adapter_name])

        if rank is None:
            rank = module_rank
            scaling = float(module.lora_alpha[adapter_name]) / module_rank
        elif rank != module_rank:
            raise ValueError(
                f"rank mismatch in adapter {adapter_name}: {rank} vs {module_rank}"
            )

        # * key 形如 "model.layers.0.self_attn.q_proj"(剥掉 PEFT 的 base_model.model. 前缀)
        modules[normalize_module_key(full_name)] = (a, b)

    if not modules:
        raise ValueError(f"no LoRA weights found for adapter {adapter_name}")
    assert rank is not None and scaling is not None
    #! 返回这个adapter的rank 以及 scale, 将所有的linear -> [lora_a, lora_b] 保持到这个中
    return AdapterWeights(rank=rank, scaling=scaling, modules=modules)
