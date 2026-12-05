#!/usr/bin/env python3
"""Phase-4 学习脚本:真实模型上只看 LoRA 调度链(装槽位 -> 段元数据 -> 一次 forward)。"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from multi_lora.hf_runner import (
    load_causal_lm,
    load_tokenizer,
    pick_device,
    pick_dtype,
    release_model,
)
from multi_lora.manager import MultiLoRAManager

DEFAULT_BASE = "Qwen/Qwen3-4B-Instruct-2507"
ADAPTER_A = "GestaltLabs/Jeff-1"
ADAPTER_B = "/root/autodl-tmp/qwen3_4b_r64_lora/v2-20261022-131552/last-checkpoint"


def main() -> int:
    """加载基座 + 注册两个 adapter,按行分配 adapter 后跑一次整模型 forward."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base-model", default=DEFAULT_BASE)
    p.add_argument("--adapter-a", default=ADAPTER_A)
    p.add_argument("--adapter-b", default=ADAPTER_B)
    p.add_argument("--low-vram", action="store_true")
    p.add_argument("--gpu-id", type=int, default=0)
    args = p.parse_args()

    device = pick_device()
    dtype = pick_dtype(device)
    tokenizer = load_tokenizer(args.base_model)
    texts = [
        "<|im_start|>user\nSay hi.\n<|im_start|>assistant\n",
        "<|im_start|>user\nSay bye.\n<|im_start|>assistant\n",
        "<|im_start|>user\nSay ok.\n<|im_start|>assistant\n",
        "<|im_start|>user\nSay no.\n<|im_start|>assistant\n",
    ]
    enc = tokenizer(texts, padding=True, return_tensors="pt")

    base = load_causal_lm(
        args.base_model,
        device=device,
        dtype=dtype,
        low_vram=args.low_vram,
        gpu_id=args.gpu_id,
    )
    mgr = MultiLoRAManager.from_pretrained(
        base,
        {"a": args.adapter_a, "b": args.adapter_b},
        max_loras_per_batch=4,
        max_lora_rank=64,
    )
    enc = {k: v.to(next(mgr.model.parameters()).device) for k, v in enc.items()}

    # lora_names[i] 表示第 i 行用哪个 adapter,None 表示这一行不加 LoRA
    # ["a", None, "b", "a"]:第 0 行用 a,第 1 行不加,第 2 行用 b,第 3 行用 a
    lora_names = ["a", None, "b", "a"]
    # 每行的 token 数,prefill 4 行等长 -> [S, S, S, S];decode 时是 [1, 1, 1, 1]
    seq_lens = [enc["input_ids"].shape[1]] * len(lora_names)

    output = mgr.forward_with_lora(
        input_ids=enc["input_ids"],
        attention_mask=enc["attention_mask"],
        lora_names=lora_names,
        seq_lens=seq_lens,
    )
    print(f"logits shape={tuple(output.logits.shape)}")

    release_model(mgr.model)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
