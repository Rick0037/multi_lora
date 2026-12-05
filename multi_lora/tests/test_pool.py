"""Tests for multi_lora.pool eviction and slot mapping."""

import torch

from multi_lora.pool import LoRAMemoryPool
from multi_lora.pool_thor import ThorLoRAMemoryPool
from multi_lora.weights import AdapterWeights


def _fake_weights(rank: int = 4) -> AdapterWeights:
    """构造随机 LoRA 权重占位,用于 pool 单元测试。"""
    a = torch.randn(rank, 8)
    b = torch.randn(16, rank)
    return AdapterWeights(rank=rank, scaling=0.5, modules={"layer": (a, b)})


def test_pool_eviction_lru():
    """LRU 策略下槽位不足时应驱逐旧适配器并正确 build_batch_info。"""
    pool = LoRAMemoryPool(
        max_loras_per_batch=2,
        max_lora_rank=8,
        device=torch.device("cpu"),
        dtype=torch.float32,
        eviction_policy="lru",
    )
    id_a, id_b, id_c = "ida", "idb", "idc"
    store = {
        id_a: _fake_weights(),
        id_b: _fake_weights(),
        id_c: _fake_weights(),
        None: AdapterWeights(rank=0, scaling=0.0, modules={}),
    }
    # 第一批;占满 2 个槽位
    pool.prepare_lora_batch({id_a, id_b}, weight_store=store)
    assert id_a in pool.name_to_slot and id_b in pool.name_to_slot

    # 第二批;需要 c 与 None,应驱逐 a、b
    pool.prepare_lora_batch({id_c, None}, weight_store=store)
    assert pool.eviction_policy.eviction_count >= 1
    assert id_c in pool.name_to_slot
    assert None in pool.name_to_slot
    # 仅 2 槽;加载 c 与 None 后,先前的 a、b 都应被驱逐
    assert id_a not in pool.name_to_slot
    assert id_b not in pool.name_to_slot

    info = pool.build_batch_info([id_c, None])
    assert (
        info.weight_indices
        == [  # weight_indices 长度 = batch,第 i 行为第 i 条序列所用 adapter 的 slot。
            pool.get_slot_id(id_c),
            pool.get_slot_id(None),
        ]
    )


def test_pool_clears_modules_missing_from_new_adapter():
    """换入模块集合更小的 adapter 时,它没有的模块必须归零,不能残留上一个 adapter 的权重。"""
    pool = LoRAMemoryPool(
        max_loras_per_batch=1,
        max_lora_rank=8,
        device=torch.device("cpu"),
        dtype=torch.float32,
    )
    wide = AdapterWeights(
        rank=4,
        scaling=0.5,
        modules={
            "attn": (torch.randn(4, 8), torch.randn(16, 4)),
            "mlp": (torch.randn(4, 8), torch.randn(16, 4)),
        },
    )
    narrow = AdapterWeights(
        rank=4,
        scaling=0.5,
        modules={"attn": (torch.randn(4, 8), torch.randn(16, 4))},
    )
    store = {"wide": wide, "narrow": narrow}

    pool.prepare_lora_batch({"wide"}, weight_store=store)
    slot = pool.get_slot_id("wide")
    a_buf, b_buf = pool.get_module_buffers("mlp")
    assert torch.count_nonzero(a_buf[slot]) > 0
    assert torch.count_nonzero(b_buf[slot]) > 0

    # 换入只有 attn 的 adapter:同一个槽位里 mlp 那格必须被清掉
    pool.prepare_lora_batch({"narrow"}, weight_store=store)
    assert pool.get_slot_id("narrow") == slot
    a_buf, b_buf = pool.get_module_buffers("mlp")
    assert torch.count_nonzero(a_buf[slot]) == 0
    assert torch.count_nonzero(b_buf[slot]) == 0


def test_thor_pool_swap_only_updates_offsets():
    """Thor 换槽复用同一共享 bank,新槽位读取目标 adapter 的原始权重。"""
    pool = ThorLoRAMemoryPool(
        max_loras_per_batch=2,
        max_lora_rank=8,
        device=torch.device("cpu"),
        dtype=torch.float32,
    )
    store = {
        "a": _fake_weights(),
        "b": _fake_weights(),
        "c": _fake_weights(),
    }
    expected_a, expected_b = store["c"].modules["layer"]
    expected_a = expected_a.clone()
    expected_b = expected_b.clone()
    for weights in store.values():
        pool.ensure_buffers(weights)
    pool.finalize()
    shared_bank = pool.get_module_buffers("layer")[0].bank

    pool.prepare_lora_batch({"a", "b"}, weight_store=store)
    pool.prepare_lora_batch({"c", None}, weight_store=store)
    slot = pool.get_slot_id("c")
    actual_a, actual_b = pool.get_slot_weights(slot, "layer")

    assert pool.get_module_buffers("layer")[0].bank is shared_bank
    assert torch.equal(actual_a, expected_a)
    assert torch.equal(actual_b, expected_b)
