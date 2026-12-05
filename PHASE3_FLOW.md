# Phase-3 流程与代码说明

Phase-3 的目标：同一个 batch 里每行用不同的 LoRA adapter，但整批只跑**一次**模型 forward。
做法是把 PEFT 的 `LoraLayer` 换成项目自己的 `LinearWithLoRA`，LoRA delta 交给 Triton segment GEMM（Punica SGMV 的两段式）一次算完整批。

- Phase-1：串行，一个模型挂一个 adapter（`examples/smoke_single_adapter.py`）
- Phase-2：同一 batch 混跑，用 PEFT `set_adapter` 分组跑多次（`batching.py`）
- Phase-3：本文档，`MultiLoRAManager` + 槽位池 + segment GEMM（`manager.py`）

---

## 1. 最小调用

```python
from multi_lora.manager import MultiLoRAManager

mgr = MultiLoRAManager.from_pretrained(
    base_model,                      # 已 .to(device) 的 HF CausalLM
    {"a": "/path/lora_a", "b": "/path/lora_b"},
    max_loras_per_batch=4,           # 槽位数 K
    max_lora_rank=64,
    lora_backend="triton",           # 或 "torch"(参考实现)
    lora_target_suffixes=None,       # None=adapter 里有的层全换;列表=只换这些后缀
)

logits = mgr.forward_with_lora(
    input_ids=ids,                   # [B, S]
    attention_mask=mask,
    lora_names=["a", None, "b"],     # 每行一个 adapter,None = 基座
    seq_lens=[13, 13, 22],           # 每行 token 数;decode 传 [] 或 [1]*B
)
```

脚本入口：`examples/smoke_phase3_manager.py`；单测：`tests/test_manager_phase3.py`。

---

## 2. 初始化（只做一次）

`MultiLoRAManager.from_pretrained`（`manager.py`）三步：

1. **挂 adapter**：`load_peft_multi_adapter`（`batching.py`）
   第一个 adapter 用 `PeftModel.from_pretrained`，其余用 `model.load_adapter`。此时每层 `Linear` 被 PEFT 换成 `lora.Linear`，里面并存多组 `lora_A.<name>` / `lora_B.<name>`。

2. **抽权重到 CPU**：`register_adapter` → `extract_adapter_weights`（`weights.py`）
   `set_adapter(name)` 后遍历所有 `LoraLayer`，取出 A `[rank, in]`、B `[out, rank]`，`.cpu().clone()` 存进 `_weight_store[name]`（`AdapterWeights`）。
   模块名用 `normalize_module_key` 去掉 `base_model.model.` / `model.` 前缀，例如 `model.layers.0.self_attn.q_proj`。
   同时 `pool.ensure_buffers(weights)` 按每个 module 的形状建 GPU 槽位张量。

3. **替换计算层**：`convert_to_lora_layers` → `convert_lora_layers`（`model_utils.py`）
   对所有 adapter 的 module key 取并集，命中 `lora_target_suffixes` 的 `LoraLayer` 原地换成
   `LinearWithLoRA(module.get_base_layer())`，返回 `lora_wrappers: {module_key: wrapper}`。
   默认后缀是 attention 的 `q_proj/k_proj/v_proj/o_proj`（`ATTENTION_LORA_SUFFIXES`）。
   没被替换的 `LoraLayer` 记录在 `_has_peft_layers`，forward 时用 `disable_adapter()` 关掉，避免重复算。

初始化后还有两个可选融合开关（环境变量）：

| 变量 | 默认 | 作用 |
|---|---|---|
| `MULTI_LORA_FUSED_QKV` | `0` | `fuse_qkv_projections`（`layers.py`）：同一 attention 的 q/k/v 基座 GEMM 合并成一次 mm，只在 decode（`x.shape[-2] == 1`）生效；LoRA delta 仍三层各算一次 |
| `MULTI_LORA_FUSED_NORM` | `1` | `fuse_rmsnorm`（`kernels/rmsnorm.py`）：RMSNorm 多 kernel 合成一个 |

---

## 3. 每步 forward 流程

`forward_with_lora`（`manager.py`）：

```
lora_names + seq_lens
        │
        ▼
(1) group_rows                        batch_info.py
    相邻同名行合并成一段(RLE)          ["a","a","b"] → (["a","b"], [2,1])
        │
        ▼
(2) prepare_lora_batch               pool.py
    - eviction_policy.mark_used       更新 LRU 顺序
    - _alloc_slot                     缺槽位就分配,槽满驱逐不在本 batch 的 adapter
    - buffers.ensure                  新 module 建 GPU 张量
    - write_many                      pinned bank → stage → scatter kernel → 槽位
    - wait_load                       计算流等 copy stream 的 event
        │
        ▼
(3) build_batch_info                 pool.py
    段 → 槽位号 / 槽位 → (rank, scaling)   BatchLoRAInfo(CPU list)
        │
        ▼
(4) write_kernel_input_metadata      batch_info.py
    写进常驻 GPU 张量(地址不变)      KernelInputMetaData
        │
        ▼
(5) _setup_forward_batch             manager.py
    backend.set_kernel_input_metadata(meta)
    每个 wrapper.set_lora_info(backend, A_buf, B_buf)
        │
        ▼
(6) 模型 forward
    每个 LinearWithLoRA.forward:
        y_base = base_layer(x)
        y = backend.apply_lora(x_flat, A_buf, B_buf, y_base)
```

### 3.1 段与元数据

`KernelInputMetaData`（`batch_info.py`）是 kernel 唯一读的元数据：

| 字段 | 长度 | 含义 |
|---|---|---|
| `bs` | 标量 | 段数 |
| `seg_lens` | `[bs]` | 每段 token 数；decode 全 1 |
| `seg_indptr` | `[bs+1]` | 前缀和，第 i 段在展平 x 里从 `seg_indptr[i]` 行开始 |
| `weight_indices` | `[bs]` | 每段用哪个槽位 |
| `lora_ranks` | `[K]` | 每个槽位的 rank，基座槽为 0 |
| `scalings` | `[K]` | 每个槽位的 scaling（`lora_alpha / rank`） |
| `max_len` | 标量 | 最长段 token 数，用来算 grid |

注意：段长必须按 **padded** 的行数算（`seq_lens` 由调用方给），不能用 `attention_mask.sum()`。

常驻张量：装得下就 `fill_column` 原地覆盖（地址不变，CUDA Graph 能 replay），装不下才重新分配。

### 3.2 槽位池

`LoRAMemoryPool`（`pool.py`）：

- `name_to_slot` / `slot_names` / `_slot_rank_scaling`：名字 ↔ 槽位号 ↔ (rank, scaling)
- 基座 `None` 只登记 `(0, 0.0)`，不占权重；`lora_ranks[slot] == 0` 让 kernel 直接早退
- 基座永远不进 LRU 链，只有所有真实 adapter 都不可驱逐时才作为兜底被换出
- `_GpuBuffers.A[key]` 形状 `[K, max_rank, in]`，`B[key]` 形状 `[K, out, max_rank]`；rank 不足部分补 0，kernel 只读前 `rank` 行/列

### 3.3 权重装载（write_many）

```
AdapterWeights.modules (144 个散张量)
   │ _bank_for:按 _RankPlan 偏移拼成 1-D pinned bank(首次一次)
   ▼
bank [total]  (host, pinned)
   │ stage[i].copy_(bank, non_blocking=True)   专用 copy stream
   ▼
stage [chunk=4, total]  (GPU 暂存,跨 rank 复用)
   │ scatter_stage kernel:按 a_off/b_off 表散进 144 个池张量
   ▼
A[key][slot], B[key][slot]
```

- `_RankPlan`：某个 rank 下所有 adapter 共用的扁平布局，先排全部 A 块再排全部 B 块
- `build_tables`：144 个 key 的池地址/步长/段偏移打包成 GPU 张量（用相对 `base` 的 int64 元素偏移）
- `scatter_stage`（`kernels/scatter_bank.py`）：A 段连续平铺，B 段按 `(out, rank)` 跨步写
- `release_modules=True`：bank 建好后清空 `weights.modules`，权重只留一份

环境变量 `LORA_SCATTER_IMPL=python` 切回高级索引的参考实现。

---

## 4. LoRA 计算：两段 segment GEMM

`apply_lora`（`backend/base.py`）串两段：

```
mid  = run_lora_a_sgemm(x, A_stack)                 # x [S,in] @ A[slot,:r].T → mid [S,max_rank]
out  = run_lora_b_sgemm(mid, B_stack, base_output)  # mid @ B[slot,:,:r].T * scaling,原地加到 y_base
```

`mid` 是后端常驻缓冲（`mid_buffer`），只切行不重新分配。

### 4.1 A 阶段（`kernels/sgemm_lora_a.py`）

grid = `(cdiv(max_len, 16) * cdiv(N, 16), bs)`，把 S 方向块数和 N 方向块数压进第 0 维，kernel 内 `pid_s = pid // num_pid_n`、`pid_n = pid % num_pid_n` 还原。第 1 维必须是 `bs`，因为每段取的槽位不同。

kernel 内的地址：

```
w_index  = weight_indices[batch_id]        # 槽位号
rank     = lora_ranks[w_index]
rank == 0 → return                         # 基座段不算
seg_start = seg_indptr[batch_id]
x_ptrs = x + seg_start*x_stride_0 + s_offset[:,None]*x_stride_0 + k_offset[None,:]*x_stride_1
w_ptrs = weights + w_index*w_stride_0 + n_offset[:,None]*w_stride_1 + k_offset[None,:]*w_stride_2
partial_sum += tl.dot(x_tile, tl.trans(w_tile_raw))   # [rank,in] → [in,rank]
```

`N = min(N, rank * stack_num)` 裁到实际 rank；mask 用 `s_offset < seg_len`。

decode 快路径：`max_len == 1` 时走 `_gemv_lora_a_kernel`，grid `(cdiv(N,16), bs)`，去掉 S 维，用 `tl.sum(w_tile * x_vec[None,:], axis=1)` 代替 `tl.dot`（`BLOCK_S=16` 的 MMA tile 在 M=1 时 15/16 空转）。越界的 N 块直接 `return`。

### 4.2 B 阶段（`kernels/sgemm_lora_b.py`）

grid = `(cdiv(max_len, 16) * cdiv(out_dim, 256), bs)`，`K = min(K, rank)`。

结尾是 fused add：

```
partial_sum *= scaling[slot]
partial_sum += tl.load(output_ptr, mask)     # 读基座输出
tl.store(output_ptr, partial_sum, mask)      # 写回 y_base + delta
```

同样有 `max_len == 1` 的 GEMV 版本（`BLOCK_N=256, BLOCK_K=64`）。

---

## 5. 关键 shape 速查

| 量 | shape |
|---|---|
| `x`（展平后） | `[S_total, in]`，`S_total = sum(seq_lens)` |
| `A_buf` | `[K, max_rank, in]` |
| `B_buf` | `[K, out, max_rank]` |
| `mid` | `[S_total, max_rank]` |
| `y_base` / 输出 | `[S_total, out]` |
| `bank` | `[total]`，`total = Σ rank*in + Σ out*rank` |
| `stage` | `[_BANK_CHUNK=4, total]` |

QKV 融合时 `y_base` 是合并 GEMM 的切片，行 stride 是 6144 而不是 `out`，`reshape` 仍是零拷贝 view，**不要** `contiguous()`（B kernel 按 `output_stride` 写）。

---

## 6. 其他开关与参考路径

- `set_lora_enabled(False)`（`layers.py`）：全局跳过 LoRA delta，测"不含 LoRA"的基线耗时
- `lora_backend="torch"`：`backend/torch_backend.py`，逐 segment 的 torch 参考实现，CPU 也能跑
- `forward_logits_peft`（`manager.py`）：走 Phase-2 的 `forward_logits_grouped`，用来和 kernel 路径做数值对照
- `graph_decode.py` + `tests/test_graph_decode.py`：decode 走 CUDA Graph replay（依赖元数据地址稳定）

## 7. 常见坑

1. `seq_lens` 必须和 x 的实际布局一致（padded 长度），否则 kernel 读错行
2. adapter 的 rank 不能超过 `max_lora_rank`
3. `lora_target_suffixes` 收窄后，没被替换的 `LoraLayer` 会被 `disable_adapter` 关掉；若 adapter 训了 MLP 而后缀只给 qkvo，结果就是 MLP 的 LoRA 不生效
4. 段结构每步要稳定，否则 CUDA Graph capture 的 grid 对不上
5. `_bank_for` 之后 `weights.modules` 被清空，module 集合再变就无法重建 bank（会直接报错）
