# Qwen3-VL-2B 迁移到 DRIVE Thor 的性能估算

> 本文是基于 RTX 4090 D 实验数据和既定带宽模型的推算，不是 Thor 实机测试结果。
> 目标平台按 DRIVE Thor、统一内存可用带宽约 130 GB/s 估算；模型按 Qwen3-VL-2B、W4A16、每 token 约读取 0.86 GB 基座权重估算。

## 1. 估算原则

1. 4090 D 的 launch 加速比和绝对毫秒数不能直接搬到 Thor。
2. decode 以权重读取带宽为主要约束，可以按带宽比例做初步换算。
3. prefill 同时受有效算力、视觉 token 数和内存流量影响，不能只按带宽缩放。
4. Thor 使用统一内存 bank 直读后，不再保留 pinned bank → GPU stage → scatter → GPU 权重池的权重复制链路，但 LoRA 权重读取仍占用统一内存带宽。
5. 基座模型时延与多 LoRA 额外权重读取分开计算，避免漏掉多 adapter 流量。

## 2. 4090 D 原始实测依据

### 2.1 Decode CUDA Graph

| 窗口 | wall | GPU busy | gap | gap 占比 |
| --- | ---: | ---: | ---: | ---: |
| 普通 decode | 94.37 ms | 20.54 ms | 73.82 ms | 78.2% |
| Graph decode | 28.41 ms | 27.87 ms | 0.54 ms | 1.9% |

### 2.2 已完成的融合与 kernel 优化

| 优化 | 4090 D 实测收益 | 生效范围 |
| --- | --- | --- |
| RMSNorm 8 kernel → 1 | Graph 下减少 1.66 ms；非 Graph 减少 23 ms；减少 1015 次 launch/步 | 所有工况 |
| QKV 基座 GEMM 合并 | busy 减少 0.36 ms；减少 180 次 launch/步 | decode，LoRA delta 仍分别计算 |
| decode 专用 GEMV | LoRA A+B 从 4.735 ms 降至 4.149 ms，约 12% | 纯 decode |
| 相同 adapter 相邻行 RLE 合组 | k8 档 LoRA 从 2.249 ms 降至 1.918 ms，约 14.7% | 行数大于不同 adapter 数；k64 全不同 adapter 无收益 |
| pinned bank + 异步 H2D + scatter | 换入 TPOT 861→142.7 ms | 独显换入链路；Thor 直读路径不再使用 |

原始记录见 `OPTIMIZATION_TODO.md` 和 `traces/04_decode_n64/`。

## 3. Qwen3-VL-2B decode 基线换算

已有 Thor 120 GB/s 估算：

- decode 纯带宽项：7.17 ms/token。
- 加开销后：12.0 ms/token。

换算到 130 GB/s，纯带宽项为：

```text
7.17 × 120 / 130 = 6.62 ms/token
```

若原开销也仅按带宽比例缩放：

```text
12.0 × 120 / 130 = 11.08 ms/token
```

原估算的开销系数为：

```text
12.0 / 7.17 = 1.67
```

假设 CUDA Graph、RMSNorm/QKV 融合和 decode kernel 优化共同将开销系数压到 1.2–1.5，则：

```text
优化后 decode = 6.62 × (1.2–1.5)
              = 7.94–9.93 ms/token
```

其中 1.2–1.5 是用于情景估算的目标区间，不是 Thor 实测值；6.62 ms/token 是当前权重读取口径下的理论带宽下界。

## 4. 三种 VLA 工况

prefill 在 120 GB/s 下的原估算为：

- 500 输入：34.7 ms。
- 1400 输入：73.4 ms。

考虑 prefill 不是纯带宽受限，130 GB/s 下使用以下范围：

- 500 输入：32.0–34.7 ms。
- 1400 输入：67.8–73.4 ms。

将 prefill 和 decode 组合：

| 场景 | 原开销口径换算到 130 GB/s | Graph + 融合 + kernel 优化后估算 |
| --- | ---: | ---: |
| A：500 输入 / 75 输出 | ≈0.86 s | ≈0.63–0.78 s |
| EMMA：1400 输入 / 300 输出 | ≈3.39 s | ≈2.45–3.05 s |
| CoT：1400 输入 / 600 输出 | ≈6.71 s | ≈4.83–6.03 s |

这些数字是基座模型口径，尚未加入同一 batch 中大量不同 LoRA adapter 的权重读取时间。

## 5. 多 LoRA 额外读取开销

LoRA 按 BF16、130 GB/s 计算纯带宽下界：

| LoRA 配置 | 单个 active adapter，每 token | 64 个不同 adapter，每 decode step |
| --- | ---: | ---: |
| rank8，仅 attention | 0.049 ms | 3.16 ms |
| rank16，仅 attention | 0.099 ms | 6.32 ms |
| rank32，仅 attention | 0.198 ms | 12.65 ms |
| rank64，仅 attention | 0.395 ms | 25.29 ms |
| rank128，仅 attention | 0.790 ms | 50.59 ms |
| rank32，attention+MLP | 0.536 ms | 34.33 ms |
| rank64，attention+MLP | 1.073 ms | 68.66 ms |

计算公式：

```text
单个 adapter 读取时间 = adapter 权重字节 / 130 GB/s
k64 每步读取时间     = 单个 adapter 读取时间 × 64
```

以 k64、rank32、仅 attention 为例：

- 每步读取 64 × 25.69 MB ≈ 1.64 GB LoRA 权重。
- 纯带宽下界约为 12.65 ms/step。
- 若暂时沿用 4090 D GEMV 约 67% 的带宽效率，则约为 19 ms/step。
- 加上优化后的基座 7.94–9.93 ms，整步约为 27–29 ms。
- batch=64 时聚合吞吐约为 2200–2370 tok/s；每行看到的单 token 延迟仍约为 27–29 ms。

GEMV 的 12% 收益已经体现在当前优化 kernel 口径中，不应再次重复扣减。RLE 合组只适用于 batch 内存在相邻重复 adapter 的情况。

## 6. 哪些收益不能直接迁移

### CUDA Graph

4090 D 上 decode 的主要问题是 CPU launch 开销；Thor 只有 130 GB/s 可用带宽时，权重读取会成为更大的耗时项。因此不能预期 Graph 再次带来 3.3 倍加速。

### RMSNorm 和 QKV 融合

4090 D 的绝对收益分别为 1.66 ms 和 0.36 ms，不能直接缩放到 Qwen3-VL-2B。实际收益取决于 2B 模型的层数、隐藏维度、激活大小、kernel 效率及是否使用 Graph。

### H2D 和 scatter 优化

Thor 直读路径删除的是权重复制，不是调度逻辑，也不是权重读取。slot 分配、LRU、引用计数和段到槽位映射仍需保留。

## 7. 结论

在 Qwen3-VL-2B、W4A16、Thor 130 GB/s、基座-only 口径下，经过 Graph、算子融合和 kernel 优化后的三种工况可暂按以下范围讨论：

- OpenDriveVLA 式短输出：约 0.63–0.78 秒，属于低频规划。
- EMMA 不开 CoT：约 2.45–3.05 秒。
- EMMA 开 CoT：约 4.83–6.03 秒。

多 LoRA 场景必须另外加入 adapter 权重读取时间。k64、高 rank 或 attention+MLP 配置下，LoRA 流量可能高于 2B INT4 基座权重流量，不能直接引用基座-only 时延。最终结论需要在传感器和感知任务全开的最坏工况下，用 Thor 实机重新测量带宽、prefill、decode 和 LoRA kernel 效率。
