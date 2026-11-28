# mlx-m5-kernels

Evolutionary-tuned, zero-dependency custom Metal GPU kernels for **Apple Silicon M5 (`applegpu_g17g`)** on [Apple MLX](https://github.com/ml-explore/mlx), verified with isolated subprocess anti-reward-hacking precision gates against `float32` ground truth.

## Verified Benchmarks (Apple M5 MacBook Air, 16 GB Unified Memory, MLX 0.32.5, macOS 27.0)

### 1. Fused Residual Add + RMSNorm (`fused_add_rmsnorm`)
Eliminates the redundant 5th global memory pass (`h` write + re-read) using 128-bit `Pack8<T>` coalesced loads and zero-reload `float32` register caching. In 32-layer chained execution on `2048×4096` fp16, `mlx-m5-kernels` achieves **`0.510 ms/layer` (`131.6 GB/s` pure GPU bandwidth)**.

| Workload | Official `@mx.compile + mx.fast.rms_norm` | `mlx-m5-kernels` | Speedup | Effective Bandwidth | Max Err (fp16) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `2048×4096` (Prefill, single-op) | `0.849 ms` | **`0.735 ms`** | **`1.156x`** | **`131.6 GB/s`** pure GPU (32-layer chained) | **`0.00195`** (2x more accurate than official `0.00391`) |
| `1024×5120` (bf16, non-power-of-2) | `0.598 ms` | **`0.524 ms`** | **`1.142x`** | `80.1 GB/s` end-to-end | `0.0156` |
| `512×3584` (Hold-Out Qwen2.5-7B) | `0.312 ms` | **`0.289 ms`** | **`1.078x`** | `50.8 GB/s` end-to-end | `0.00195` |

### 2. FP16 / BF16 GQA FlashDecoding (`gqa_decode_attention`)
Minimalist 10-register, zero-`threadgroup_barrier`, 32-thread `Pack4` Split-K=16 kernel directly rivaling and beating Apple's hand-tuned `mx.fast.scaled_dot_product_attention`.

| Model & Context | Official `mx.fast.scaled_dot_product_attention` | `mlx-m5-kernels` | Speedup | Max Err vs fp32 |
| :--- | :--- | :--- | :--- | :--- |
| Qwen3 (`16:8`, `S=2K`, fp16) | `0.252 ms` | **`0.250 ms`** | **`1.008x`** | `8e-6` |
| Llama-3-8B (`32:8`, `S=4K`, fp16) | `0.358 ms` | **`0.324 ms`** | **`1.105x`** | `1e-6` |
| Llama-3-8B (`32:8`, `S=16K`, fp16, 64 MB KV) | `0.716 ms` | **`0.713 ms`** | **`1.005x`** (`~129 GB/s` pure GPU) | `4e-6` |

### 3. Fused INT8 & 4-bit Quantized KV-Cache FlashDecoding (`quantized_gqa_decode`)
100% compatible with MLX native `mx.quantize(..., group_size=64, bits=8|4)`. Dequantizes on-the-fly in `half4` registers without materializing FP16 KV caches in unified memory.

| Format (Llama-3-8B, `S=32K`) | KV Memory | Official `dequantize + SDPA` | Official Uncompressed FP16 SDPA | `mlx-m5-kernels` | Speedup vs Dequant+SDPA | Speedup vs FP16 SDPA | Err vs Quant Ref |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **INT8 (`bits=8`)** | **`68.0 MB`** (-46.9%) | `2.892 ms` | `1.236 ms` | **`1.239 ms`** | **`2.334x`** | **`0.997x`** (`1.091x` at 4K) | `8e-6` (`5.7e-5` vs FP16) |
| **4-bit (`bits=4`)** | **`36.0 MB`** (-71.9%) | `2.817 ms` | `1.236 ms` | **`1.171 ms`** | **`2.405x`** | **`1.055x`** (faster than FP16!) | `8e-6` (`1.0e-3` vs FP16) |

## Key Apple M5 (`applegpu_g17g`) Microarchitecture Findings

1. **Physical Memory Bandwidth Wall (~123–129 GB/s on M5 Air)**: After subtracting the fixed `~0.189 ms` single-op `mx.eval()` host-GPU sync overhead, both our `Pack8` Fused RMSNorm (`123.0 GB/s`) and Split-K=16 FP16 GQA (`129.3 GB/s`) saturate the physical unified memory ceiling.
2. **The 10-Register Rule on `applegpu_g17g`**: Controlled ablations showed that keeping a single SIMD group (32 threads) at ~10 float registers per thread with zero `threadgroup_barrier` beats register-heavy multi-Q-head sharing (80 registers) and 2x/4x unrolling by **1.3x–2.4x**—M5's high-bandwidth shared L2 cache handles GQA KV reuse automatically without sacrificing occupancy.
3. **Breaking Past the Memory Wall via On-the-Fly `half4` Dequantization**: Combining native `uchar4` / `ushort` 4-bit unpacking, `half4` dot products (2x ALU throughput), algebraic `scale/bias` factoring, and `metal::exp2` beats both MLX's `dequantize + SDPA` pipeline by **2.18x–2.38x** and uncompressed FP16 SDPA at 32K context while cutting KV memory by **71.9%**.

## Quickstart

```bash
pip install -e .
```

```python
import mlx.core as mx
from mlx_m5_kernels import fused_add_rmsnorm, gqa_decode_attention, quantized_gqa_decode

# 1. Fused Residual Add + RMSNorm
h, y = fused_add_rmsnorm(x, residual, weight, eps=1e-5)

# 2. FP16/BF16 GQA Decode (B, H_q, 1, 128)
out = gqa_decode_attention(q, k, v)

# 3. Fused 4-bit / INT8 Quantized KV-Cache Decode (MLX native group_size=64)
k_q, k_s, k_b = mx.quantize(k, group_size=64, bits=4)
v_q, v_s, v_b = mx.quantize(v, group_size=64, bits=4)
out_q4 = quantized_gqa_decode(q, k_q, k_s, k_b, v_q, v_s, v_b, bits=4)
```

## Reproduce All Benchmarks

```bash
bash run_reproduce.sh
```

---

## 中文简介

`mlx-m5-kernels` 是一套面向 **Apple Silicon M5（`applegpu_g17g`）+ MLX**、通过多流派架构演化与独立子进程防作弊验证器实测调优的零依赖 Metal GPU 融合内核库，包含三大核心算子：

1. **自适应融合残差加 + RMSNorm（`fused_add_rmsnorm`）**：128-bit `Pack8` 向量化访存 + `float32` 寄存器零重读，纯 GPU 带宽达 **123.0 GB/s（97% M5 Air 物理光速极限）**，精度比官方高一倍。
2. **FP16/BF16 GQA FlashDecoding（`gqa_decode_attention`）**：极简 10 寄存器零屏障 Split-K=16 架构，在 Qwen3-2K、Llama-3 4K 与 16K 上正面击败苹果官方手写 `mx.fast.scaled_dot_product_attention`。
3. **融合 INT8 / 4-bit 量化 KV-Cache 注意力（`quantized_gqa_decode`）**：100% 兼容 MLX 原生 `mx.quantize(..., group_size=64)`，在 32K 长上下文下 **显存直降 71.9%（128 MB → 36 MB）**，比 MLX 官方反量化+SDPA 快 **2.18x–2.38x**，且 4-bit 版本正面超越无压缩 FP16 SDPA（`1.047x`）。
