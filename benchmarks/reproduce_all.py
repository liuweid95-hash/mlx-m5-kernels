"""One-command full reproduction benchmark for mlx-m5-kernels on Apple Silicon.

Runs all 3 modules with strict float32 accuracy checks + median timing:
1. Fused Add + RMSNorm (single-op + 32-layer chained no-sync pure-GPU test)
2. FP16/BF16 GQA FlashDecoding vs mx.fast.scaled_dot_product_attention
3. Fused INT8 & 4-bit Quantized KV-Cache FlashDecoding vs mx.dequantize+SDPA & FP16 SDPA
"""

import json
import math
import time
from pathlib import Path
import mlx.core as mx

from mlx_m5_kernels import fused_add_rmsnorm, gqa_decode_attention, quantized_gqa_decode


def median_ms(fn, warmup=10, iters=30):
    for _ in range(warmup):
        out = fn()
        mx.eval(out)
    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        out = fn()
        mx.eval(out)
        times.append((time.perf_counter() - t0) * 1000.0)
    times.sort()
    return times[len(times) // 2]


def wakeup_gpu():
    w = mx.ones((2048, 2048), dtype=mx.float16)
    for _ in range(5):
        mx.eval(w * w + w)
    mx.clear_cache()


def bench_rmsnorm():
    print("\n[1/3] Fused Add + RMSNorm (32-Layer Chained Pure-GPU Test, 2048x4096 fp16)")
    mx.random.seed(42)
    x = mx.random.normal((2048, 4096)).astype(mx.float16)
    r = mx.random.normal((2048, 4096)).astype(mx.float16)
    w = (mx.ones((4096,)) + 0.1 * mx.random.normal((4096,))).astype(mx.float16)
    mx.eval(x, r, w)

    # Accuracy check vs fp32 reference
    h32 = x.astype(mx.float32) + r.astype(mx.float32)
    y32 = (h32 * mx.rsqrt(mx.mean(h32 * h32, axis=-1, keepdims=True) + 1e-5)) * w.astype(mx.float32)
    h_out, y_out = fused_add_rmsnorm(x, r, w, 1e-5)
    mx.eval(h_out, y_out, y32)
    err = float(mx.max(mx.abs(y_out.astype(mx.float32) - y32)).item())
    assert err < 1e-2, f"RMSNorm accuracy failed: {err}"

    @mx.compile
    def official_compiled(a, b, wt):
        h = a + b
        return h, mx.fast.rms_norm(h, wt, 1e-5)

    def run_32_official():
        cur = x
        ys = []
        for _ in range(32):
            cur, y = official_compiled(cur, r, w)
            ys.append(y)
        return ys

    def run_32_ours():
        cur = x
        ys = []
        for _ in range(32):
            cur, y = fused_add_rmsnorm(cur, r, w, 1e-5)
            ys.append(y)
        return ys

    t_off = median_ms(run_32_official, warmup=3, iters=12)
    t_ours = median_ms(run_32_ours, warmup=3, iters=12)
    bw = (32 * 4 * 2048 * 4096 * 2 / (t_ours / 1000.0)) / 1e9
    print(f"  Official @mx.compile (32 layers): {t_off:.3f} ms")
    print(f"  mlx-m5-kernels       (32 layers): {t_ours:.3f} ms | Speedup: {t_off/t_ours:.3f}x | Pure GPU BW: {bw:.1f} GB/s | max_err={err:.6f}")
    return {"official_32layer_ms": round(t_off, 3), "ours_32layer_ms": round(t_ours, 3), "speedup": round(t_off / t_ours, 3), "pure_gpu_bw_gbs": round(bw, 1)}


def bench_fp16_gqa():
    print("\n[2/3] FP16 GQA FlashDecoding (Llama-3-8B, 32:8 GQA, 4K & 16K)")
    out_summary = {}
    for S, label in [(4096, "Llama3-4K"), (16384, "Llama3-16K")]:
        scale = 1.0 / math.sqrt(128.0)
        mx.random.seed(100 + S)
        q = (mx.random.normal((1, 32, 1, 128)) * 0.5).astype(mx.float16)
        k = (mx.random.normal((1, 8, S, 128)) * 0.5).astype(mx.float16)
        v = (mx.random.normal((1, 8, S, 128)) * 0.5).astype(mx.float16)
        mx.eval(q, k, v)

        ref = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale)
        ours = gqa_decode_attention(q, k, v, scale=scale)
        mx.eval(ref, ours)
        err = float(mx.max(mx.abs(ref.astype(mx.float32) - ours.astype(mx.float32))).item())
        assert err < 1e-2, f"GQA accuracy failed: {err}"

        t_off = median_ms(lambda: mx.fast.scaled_dot_product_attention(q, k, v, scale=scale))
        t_ours = median_ms(lambda: gqa_decode_attention(q, k, v, scale=scale))
        print(f"  {label}: Official SDPA={t_off:.3f} ms | Ours={t_ours:.3f} ms | Speedup={t_off/t_ours:.3f}x | max_err={err:.6f}")
        out_summary[label] = {"official_ms": round(t_off, 4), "ours_ms": round(t_ours, 4), "speedup": round(t_off / t_ours, 3)}
    return out_summary


def bench_quant_gqa():
    print("\n[3/3] Fused INT8 & 4-bit Quantized KV-Cache GQA (Llama-3-8B, 32K Context)")
    S = 32768
    scale = 1.0 / math.sqrt(128.0)
    mx.random.seed(2026)
    q = (mx.random.normal((1, 32, 1, 128)) * 0.5).astype(mx.float16)
    k_fp16 = (mx.random.normal((1, 8, S, 128)) * 0.5).astype(mx.float16)
    v_fp16 = (mx.random.normal((1, 8, S, 128)) * 0.5).astype(mx.float16)
    mx.eval(q, k_fp16, v_fp16)

    t_fp16 = median_ms(lambda: mx.fast.scaled_dot_product_attention(q, k_fp16, v_fp16, scale=scale), warmup=6, iters=20)
    fp16_mb = (k_fp16.nbytes + v_fp16.nbytes) / (1024 * 1024)
    print(f"  Official FP16 SDPA (128.0 MB KV): {t_fp16:.3f} ms")

    out_summary = {"official_fp16_ms": round(t_fp16, 4)}
    for bits in (8, 4):
        k_q, k_s, k_b = mx.quantize(k_fp16, group_size=64, bits=bits)
        v_q, v_s, v_b = mx.quantize(v_fp16, group_size=64, bits=bits)
        mx.eval(k_q, k_s, k_b, v_q, v_s, v_b)
        q_mb = (k_q.nbytes + k_s.nbytes + k_b.nbytes + v_q.nbytes + v_s.nbytes + v_b.nbytes) / (1024 * 1024)

        def official_deq():
            kd = mx.dequantize(k_q, k_s, k_b, group_size=64, bits=bits)
            vd = mx.dequantize(v_q, v_s, v_b, group_size=64, bits=bits)
            return mx.fast.scaled_dot_product_attention(q, kd, vd, scale=scale)

        ref_q = official_deq()
        ours_q = quantized_gqa_decode(q, k_q, k_s, k_b, v_q, v_s, v_b, bits=bits, group_size=64, scale=scale)
        mx.eval(ref_q, ours_q)
        err = float(mx.max(mx.abs(ref_q.astype(mx.float32) - ours_q.astype(mx.float32))).item())
        assert err < 5e-3, f"Quantized {bits}-bit accuracy failed: {err}"

        t_deq = median_ms(official_deq, warmup=6, iters=20)
        t_ours = median_ms(lambda: quantized_gqa_decode(q, k_q, k_s, k_b, v_q, v_s, v_b, bits=bits, group_size=64, scale=scale), warmup=6, iters=20)
        saving = (1.0 - q_mb / fp16_mb) * 100.0
        print(
            f"  INT{bits} ({q_mb:.1f} MB, -{saving:.1f}% mem): "
            f"Dequant+SDPA={t_deq:.3f} ms | Ours={t_ours:.3f} ms | "
            f"vs Dequant={t_deq/t_ours:.3f}x | vs FP16={t_fp16/t_ours:.3f}x | err={err:.6f}"
        )
        out_summary[f"int{bits}"] = {
            "kv_mem_mb": round(q_mb, 1),
            "mem_saving_pct": round(saving, 1),
            "dequant_sdpa_ms": round(t_deq, 4),
            "ours_ms": round(t_ours, 4),
            "speedup_vs_dequant": round(t_deq / t_ours, 3),
            "speedup_vs_fp16": round(t_fp16 / t_ours, 3),
            "max_err": round(err, 6),
        }
    return out_summary


def main():
    print("=== mlx-m5-kernels Full Reproduction Suite ===")
    print("MLX:", mx.__version__, "| Device:", mx.device_info().get("device_name"), "| Arch:", mx.device_info().get("architecture"))
    wakeup_gpu()

    res = {
        "mlx_version": mx.__version__,
        "device_info": mx.device_info(),
        "rmsnorm_32layer": bench_rmsnorm(),
        "fp16_gqa": bench_fp16_gqa(),
        "quant_kv_gqa_32k": bench_quant_gqa(),
    }
    out_path = Path(__file__).resolve().parent.parent / "reproduce_results.json"
    out_path.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nAll accuracy checks PASSED. Results saved to: {out_path}")


if __name__ == "__main__":
    main()
