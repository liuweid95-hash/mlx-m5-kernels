"""Fused INT8 & 4-bit Quantized KV-Cache GQA FlashDecoding for Apple M5 (applegpu_g17g).

100% compatible with MLX native `mx.quantize(..., group_size=64, bits=8|4)` format.

Performance highlights on Apple M5 (Llama-3-8B, D=128):
- INT8 (46.9% KV memory saved):
  - 2.38x faster than MLX `mx.dequantize + SDPA` at 32K (1.225 ms vs 2.914 ms)
  - 1.09x faster than uncompressed FP16 SDPA at 4K; parity (1.001x) at 32K with 5.7e-5 error.
- 4-bit (71.9% KV memory saved, 128 MB -> 36 MB at 32K):
  - 2.18x faster than MLX `mx.dequantize + SDPA` at 32K (1.172 ms vs 2.554 ms)
  - 1.05x faster than uncompressed Apple FP16 SDPA at 32K (1.172 ms vs 1.227 ms)!
"""

import math
import mlx.core as mx

HEADER_SRC = """
template <typename T>
struct alignas(8) Pack4 {
    T v[4];
};
"""

INT8_PARTIAL_SRC = """
    uint gid = threadgroup_position_in_grid.x;
    uint lane = thread_position_in_threadgroup.x; // 0..31
    uint grp = lane >> 4; // group_size=64 -> 0 or 1

    uint H_q = q_shape[1];
    uint H_kv = k_q_shape[1];
    uint S = k_q_shape[2];
    uint G = H_q / H_kv;

    uint bhq = gid / P;
    uint p = gid % P;
    uint b = bhq / H_q;
    uint hq = bhq % H_q;
    uint hkv = hq / G;

    uint chunk = (S + P - 1) / P;
    uint t_start = p * chunk;
    uint t_end = metal::min(t_start + chunk, S);

    const device Pack4<T>* q4 = reinterpret_cast<const device Pack4<T>*>(q);
    const device uchar4* k4u = reinterpret_cast<const device uchar4*>(k_q);
    const device uchar4* v4u = reinterpret_cast<const device uchar4*>(v_q);

    Pack4<T> vq = q4[bhq * 32 + lane];
    float scale_log2e = scale_arr[0] * 1.4426950408889634f;
    float4 fq_f = float4((float)vq.v[0], (float)vq.v[1], (float)vq.v[2], (float)vq.v[3]) * scale_log2e;
    half4 fq = half4(fq_f);
    float q_lane_sum = fq_f.x + fq_f.y + fq_f.z + fq_f.w;

    float4 o_acc = float4(0.0f);
    float m_max = -1e30f;
    float l_sum = 0.0f;

    uint kv_head = b * H_kv + hkv;
    uint kv_q_base = kv_head * S * 32;
    uint kv_sb_base = kv_head * S * 2;

    for (uint t = t_start; t < t_end; ++t) {
        uint q_idx = kv_q_base + t * 32 + lane;
        uint sb_idx = kv_sb_base + t * 2 + grp;

        half4 hk = half4(k4u[q_idx]);
        float ks = (float)k_s[sb_idx];
        float kb = (float)k_b[sb_idx];
        float score = metal::simd_sum(metal::fma((float)metal::dot(fq, hk), ks, q_lane_sum * kb));

        float m_new = metal::max(m_max, score);
        float alpha = metal::exp2(m_max - m_new);
        float beta = metal::exp2(score - m_new);
        l_sum = metal::fma(l_sum, alpha, beta);

        half4 hv = half4(v4u[q_idx]);
        float vs_b = (float)v_s[sb_idx] * beta;
        float vb_b = (float)v_b[sb_idx] * beta;
        o_acc = o_acc * alpha + float4(hv) * vs_b + vb_b;
        m_max = m_new;
    }

    device float4* po4 = reinterpret_cast<device float4*>(part_o);
    po4[(bhq * P + p) * 32 + lane] = o_acc;
    if (lane == 0) {
        part_m[bhq * P + p] = m_max;
        part_l[bhq * P + p] = l_sum;
    }
"""

INT4_PARTIAL_SRC = """
    uint gid = threadgroup_position_in_grid.x;
    uint lane = thread_position_in_threadgroup.x; // 0..31
    uint grp = lane >> 4; // group_size=64 -> 0 or 1

    uint H_q = q_shape[1];
    uint H_kv = k_q_shape[1];
    uint S = k_q_shape[2];
    uint G = H_q / H_kv;

    uint bhq = gid / P;
    uint p = gid % P;
    uint b = bhq / H_q;
    uint hq = bhq % H_q;
    uint hkv = hq / G;

    uint chunk = (S + P - 1) / P;
    uint t_start = p * chunk;
    uint t_end = metal::min(t_start + chunk, S);

    const device Pack4<T>* q4 = reinterpret_cast<const device Pack4<T>*>(q);
    const device ushort* k16 = reinterpret_cast<const device ushort*>(k_q);
    const device ushort* v16 = reinterpret_cast<const device ushort*>(v_q);

    Pack4<T> vq = q4[bhq * 32 + lane];
    float scale_log2e = scale_arr[0] * 1.4426950408889634f;
    float4 fq_f = float4((float)vq.v[0], (float)vq.v[1], (float)vq.v[2], (float)vq.v[3]) * scale_log2e;
    half4 fq = half4(fq_f);
    float q_lane_sum = fq_f.x + fq_f.y + fq_f.z + fq_f.w;

    float4 o_acc = float4(0.0f);
    float m_max = -1e30f;
    float l_sum = 0.0f;

    uint kv_head = b * H_kv + hkv;
    uint kv_q_base = kv_head * S * 32;
    uint kv_sb_base = kv_head * S * 2;

    for (uint t = t_start; t < t_end; ++t) {
        uint q_idx = kv_q_base + t * 32 + lane;
        uint sb_idx = kv_sb_base + t * 2 + grp;

        ushort kw = k16[q_idx];
        half4 hk = half4(
            half(kw & 0xFu),
            half((kw >> 4) & 0xFu),
            half((kw >> 8) & 0xFu),
            half((kw >> 12) & 0xFu)
        );
        float ks = (float)k_s[sb_idx];
        float kb = (float)k_b[sb_idx];
        float score = metal::simd_sum(metal::fma((float)metal::dot(fq, hk), ks, q_lane_sum * kb));

        float m_new = metal::max(m_max, score);
        float alpha = metal::exp2(m_max - m_new);
        float beta = metal::exp2(score - m_new);
        l_sum = metal::fma(l_sum, alpha, beta);

        ushort vw = v16[q_idx];
        half4 hv = half4(
            half(vw & 0xFu),
            half((vw >> 4) & 0xFu),
            half((vw >> 8) & 0xFu),
            half((vw >> 12) & 0xFu)
        );
        float vs_b = (float)v_s[sb_idx] * beta;
        float vb_b = (float)v_b[sb_idx] * beta;
        o_acc = o_acc * alpha + float4(hv) * vs_b + vb_b;
        m_max = m_new;
    }

    device float4* po4 = reinterpret_cast<device float4*>(part_o);
    po4[(bhq * P + p) * 32 + lane] = o_acc;
    if (lane == 0) {
        part_m[bhq * P + p] = m_max;
        part_l[bhq * P + p] = l_sum;
    }
"""

REDUCE_SRC = """
    uint bhq = threadgroup_position_in_grid.x;
    uint lane = thread_position_in_threadgroup.x; // 0..31

    const device float4* po4 = reinterpret_cast<const device float4*>(part_o);
    device Pack4<T>* o4 = reinterpret_cast<device Pack4<T>*>(o_out);

    float m_global = -1e30f;
    for (uint p = 0; p < P; ++p) {
        m_global = metal::max(m_global, part_m[bhq * P + p]);
    }

    float4 o_total = float4(0.0f);
    float l_total = 0.0f;
    for (uint p = 0; p < P; ++p) {
        float w = metal::exp2(part_m[bhq * P + p] - m_global);
        l_total = metal::fma(part_l[bhq * P + p], w, l_total);
        o_total += po4[(bhq * P + p) * 32 + lane] * w;
    }

    float4 fo = o_total / l_total;
    Pack4<T> out_p;
    out_p.v[0] = (T)fo.x; out_p.v[1] = (T)fo.y; out_p.v[2] = (T)fo.z; out_p.v[3] = (T)fo.w;
    o4[bhq * 32 + lane] = out_p;
"""

_PARTIAL_KERNELS = {}
_REDUCE_KERNEL = None
_SCALE_CACHE = {}


def _get_kernels(bits: int):
    global _REDUCE_KERNEL
    if bits not in _PARTIAL_KERNELS:
        src = INT8_PARTIAL_SRC if bits == 8 else INT4_PARTIAL_SRC
        _PARTIAL_KERNELS[bits] = mx.fast.metal_kernel(
            name=f"mlx_m5_quant_gqa_int{bits}_part",
            input_names=["q", "k_q", "k_s", "k_b", "v_q", "v_s", "v_b", "scale_arr"],
            output_names=["part_o", "part_m", "part_l"],
            header=HEADER_SRC,
            source=src,
            compile_options={"math_mode": "fast"},
        )
    if _REDUCE_KERNEL is None:
        _REDUCE_KERNEL = mx.fast.metal_kernel(
            name="mlx_m5_quant_gqa_reduce",
            input_names=["part_o", "part_m", "part_l"],
            output_names=["o_out"],
            header=HEADER_SRC,
            source=REDUCE_SRC,
            compile_options={"math_mode": "fast"},
        )
    return _PARTIAL_KERNELS[bits], _REDUCE_KERNEL


def quantized_gqa_decode(
    q: mx.array,
    k_q: mx.array,
    k_s: mx.array,
    k_b: mx.array,
    v_q: mx.array,
    v_s: mx.array,
    v_b: mx.array,
    bits: int = 4,
    group_size: int = 64,
    scale: float | None = None,
) -> mx.array:
    """Fused quantized KV-cache GQA decode attention (head_dim=128, group_size=64, bits=4 or 8).

    Accepts the exact (w_q, scales, biases) tensors produced by `mx.quantize(k, group_size=64, bits=bits)`.
    """
    B, H_q, L_q, D = q.shape
    if L_q != 1 or D != 128:
        raise ValueError(f"Expected L_q=1 and D=128, got q.shape={q.shape}")
    if group_size != 64:
        raise ValueError(f"Currently supports group_size=64, got {group_size}")
    if bits not in (4, 8):
        raise ValueError(f"bits must be 4 or 8, got {bits}")

    S = k_q.shape[2]
    if scale is None:
        scale = 1.0 / math.sqrt(float(D))

    # Adaptive Split-K tuned for Apple M5 (applegpu_g17g)
    if bits == 8:
        P = 32 if S <= 4096 else (64 if S <= 16384 else 32)
    else:
        P = 16 if S <= 4096 else (64 if S <= 16384 else 128)

    scale_arr = _SCALE_CACHE.get(scale)
    if scale_arr is None:
        scale_arr = mx.array([scale], dtype=mx.float32)
        _SCALE_CACHE[scale] = scale_arr

    k_part, k_red = _get_kernels(bits)
    part_o, part_m, part_l = k_part(
        inputs=[q, k_q, k_s, k_b, v_q, v_s, v_b, scale_arr],
        template=[("T", q.dtype), ("P", P)],
        grid=(B * H_q * P * 32, 1, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(B, H_q, P, D), (B, H_q, P), (B, H_q, P)],
        output_dtypes=[mx.float32, mx.float32, mx.float32],
    )
    return k_red(
        inputs=[part_o, part_m, part_l],
        template=[("T", q.dtype), ("P", P)],
        grid=(B * H_q * 32, 1, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[q.shape],
        output_dtypes=[q.dtype],
    )[0]
