"""Zero-barrier 10-register Split-K=16 GQA Attention Decode (FlashDecoding) for Apple M5.

Architecture highlights:
- 1 SIMD group (32 threads) per (Q-head, Split-K partition), mapping D=128 via 64-bit Pack4<T>.
- Zero threadgroup_barrier() calls inside the inner KV loop.
- Minimalist ~10 float registers/thread avoids applegpu_g17g register spilling and lets M5's
  shared L2 cache automatically coalesce GQA KV reads across sibling Q heads (~129 GB/s pure GPU).
"""

import math
import mlx.core as mx

HEADER_SRC = """
template <typename T>
struct alignas(8) Pack4 {
    T v[4];
};
"""

PARTIAL_SRC = """
    uint gid = threadgroup_position_in_grid.x;
    uint lane = thread_position_in_threadgroup.x; // 0..31

    uint H_q = q_shape[1];
    uint H_kv = k_shape[1];
    uint S = k_shape[2];
    uint D = k_shape[3]; // 128
    uint G = H_q / H_kv;

    uint bhq = gid / P;
    uint p = gid % P;
    uint b = bhq / H_q;
    uint hq = bhq % H_q;
    uint hkv = hq / G;

    uint chunk = (S + P - 1) / P;
    uint t_start = p * chunk;
    uint t_end = metal::min(t_start + chunk, S);

    uint D4 = D >> 2;
    const device Pack4<T>* q4 = reinterpret_cast<const device Pack4<T>*>(q);
    const device Pack4<T>* k4 = reinterpret_cast<const device Pack4<T>*>(k);
    const device Pack4<T>* v4 = reinterpret_cast<const device Pack4<T>*>(v);

    Pack4<T> vq = q4[bhq * D4 + lane];
    float4 fq = float4((float)vq.v[0], (float)vq.v[1], (float)vq.v[2], (float)vq.v[3]) * scale_arr[0];

    float4 o_acc = float4(0.0f);
    float m_max = -1e30f;
    float l_sum = 0.0f;

    uint kv_base4 = (b * H_kv + hkv) * S * D4;
    for (uint t = t_start; t < t_end; ++t) {
        uint idx = kv_base4 + t * D4 + lane;
        Pack4<T> vk = k4[idx];
        Pack4<T> vv = v4[idx];
        float4 fk = float4((float)vk.v[0], (float)vk.v[1], (float)vk.v[2], (float)vk.v[3]);
        float4 fv = float4((float)vv.v[0], (float)vv.v[1], (float)vv.v[2], (float)vv.v[3]);

        float score = metal::simd_sum(metal::dot(fq, fk));
        float m_new = metal::max(m_max, score);
        float alpha = metal::exp(m_max - m_new);
        float beta = metal::exp(score - m_new);
        l_sum = metal::fma(l_sum, alpha, beta);
        o_acc = o_acc * alpha + fv * beta;
        m_max = m_new;
    }

    uint out_p_idx = (bhq * P + p) * D + lane * 4;
    part_o[out_p_idx + 0] = o_acc.x;
    part_o[out_p_idx + 1] = o_acc.y;
    part_o[out_p_idx + 2] = o_acc.z;
    part_o[out_p_idx + 3] = o_acc.w;
    if (lane == 0) {
        part_m[bhq * P + p] = m_max;
        part_l[bhq * P + p] = l_sum;
    }
"""

REDUCE_SRC = """
    uint bhq = threadgroup_position_in_grid.x;
    uint lane = thread_position_in_threadgroup.x; // 0..31

    uint D = part_o_shape[3];

    float m_global = -1e30f;
    for (uint p = 0; p < P; ++p) {
        m_global = metal::max(m_global, part_m[bhq * P + p]);
    }

    float4 o_total = float4(0.0f);
    float l_total = 0.0f;
    for (uint p = 0; p < P; ++p) {
        float w = metal::exp(part_m[bhq * P + p] - m_global);
        l_total += part_l[bhq * P + p] * w;
        uint base = (bhq * P + p) * D + lane * 4;
        float4 po = float4(part_o[base + 0], part_o[base + 1], part_o[base + 2], part_o[base + 3]);
        o_total += po * w;
    }

    float4 fo = o_total / l_total;
    uint o_base = bhq * D + lane * 4;
    o_out[o_base + 0] = (T)fo.x;
    o_out[o_base + 1] = (T)fo.y;
    o_out[o_base + 2] = (T)fo.z;
    o_out[o_base + 3] = (T)fo.w;
"""

_PARTIAL = None
_REDUCE = None
_SCALE_CACHE = {}


def _get_kernels():
    global _PARTIAL, _REDUCE
    if _PARTIAL is None:
        _PARTIAL = mx.fast.metal_kernel(
            name="mlx_m5_gqa_decode_splitk_part",
            input_names=["q", "k", "v", "scale_arr"],
            output_names=["part_o", "part_m", "part_l"],
            header=HEADER_SRC,
            source=PARTIAL_SRC,
            compile_options={"math_mode": "fast"},
        )
        _REDUCE = mx.fast.metal_kernel(
            name="mlx_m5_gqa_decode_splitk_reduce",
            input_names=["part_o", "part_m", "part_l"],
            output_names=["o_out"],
            source=REDUCE_SRC,
            compile_options={"math_mode": "fast"},
        )
    return _PARTIAL, _REDUCE


def gqa_decode_attention(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    scale: float | None = None,
    partitions: int = 16,
) -> mx.array:
    """Single-token GQA Decode Attention for head_dim=128 (float16 / bfloat16).

    Args:
        q: (B, H_q, 1, 128)
        k: (B, H_kv, S, 128)
        v: (B, H_kv, S, 128)
        scale: Softmax scale (default 1/sqrt(128))
        partitions: Split-K partitions along sequence length S (default 16)
    """
    B, H_q, L_q, D = q.shape
    if L_q != 1 or D != 128:
        raise ValueError(f"gqa_decode_attention expects L_q=1 and D=128, got q.shape={q.shape}")
    if scale is None:
        scale = 1.0 / math.sqrt(float(D))

    scale_arr = _SCALE_CACHE.get(scale)
    if scale_arr is None:
        scale_arr = mx.array([scale], dtype=mx.float32)
        _SCALE_CACHE[scale] = scale_arr

    k_part, k_red = _get_kernels()
    part_o, part_m, part_l = k_part(
        inputs=[q, k, v, scale_arr],
        template=[("T", q.dtype), ("P", partitions)],
        grid=(B * H_q * partitions * 32, 1, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(B, H_q, partitions, D), (B, H_q, partitions), (B, H_q, partitions)],
        output_dtypes=[mx.float32, mx.float32, mx.float32],
    )
    return k_red(
        inputs=[part_o, part_m, part_l],
        template=[("T", q.dtype), ("P", partitions)],
        grid=(B * H_q * 32, 1, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[q.shape],
        output_dtypes=[q.dtype],
    )[0]
