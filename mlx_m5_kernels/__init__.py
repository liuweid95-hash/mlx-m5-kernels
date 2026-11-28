"""mlx-m5-kernels: Evolutionary-tuned Metal GPU kernels for Apple Silicon (M5 / applegpu_g17g) on MLX."""

from .rmsnorm import fused_add_rmsnorm
from .gqa_decode import gqa_decode_attention
from .quantized_gqa import quantized_gqa_decode

__all__ = [
    "fused_add_rmsnorm",
    "gqa_decode_attention",
    "quantized_gqa_decode",
]
__version__ = "0.1.0"
