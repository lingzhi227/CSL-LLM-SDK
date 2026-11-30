"""bf16 bit conversions for the host side.

Hidden states cross the host/wafer boundary as bf16 bit patterns (uint16), the
residual stream's precision in the reference.
"""
import numpy as np


def bf16_to_f32(bits):
    """bf16 bit patterns (uint16) -> float32 values (exact)."""
    return (np.asarray(bits, np.uint16).astype(np.uint32) << 16).view(np.float32)


def f32_to_bf16(x):
    """float32 -> bf16 bit patterns, round to nearest even (finite inputs only)."""
    x = np.ascontiguousarray(x, np.float32)
    assert np.isfinite(x).all(), "f32_to_bf16: non-finite input"
    u = x.view(np.uint32)
    return ((u + np.uint32(0x7FFF) + ((u >> 16) & np.uint32(1))) >> 16).astype(np.uint16)


def round_bf16(x):
    """float32 -> float32 values rounded to bf16 (RNE)."""
    return bf16_to_f32(f32_to_bf16(x))
