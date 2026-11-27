"""Value encodings shared by the query modules: embedding BLOBs and timestamps."""

from datetime import UTC, datetime

import numpy as np

FLOAT16 = np.dtype("<f2")


def encode_vector(vector: np.ndarray) -> bytes:
    """Encode one nonempty vector as little-endian float16."""
    values = np.asarray(vector)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("Expected a nonempty one-dimensional embedding")
    with np.errstate(over="ignore", invalid="ignore"):
        quantized = values.astype(FLOAT16)
    if not np.isfinite(quantized).all():
        raise ValueError("Embedding values must be finite and fit in float16")
    return quantized.tobytes()


def decode_vector(blob: bytes, dim: int) -> np.ndarray:
    """Decode a float16 BLOB into an independent float32 vector."""
    if dim < 1 or len(blob) != dim * FLOAT16.itemsize:
        raise ValueError("Embedding BLOB length does not match its dimension")
    return np.frombuffer(blob, dtype=FLOAT16, count=dim).astype(np.float32)


def utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="microseconds").replace("+00:00", "Z")


def placeholders(values: list | tuple) -> str:
    """Return `?, ?, ...` for an IN list of these values."""
    return ", ".join("?" * len(values))
