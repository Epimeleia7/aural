"""Small helpers for writing F32 safetensors files from Python tools."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np


def write_safetensors(path, tensors, metadata=None):
    """Write a flat dict of numpy arrays as an F32 safetensors file."""
    path = Path(path)
    names = sorted(tensors)
    header = {}
    offset = 0
    for name in names:
        array = np.ascontiguousarray(tensors[name], dtype=np.float32)
        end = offset + array.nbytes
        header[name] = {
            "dtype": "F32",
            "shape": list(array.shape),
            "data_offsets": [offset, end],
        }
        offset = end
    if metadata:
        header["__metadata__"] = metadata

    encoded = json.dumps(header, separators=(",", ":")).encode("utf-8")
    encoded += b" " * ((-len(encoded)) % 8)
    with open(path, "wb") as handle:
        handle.write(struct.pack("<Q", len(encoded)))
        handle.write(encoded)
        for name in names:
            handle.write(
                np.ascontiguousarray(tensors[name], dtype=np.float32).tobytes()
            )
