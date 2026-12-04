#!/usr/bin/env python3
"""Export an MMS-TTS (VITS) checkpoint to an aural model directory.

The Hugging Face checkpoint stores weight-normalized convolutions as
``weight_g``/``weight_v`` and includes training-only modules. This tool folds
the weight norm into a plain ``weight`` and drops the posterior encoder and
duration-predictor training paths, then writes an inference-only
``model.safetensors``.

Requirements: ``numpy`` and ``safetensors``.

Example::

    python tools/export_mms_tts.py out/mms-tts-eng
    ./build/bin/aural tts info --model out/mms-tts-eng-infer
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file
from safetensors_io import write_safetensors

TRAINING_PREFIXES = (
    "posterior_encoder.",
    "duration_predictor.post_flows.",
    "duration_predictor.post_conv_pre.",
    "duration_predictor.post_conv_dds.",
    "duration_predictor.post_conv_proj.",
)


def collapse_weight_norm(tensors):
    out = {}
    for key, value in tensors.items():
        if key.endswith(".weight_g"):
            base = key[: -len(".weight_g")]
            direction = tensors.get(base + ".weight_v")
            if direction is None:
                raise SystemExit(f"{key} has no matching weight_v")
            axes = tuple(range(1, direction.ndim))
            norm = np.sqrt(
                np.sum(direction.astype(np.float64) ** 2, axis=axes, keepdims=True)
            )
            out[base + ".weight"] = (
                value.astype(np.float64)
                * direction.astype(np.float64)
                / np.maximum(norm, 1e-12)
            ).astype(np.float32)
        elif key.endswith(".weight_v"):
            base = key[: -len(".weight_v")]
            if base + ".weight_g" not in tensors:
                raise SystemExit(f"{key} has no matching weight_g")
        else:
            out[key] = value
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "source",
        type=Path,
        help="Hugging Face model directory containing model.safetensors",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="output model directory (default: <source>-infer)",
    )
    args = parser.parse_args()

    source = args.source
    out_dir = args.out or source.parent / (source.name + "-infer")
    out_dir.mkdir(parents=True, exist_ok=True)

    weights_path = source / "model.safetensors"
    if not weights_path.exists():
        raise SystemExit(f"missing {weights_path}")

    tensors = load_file(str(weights_path))
    tensors = collapse_weight_norm(tensors)
    tensors = {
        name: value
        for name, value in tensors.items()
        if not name.startswith(TRAINING_PREFIXES)
    }

    leftover = [name for name in tensors if ".weight_g" in name or ".weight_v" in name]
    if leftover:
        raise SystemExit(f"unfolded weight norm tensors: {leftover[:3]}")

    write_safetensors(out_dir / "model.safetensors", tensors, metadata={"format": "pt"})
    for name in (
        "config.json",
        "vocab.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
    ):
        path = source / name
        if path.exists():
            shutil.copy2(path, out_dir / name)

    total = sum(int(value.size) for value in tensors.values())
    print(
        f"tts: wrote {out_dir / 'model.safetensors'} "
        f"({len(tensors)} tensors, {total} parameters)"
    )


if __name__ == "__main__":
    main()
