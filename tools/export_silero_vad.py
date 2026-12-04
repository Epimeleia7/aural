#!/usr/bin/env python3
"""Export Silero VAD v5 ONNX weights to an aural model directory.

The runtime deliberately has no ONNX dependency. This conversion tool extracts
the initializers of the 16 kHz branch and writes them as a plain F32
``model.safetensors`` file, which aural can mmap directly.

Requirements: ``onnx`` and ``numpy``. The safetensors container is written by
hand so no additional package is needed.

Example::

    python tools/export_silero_vad.py silero_vad.onnx --out out/silero-vad
    ./build/bin/aural vad info --model out/silero-vad
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper
from safetensors_io import write_safetensors


def select_branch(graph, sample_rate):
    prefix = f"{sample_rate // 1000}k"
    for node in graph.node:
        if node.op_type != "If":
            continue
        for attribute in node.attribute:
            if attribute.name in ("then_branch", "else_branch"):
                branch = attribute.g
                if branch.name.startswith(prefix):
                    return branch
    return graph


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("onnx", type=Path, help="Silero VAD ONNX file")
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="output model directory (default: next to the ONNX file)",
    )
    parser.add_argument(
        "--sample-rate",
        type=int,
        default=16000,
        choices=(16000,),
        help="branch to export; the runtime currently supports 16 kHz only",
    )
    args = parser.parse_args()

    out_dir = args.out or args.onnx.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    model = onnx.load(str(args.onnx))
    branch = select_branch(model.graph, args.sample_rate)
    prefix = f"{args.sample_rate // 1000}k/"

    tensors = {}
    for initializer in branch.initializer:
        name = initializer.name
        if name.startswith(prefix):
            name = name[len(prefix) :]
        tensors[name] = numpy_helper.to_array(initializer)

    required = {
        "stft.forward_basis_buffer",
        "encoder.0.reparam_conv.weight",
        "encoder.0.reparam_conv.bias",
        "encoder.1.reparam_conv.weight",
        "encoder.1.reparam_conv.bias",
        "encoder.2.reparam_conv.weight",
        "encoder.2.reparam_conv.bias",
        "encoder.3.reparam_conv.weight",
        "encoder.3.reparam_conv.bias",
        "decoder.rnn.weight_ih",
        "decoder.rnn.weight_hh",
        "decoder.rnn.bias_ih",
        "decoder.rnn.bias_hh",
        "decoder.decoder.2.weight",
        "decoder.decoder.2.bias",
    }
    missing = sorted(required.difference(tensors))
    if missing:
        raise SystemExit(f"not a supported Silero VAD export; missing {missing}")

    write_safetensors(out_dir / "model.safetensors", tensors)

    config = {
        "model": "silero-vad",
        "version": 5,
        "sample_rate": args.sample_rate,
        "window_samples": 512 if args.sample_rate == 16000 else 256,
        "context_samples": 64 if args.sample_rate == 16000 else 32,
        "state_size": 128,
        "source": args.onnx.name,
    }
    (out_dir / "config.json").write_text(
        json.dumps(config, indent=2) + "\n", encoding="utf-8"
    )

    total = sum(int(np.prod(value.shape)) for value in tensors.values())
    print(
        f"vad: wrote {out_dir / 'model.safetensors'} "
        f"({len(tensors)} tensors, {total} parameters)"
    )


if __name__ == "__main__":
    main()
