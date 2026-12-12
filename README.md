# Aural

CPU audio inference runtime written in C++17. Weights are loaded directly and
executed without ONNX Runtime, PyTorch, NCNN, GGML, or llama.cpp. SIMD kernels
are selected at runtime: AVX2/FMA, AVX-VNNI, AVX-512BW, or scalar fallback.

## Table of Contents

- [Quick Start](#quick-start)
- [Build Options](#build-options)
- [Supported Models](#supported-models)
- [CLI Reference](#cli-reference)
- [Directory Layout](#directory-layout)

## Quick Start

Requirements: CMake 3.16+, Ninja, and a C++17 compiler. No third-party runtime
dependencies.

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
```

The binary is written to:

```text
build/bin/aural        # Linux / macOS
build/bin/aural.exe    # Windows / MinGW
```

Transcribe with a Hugging Face snapshot directly:

```bash
SNAP=~/.cache/huggingface/hub/models--openai--whisper-base/snapshots/<hash>
./build/bin/aural whisper info --model "$SNAP"
./build/bin/aural whisper transcribe --model "$SNAP" --audio jfk.wav
```

Or convert to Q8 once and reuse the native weight container:

```bash
mkdir -p out/whisper-base-q8
cp "$SNAP"/config.json "$SNAP"/vocab.json "$SNAP"/added_tokens.json \
   "$SNAP"/generation_config.json out/whisper-base-q8/

./build/bin/aural whisper convert --model "$SNAP" \
  --out out/whisper-base-q8/model.audw --q8

./build/bin/aural whisper transcribe \
  --model out/whisper-base-q8 --audio out/jfk.wav
```

## Build Options

| Option | Default | Description |
| --- | --- | --- |
| `AURAL_BUILD_TESTS` | ON | Build the test binaries |
| `AURAL_STRICT_WARNINGS` | ON | Enable strict compiler warnings |
| `AURAL_WARNINGS_AS_ERRORS` | OFF | Treat warnings as errors; enabled in CI |
| `AURAL_ENABLE_AVX2` | ON | Runtime-dispatched AVX2/FMA kernels |
| `AURAL_ENABLE_AVXVNNI` | ON | Runtime-dispatched AVX-VNNI kernels |
| `AURAL_ENABLE_AVX512` | ON | Runtime-dispatched AVX-512BW kernels |
| `AURAL_PORTABLE_BINARY` | ON | Link the C++ runtime statically where supported |

Build without SIMD kernels:

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DAURAL_ENABLE_AVX2=OFF \
  -DAURAL_ENABLE_AVXVNNI=OFF \
  -DAURAL_ENABLE_AVX512=OFF
```

Build with warnings as errors:

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DAURAL_STRICT_WARNINGS=ON -DAURAL_WARNINGS_AS_ERRORS=ON
```

## Supported Models

| Model family | CLI prefix | Supported variants | Weight formats |
| --- | --- | --- | --- |
| OpenAI Whisper | `aural whisper` | tiny, base, small, medium, large-v1, large-v2 | F32 `model.safetensors`, Q8 `.audw`, F32 with runtime `--q8` |
| Silero VAD v5 | `aural vad` | 16 kHz, 512-sample windows | F32 `model.safetensors`, F32 `.audw` |
| MMS-TTS (VITS) | `aural tts` | English `facebook/mms-tts-eng` | F32 `model.safetensors`, F32 `.audw` |

Each new model family gets its own subsection below with its supported
checkpoints and measured performance.

### Whisper

| Checkpoint | Parameters | Mel bins | Status |
| --- | ---: | ---: | --- |
| `whisper-tiny` | 39 M | 80 | Supported |
| `whisper-base` | 74 M | 80 | Supported |
| `whisper-small` | 244 M | 80 | Supported |
| `whisper-medium` | 769 M | 80 | Supported |
| `whisper-large-v1` | 1550 M | 80 | Supported |
| `whisper-large-v2` | 1550 M | 80 | Supported |
| `whisper-large-v3` | 1550 M | 128 | Not supported (128-bin mel) |

Whisper implementation:

- Encoder-decoder inference, 80-bin log-mel, GPT-2 byte-level BPE decoding.
- Greedy decoding with `--task transcribe|translate` and `--language LANG|auto`.
- 16 kHz mono audio; other sample rates are resampled. Audio longer than 30 s
  is split into independent 30 s chunks.
- Q8 applies to 2D linear layers and tied token embeddings. Positional
  embeddings, layer norms, and convolutions stay F32.
- `whisper-base` Q8 `.audw` is about 78 MB, matching whisper.cpp `q8_0`.

#### Performance

Test machine: Intel Core i5-13500H (12C/16T), Windows + MinGW, Release build.
Audio: whisper.cpp `samples/jfk.wav` (11.0 s). Both implementations use greedy
decoding and Q8 weights.

| Implementation | Threads | mel | encode | decode | total |
| --- | ---: | ---: | ---: | ---: | ---: |
| aural | 16 (default) | 13 ms | 545 ms | 225 ms | **784 ms** |
| aural | 8 | 11 ms | 554 ms | 226 ms | **794 ms** |
| aural | 4 | 14 ms | 578 ms | 237 ms | **828 ms** |
| whisper.cpp | 4 (default) | 10 ms | 444 ms | 260 ms | 881 ms |
| whisper.cpp | 8 | 8 ms | 371 ms | 446 ms | 1007 ms |
| whisper.cpp | 16 | 8 ms | 321 ms | 800 ms | 1325 ms |

- Values are medians of 3 runs on an idle machine.
- aural `decode` includes 4 prompt tokens and 25 generated tokens; whisper.cpp
  reports 25 decoding steps only.
- Same-thread totals: aural is about 1.06x faster at 4 threads, 1.27x at 8
  threads, and 1.69x at 16 threads.
- Output text is identical between the two implementations.

Thread count can be overridden with `AURAL_THREADS`:

```bash
AURAL_THREADS=8 ./build/bin/aural whisper bench --model DIR --audio jfk.wav
```

### Silero VAD

Silero VAD v5 is a 310 K-parameter stateful voice activity detector. It is a
small STFT -> 4 conv layers -> LSTM -> linear pipeline with a persistent
128-wide LSTM state and a 64-sample context between 512-sample windows. The
runtime has no ONNX dependency; the checkpoint is converted once, offline.

```bash
python tools/export_silero_vad.py silero_vad.onnx --out out/silero-vad
./build/bin/aural vad info --model out/silero-vad
./build/bin/aural vad run  --model out/silero-vad --audio jfk.wav
```

`run` prints `start_sec end_sec` per speech region. `--json` adds sample
coordinates, `--verbose` prints timings, and `probs` dumps the per-window
probabilities. The post-processing is a direct port of Silero's
`get_speech_timestamps` (threshold 0.5, minimum speech 250 ms, minimum silence
100 ms, 30 ms padding), with the same `--max-speech-s` split logic.

| Checkpoint | Parameters | Window | State | Status |
| --- | ---: | ---: | ---: | --- |
| `silero_vad.onnx` v5, 16 kHz branch | 310 K | 512 | 128 | Supported |

Performance on the same test machine and `jfk.wav` (11.0 s): 344 windows in
about 67 ms (~165x realtime, single thread); a 10 s clip takes about 60 ms
(313 windows). Probabilities match ONNX Runtime within 2e-6; the five detected
segments are identical.

### MMS-TTS (VITS)

Meta `facebook/mms-tts-eng` is an English VITS text-to-speech model with a
character-level tokenizer, so it needs no G2P or phonemizer. Inference runs the
text encoder, stochastic duration predictor, inverse prior flow, and HiFiGAN
decoder entirely in C++. Training-only posterior-encoder and duration post-net
weights are removed during export.

```bash
python tools/export_mms_tts.py /path/to/mms-tts-eng --out out/mms-tts-eng-infer
./build/bin/aural tts info --model out/mms-tts-eng-infer
./build/bin/aural tts say --model out/mms-tts-eng-infer \
  --text "hello this is aural" --out out/hello.wav
```

| Checkpoint | Parameters | Sample rate | Vocab | Status |
| --- | ---: | ---: | ---: | --- |
| `facebook/mms-tts-eng` | 28.4 M | 16 kHz | 38 (character) | Supported |

- `hello this is aural` produces 109 frames / 27904 samples (1.744 s).
- Output matches the PyTorch reference within `5.9e-5` (float waveform); token
  ids and intermediate tensors match as well.
- Default synthesis is deterministic (`noise_scale=0`); `--speed`,
  `--noise-scale`, `--noise-scale-duration`, and `--seed` are available.

Performance on the same test machine for 1.74 s of audio:

| Threads | Total | Realtime factor |
| ---: | ---: | ---: |
| 16 (default) | 2.31 s | 0.75x |
| 8 | 1.74 s | 1.00x |
| 4 | **1.30 s** | **1.34x** |

The HiFiGAN decoder dominates (~1.2 s of the 4-thread run), and 4 threads are
faster than 16 on this hybrid CPU because the decoder is memory-bandwidth
bound. For TTS, prefer `AURAL_THREADS=4`. `--verbose` prints per-stage decoder
timings. Local design and verification notes are in `docs/tts.md`.

## CLI Reference

```text
aural whisper transcribe --model DIR --audio FILE [--language en|auto]
                         [--task transcribe|translate] [--max-tokens N]
                         [--q8] [--verbose]
aural whisper bench      --model DIR --audio FILE [--iterations N]
aural whisper info       --model DIR
aural whisper convert    --model DIR [--out FILE] [--q8]
aural vad run            --model DIR --audio FILE [--threshold T]
                         [--min-speech-ms N] [--min-silence-ms N]
                         [--speech-pad-ms N] [--max-speech-s S] [--json]
aural vad probs          --model DIR --audio FILE
aural vad bench          --model DIR --audio FILE [--iterations N]
aural vad info           --model DIR
aural vad convert        --model DIR [--out FILE]
aural tts say            --model DIR --text TEXT --out FILE [--speed F]
                         [--noise-scale F] [--noise-scale-duration F]
                         [--seed N] [--text-file FILE] [--f32] [--verbose]
aural tts tokens         --model DIR --text TEXT
aural tts bench          --model DIR --text TEXT [--iterations N]
aural tts info           --model DIR
aural tts convert        --model DIR [--out FILE]
```

Whisper model directory layout:

```text
model-dir/
  config.json
  vocab.json
  added_tokens.json
  generation_config.json   # optional; used for suppress_tokens
  model.safetensors        # F32
  model.audw               # optional; preferred over safetensors when present
```

VAD model directory layout:

```text
model-dir/
  config.json              # written by the exporter; informational
  model.safetensors        # F32, written by tools/export_silero_vad.py
  model.audw               # optional F32; preferred when present
```

TTS model directory layout:

```text
model-dir/
  config.json              # VITS hyperparameters
  vocab.json               # character-level vocabulary
  tokenizer_config.json    # checked by the runtime
  model.safetensors        # F32 inference weights
  model.audw               # optional F32; preferred when present
```

Environment variables:

| Variable | Description |
| --- | --- |
| `AURAL_THREADS` | Worker thread count; default `min(hardware threads, 16)`. TTS is usually fastest with 4 on hybrid CPUs. |
| `AURAL_WHISPER_PROFILE` | Print per-stage timings for mel, conv, layers, and tokens |

## Directory Layout

```text
aural/
├── CMakeLists.txt
├── README.md
├── include/aural/
│   ├── common/                 # Tensor, quantization, weights, I/O, JSON, thread pool
│   ├── models/whisper/         # Whisper public headers
│   ├── models/silero_vad/      # Silero VAD public headers
│   └── models/mms_tts/         # MMS-TTS public headers
├── src/
│   ├── main.cpp                # Command dispatcher
│   ├── common/                 # Shared implementations and SIMD kernels
│   ├── models/whisper/         # Whisper implementation
│   ├── models/silero_vad/      # Silero VAD implementation
│   └── models/mms_tts/         # MMS-TTS implementation
├── tests/
│   ├── common_tests.cpp
│   ├── whisper_tests.cpp
│   ├── silero_vad_tests.cpp
│   └── mms_tts_tests.cpp
├── tools/
│   ├── export_mms_tts.py
│   ├── export_silero_vad.py
│   ├── safetensors_io.py
│   └── lint.py
└── .github/workflows/lint.yml
```
