# koko-captcha

Small Zig library for detecting CAPTCHA-like challenges and evaluating pretrained models in authorized test environments.

This repository is in early development. It does **not** bundle a CAPTCHA-solving model, bypass third-party anti-bot systems, or promise support for particular challenge providers.

## Architecture

- `src/detector.zig`: conservative inspection of supplied page signals.
- `src/inference.zig`: bounded, backend-neutral model inference interface for already-decoded image tensors.
- `src/root.zig`: public API exports.

The embedding application owns browser navigation, screenshots, image decoding, model files, and its chosen inference backend (e.g. ONNX Runtime). No Python runtime is needed by the Zig facade.

## Build

Requires Zig 0.17.1 (verify toolchain compatibility before releasing).

```sh
zig build test
zig build test -Doptimize=ReleaseSafe
```

## Scope

Detection and model evaluation are intended for systems you own or are explicitly permitted to test. Integrating human review for challenges on third-party sites is recommended.

## Status

Experimental API; no pretrained weights are bundled. Tests and CI must pass before production use.
