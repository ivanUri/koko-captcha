# Local synthetic challenge lab

Run from repository root:

```sh
python lab/server.py
```

Open http://127.0.0.1:8080 in a browser. Run unit tests with
`python -m unittest discover -s lab`.

This development-only fixture uses Python 3 standard library so it can run
without a working Zig toolchain or koko-core build. The fixture answer is
intentionally exposed in the challenge JSON for test reproducibility.
It is not a production CAPTCHA, and does not integrate external challenge
providers, ONNX inference, or automated challenge solving. The server binds
only to loopback. Challenge IDs expire and are single-use.
