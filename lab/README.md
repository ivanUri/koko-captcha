# Local synthetic challenge lab

Install the local inference dependencies once:

```sh
py -m pip install -r requirements-lab.txt
```

Run from repository root:

```sh
python lab/server.py
```

Open http://127.0.0.1:8080 in a browser. Run unit tests with
`python -m unittest discover -s lab`.

This development-only fixture uses a local ONNX Runtime CPU session and the
bundled `models/text_model2.onnx` CTC OCR model. `/challenge` returns a rendered
PNG without exposing the answer, `/predict` runs the model against the stored
image, and `/verify` keeps the hidden fixture answer as a deterministic oracle
for measuring model predictions. The alphabet and model path are configurable:

```powershell
$env:KOKO_MODEL_PATH = "$PWD/models/text_model2.onnx"
$env:KOKO_MODEL_ALPHABET = "0123456789abcdefghijklmnopqrstuvwxyz"
py lab/server.py
```

The lab is not a production CAPTCHA, does not contact external challenge
providers, and binds only to loopback. Challenge IDs expire and are single-use.
