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

This development-only fixture uses a local ONNX Runtime CPU session and loads
every model under `models/`, including the ONNX OCR models and the ORT-format
detector/classifier models under `decrypted_models/`. `/models` reports every
loaded model and its tensor signature, `/challenge` returns a rendered PNG
without exposing the answer, `/predict` runs the primary OCR model, and
`/verify` also runs every direct image model while keeping the hidden fixture
answer as a deterministic oracle for measuring predictions. The bundled
YOLOv5 segmentation, NMS and mask graphs are wired as one letterbox → detect →
NMS → mask pipeline; the response returns boxes and mask statistics rather than
the raw mask tensor. Pipeline thresholds can be changed with
`KOKO_YOLO_TOPK`, `KOKO_YOLO_IOU` and `KOKO_YOLO_CONFIDENCE`.

```powershell
$env:KOKO_MODEL_PATH = "$PWD/models/text_model2.onnx"
$env:KOKO_MODEL_ALPHABET = "0123456789abcdefghijklmnopqrstuvwxyz"
py lab/server.py
```

The lab is not a production CAPTCHA, does not contact external challenge
providers, and binds only to loopback. Challenge IDs expire and are single-use.

To benchmark the local OCR model against the configured static Text CAPTCHA
demo, run:

```powershell
py lab/benchmark_textcaptcha.py
```

The URL is the only setting in `lab/benchmark_config.json`. The benchmark
downloads the page's static image list, runs inference locally, and never
submits answers to the remote site.

Run the local decrypted-model smoke tests with:

```powershell
py -m unittest lab/test_decrypted_models.py -v
```

`lab/photo-demo.html` can upload local PNG/JPEG/WebP/GIF files to the
loopback-only `/analyze` endpoint. The endpoint runs the complete model suite,
including the decrypted YOLO detector, NMS and mask pipeline, and returns
JSON summaries without exposing raw tensors.
