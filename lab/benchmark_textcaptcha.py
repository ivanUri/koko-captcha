"""Benchmark the local OCR model against the configured static text CAPTCHA set."""

from __future__ import annotations

import json
import re
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CONFIG = Path(__file__).with_name("benchmark_config.json")
USER_AGENT = "Koko-local-benchmark/1.0"


def fetch(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=30) as response:
        return response.read()


def main() -> int:
    try:
        config = json.loads(CONFIG.read_text(encoding="utf-8"))
        target_url = config["url"]
        if not target_url.startswith(("http://", "https://")):
            raise ValueError("config url must use http:// or https://")

        page = fetch(target_url).decode("utf-8")
        script_match = re.search(
            r'<script[^>]+src=["\']([^"\']*textcaptcha\.js)["\']', page,
            re.IGNORECASE,
        )
        if not script_match:
            raise ValueError("text CAPTCHA asset script was not found")
        script_url = urllib.parse.urljoin(target_url, script_match.group(1))
        script = fetch(script_url).decode("utf-8")
        image_paths = re.findall(
            r"['\"](/image/demo/textcaptcha/[^'\"]+)", script
        )
        if not image_paths:
            raise ValueError("no static text CAPTCHA images were found")

        sys.path.insert(0, str(Path(__file__).parent))
        from inference import ModelError, ModelRunner

        runner = ModelRunner(ROOT / "models" / "text_model2.onnx")
        exact = 0
        folded = 0
        failures = 0
        for index, image_path in enumerate(image_paths, 1):
            filename = Path(urllib.parse.urlsplit(image_path).path).name
            expected = urllib.parse.unquote(filename.rsplit(".", 1)[0])
            try:
                result = runner.predict(fetch(urllib.parse.urljoin(target_url, image_path)))
                predicted = result["prediction"]
                is_exact = predicted == expected
                is_folded = predicted.casefold() == expected.casefold()
                exact += is_exact
                folded += is_folded
                print(
                    f"{index:02d}/{len(image_paths)} "
                    f"expected={expected!r} predicted={predicted!r} "
                    f"exact={is_exact} confidence={result['confidence']}"
                )
            except Exception as exc:
                failures += 1
                print(f"{index:02d}/{len(image_paths)} expected={expected!r} error={exc}")
            time.sleep(0.05)

        total = len(image_paths)
        print("\nSUMMARY")
        print(f"source={target_url}")
        print(f"model={runner.path}")
        print(f"total={total}")
        print(f"exact={exact}/{total} ({exact / total * 100:.2f}%)")
        print(f"case_insensitive={folded}/{total} ({folded / total * 100:.2f}%)")
        print(f"errors={failures}")
        return 0
    except (KeyError, OSError, ValueError, UnicodeError, ModelError) as exc:
        print(f"benchmark error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
