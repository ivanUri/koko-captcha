import json
import tempfile
import unittest
from pathlib import Path

from dataset import index

class DatasetIndexerTests(unittest.TestCase):
    def test_index_valid_categories_and_exclude_unlabeled(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / "dataset"
            (root / "car").mkdir(parents=True)
            (root / "unknown").mkdir()
            (root / "car" / "image.jpg").write_bytes(b"fixture")
            (root / "unknown" / "image.jpg").write_bytes(b"fixture")
            out = Path(d) / "index.json"
            self.assertEqual(index(root, out), 1)
            items = json.loads(out.read_text())["images"]
            self.assertEqual(items, [{"path": "car/image.jpg", "labels": ["car"]}])

if __name__ == "__main__":
    unittest.main()
