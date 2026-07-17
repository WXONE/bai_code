import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image


SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))

from preprocess import CATEGORY_DIRECTORIES, load_dataset


class DatasetLayoutTests(unittest.TestCase):
    def test_public_repository_layout_is_loaded_in_fixed_order(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for index, (folder, _) in enumerate(CATEGORY_DIRECTORIES):
                category_dir = root / folder
                category_dir.mkdir()
                Image.new("RGB", (4, 4), color=(index, index, index)).save(
                    category_dir / "sample.png"
                )
            paths, labels, categories = load_dataset(root)
            self.assertEqual(len(paths), 6)
            self.assertEqual(labels, list(range(6)))
            self.assertEqual(categories, [label for _, label in CATEGORY_DIRECTORIES])

    def test_missing_category_directory_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(FileNotFoundError):
                load_dataset(Path(directory))


if __name__ == "__main__":
    unittest.main()
