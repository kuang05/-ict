"""Asset restoration must never overwrite a different local model."""
import importlib.util
from pathlib import Path
import tempfile
import unittest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/restore_runtime_assets.py"
SPEC = importlib.util.spec_from_file_location("restore_runtime_assets", SCRIPT)
assets = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(assets)


class RuntimeAssetsTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.source = self.root / "source"
        self.target = self.root / "target"
        self.source.mkdir()
        self.target.mkdir()
        self.file = self.source / "sample.bin"
        self.file.write_bytes(b"known model")
        self.asset = {"path": "sample.bin", "bytes": self.file.stat().st_size, "sha256": assets.digest(self.file)}

    def test_plan_requires_apply_and_copy_preserves_bytes(self):
        result = assets.restore([self.asset], self.target, self.source)
        self.assertFalse(result["errors"])
        self.assertFalse((self.target / "sample.bin").exists())
        result = assets.restore([self.asset], self.target, self.source, apply=True)
        self.assertFalse(result["errors"])
        self.assertEqual((self.target / "sample.bin").read_bytes(), b"known model")

    def test_existing_different_file_is_preserved(self):
        target = self.target / "sample.bin"
        target.write_bytes(b"user model")
        result = assets.restore([self.asset], self.target, self.source, apply=True)
        self.assertTrue(result["errors"])
        self.assertEqual(target.read_bytes(), b"user model")

    def test_bad_source_stops_entire_copy_plan(self):
        invalid = {**self.asset, "path": "absent.bin"}
        result = assets.restore([self.asset, invalid], self.target, self.source, apply=True)
        self.assertTrue(result["errors"])
        self.assertFalse((self.target / "sample.bin").exists())

    def test_path_cannot_leave_project(self):
        with self.assertRaises(ValueError):
            assets.asset_path(self.target, "../sample.bin")
        with self.assertRaises(ValueError):
            assets.asset_path(self.target, self.file.resolve())


if __name__ == "__main__":
    unittest.main()
