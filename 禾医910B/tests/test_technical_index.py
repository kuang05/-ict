"""The generated source index must be portable between Windows and Linux."""
import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/technical_audit.py"
SPEC = importlib.util.spec_from_file_location("technical_index", SCRIPT)
audit = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(audit)


class TechnicalIndexTest(unittest.TestCase):
    def test_filename_order_and_checksums_are_portable(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            project = root / "project"
            app = project / "app"
            app.mkdir(parents=True)
            content = "import os\nVALUE = os.environ.get('EXAMPLE', '0')\n"
            (app / "probe_features.py").write_bytes(content.encode("utf-8"))
            (app / "probeL_ablation.py").write_bytes(content.replace("\n", "\r\n").encode("utf-8"))
            with patch.object(audit, "PROJECT", project), patch.object(audit, "REPO", root):
                index, environment, _routes = audit.source_index()
            paths = [item["path"] for item in index["modules"]]
            self.assertEqual(paths, ["project/app/probeL_ablation.py", "project/app/probe_features.py"])
            self.assertEqual([item["path"] for item in environment], paths)
            self.assertEqual(index["modules"][0]["sha256_lf_utf8"], index["modules"][1]["sha256_lf_utf8"])


if __name__ == "__main__":
    unittest.main()
