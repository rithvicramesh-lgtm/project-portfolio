"""End-to-end tests for the public demo. No datasets or cloud account required."""

import csv
import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path, PurePosixPath, PureWindowsPath

from survival_bundle import read_demo_checkpoint


SCRIPT = Path(__file__).resolve().with_name("train_legacy_baseline.py")
MODEL = "checkpoints/demo_model.json"
METRICS = "logs/demo_metrics.csv"
MANIFEST = "CUTIVANTA_ARTIFACT_MANIFEST.json"


class DemoTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.cwd = Path(temp.name)

    def cli(self, *args):
        return subprocess.run(
            [sys.executable, "-B", SCRIPT, *args], cwd=self.cwd,
            capture_output=True, text=True, timeout=30,
        )

    def check_bundle(self, output, name, trigger):
        folder = output / "survival_bundles"
        sidecar = folder / f"{name}_manifest.json"
        with zipfile.ZipFile(folder / f"{name}.zip") as bundle:
            manifest = json.loads(bundle.read(MANIFEST))
            self.assertEqual(manifest, json.loads(sidecar.read_text(encoding="utf-8")))
            self.assertEqual(manifest["extra"]["mode"], "synthetic_demo")
            self.assertEqual(manifest["extra"]["trigger"], trigger)
            for path in (manifest.get("output_root"), manifest["extra"].get("checkpoint_path")):
                if path:
                    self.assertFalse(PureWindowsPath(path).anchor or PurePosixPath(path).anchor)
            self.assertCountEqual(bundle.namelist(), [MODEL, METRICS, MANIFEST])
            self.assertCountEqual([item["path"] for item in manifest["files"]], [MODEL, METRICS])
            for item in manifest["files"]:
                data = bundle.read(item["path"])
                self.assertEqual(data, (output / item["path"]).read_bytes())
                self.assertEqual(len(data), item["size_bytes"])
                self.assertEqual(hashlib.sha256(data).hexdigest(), item["sha256"])

    def test_training_and_recovery(self):
        first, second = self.cwd / "first run", self.cwd / "second run"
        for output in (first, second):
            result = self.cli("--demo", "--output-root", output, "--epochs", "3")
            self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual((first / MODEL).read_bytes(), (second / MODEL).read_bytes())
        self.assertTrue(json.loads((first / MODEL).read_bytes()))
        with (first / METRICS).open(encoding="utf-8", newline="") as log:
            rows = list(csv.DictReader(log))
        self.assertEqual([int(row["epoch"]) for row in rows], [1, 2, 3])
        self.assertTrue(all(0 <= float(row["validation_accuracy"]) <= 1 for row in rows))
        self.assertLess(float(rows[-1]["train_loss"]), float(rows[0]["train_loss"]))
        self.check_bundle(first, "cutivanta_demo_model_artifacts", "checkpoint_save")
        self.check_bundle(first, "cutivanta_final_training_artifacts", "finalize")

    def test_refuses_nonempty_output(self):
        existing = self.cwd / "existing.txt"
        existing.write_text("keep", encoding="utf-8")
        result = self.cli("--demo", "--output-root", self.cwd)
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(existing.read_text(encoding="utf-8"), "keep")
        self.assertEqual(list(self.cwd.iterdir()), [existing])

    def test_detects_damaged_checkpoint(self):
        result = self.cli("--demo", "--output-root", "out", "--epochs", "1")
        self.assertEqual(result.returncode, 0, result.stderr)
        original = self.cwd / "out/survival_bundles/cutivanta_final_training_artifacts.zip"
        damaged = self.cwd / "damaged.zip"
        with zipfile.ZipFile(original) as src, zipfile.ZipFile(damaged, "w") as dst:
            for name in src.namelist():
                data = src.read(name)
                dst.writestr(name, b"!" + data[1:] if name == MODEL else data)
        with self.assertRaisesRegex(ValueError, "Integrity check failed"):
            read_demo_checkpoint(damaged)

    def test_demo_rejects_external_data(self):
        result = self.cli("--demo", "--data-root", ".", "--output-root", "out")
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse((self.cwd / "out").exists())

    def test_refuses_zero_epochs(self):
        result = self.cli("--demo", "--output-root", "out", "--epochs", "0")
        self.assertNotEqual(result.returncode, 0)

    def test_help(self):
        result = self.cli("--help")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--demo", result.stdout)


if __name__ == "__main__":
    unittest.main()
