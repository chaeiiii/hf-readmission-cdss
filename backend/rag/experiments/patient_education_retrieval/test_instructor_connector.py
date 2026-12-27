import json
import unittest
import zipfile

from pathlib import Path
from tempfile import TemporaryDirectory

from instructor_connector import load_bundle, list_rules


ROOT = Path(__file__).resolve().parents[4]
BUNDLE = ROOT / ".local/instructor_bundles/hfguide-active.zip"


@unittest.skipUnless(BUNDLE.is_file(), "Instructor bundle unavailable")
class ConnectorTests(unittest.TestCase):

    def setUp(self):
        with zipfile.ZipFile(BUNDLE) as z:
            self.files = {
                name: z.read(name)
                for name in z.namelist()
            }

    def check_invalid(self, files, reason):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "invalid.zip"

            with zipfile.ZipFile(path, "w") as z:
                for name, raw in files.items():
                    z.writestr(name, raw)

            with self.assertRaisesRegex(ValueError, reason):
                load_bundle(path)

    def test_valid_bundle(self):
        bundle = load_bundle(BUNDLE)
        self.assertTrue(bundle["validator"].release_valid)
        self.assertFalse(bundle["patient_release_enabled"])
        self.assertFalse(bundle["runtime_use_enabled"])
        self.assertEqual(
            len(list_rules(bundle)),
            bundle["manifest"]["counts"]["rules"],
        )

    def test_tampered_rulebase(self):
        files = dict(self.files)
        files["knowledge/rulebase.json"] += b" "
        self.check_invalid(files, "hash_mismatch")

    def test_missing_required_file(self):
        files = dict(self.files)
        del files["knowledge/rulebase.json"]
        self.check_invalid(files, "unexpected_bundle_files")

    def test_invalid_path(self):
        files = dict(self.files)
        files["../unsafe.json"] = b"{}"
        self.check_invalid(files, "invalid_bundle_path")

    def test_unsupported_format(self):
        files = dict(self.files)
        manifest = json.loads(files["manifest.json"])
        manifest["format"] = "unknown"
        files["manifest.json"] = json.dumps(manifest).encode()
        self.check_invalid(files, "unsupported_bundle_format")

    def test_release_metadata_mismatch(self):
        files = dict(self.files)
        manifest = json.loads(files["manifest.json"])
        manifest["release"]["version"] = "invalid"
        files["manifest.json"] = json.dumps(manifest).encode()
        self.check_invalid(files, "release_metadata_mismatch")

    def test_duplicate_file(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "duplicate.zip"

            with zipfile.ZipFile(path, "w") as z:
                for name, raw in self.files.items():
                    z.writestr(name, raw)
                z.writestr("manifest.json", b"{}")

            with self.assertRaisesRegex(
                ValueError, "duplicate_bundle_files"
            ):
                load_bundle(path)


if __name__ == "__main__":
    unittest.main()
