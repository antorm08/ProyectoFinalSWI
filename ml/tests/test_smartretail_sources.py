"""Pruebas offline de configuración e integridad (no requieren datasets)."""

from contextlib import redirect_stderr, redirect_stdout
import hashlib
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest
import zipfile

from ml.smartretail.verify_sources import MANIFEST, MODULES, load_manifest, main, verify_source


class SmartRetailSourcesTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.manifest = self.root / "sources.json"
        self.doc = json.loads(MANIFEST.read_text(encoding="utf-8"))

    def _save_manifest(self):
        self.manifest.write_text(json.dumps(self.doc), encoding="utf-8")

    def _put_source(self, data, **overrides):
        row = next(row for row in self.doc["sources"] if row["id"] == "produce-retail-2026-08").copy()
        row.update(
            bytes=len(data), sha256=hashlib.sha256(data).hexdigest(), **overrides
        )
        self.doc["sources"] = [row]
        self._save_manifest()
        path = self.root / self.doc["sources"][0]["file"]
        path.write_bytes(data)
        return path, load_manifest(self.manifest)[1][0]

    def test_repository_manifest_covers_the_five_modules(self):
        _, entries = load_manifest(MANIFEST)
        self.assertEqual({m for s in entries for m in s.modules}, set(MODULES))
        self.assertEqual({s.id for s in entries if "M2" in s.modules},
                         {"produce-retail-2026-08", "bcrp-comercio-2026-09"})

    def test_rejects_paths_and_repeated_ids(self):
        self.doc["sources"].append(self.doc["sources"][0].copy())
        self._save_manifest()
        with self.assertRaisesRegex(ValueError, "id de fuente inválido o repetido"):
            load_manifest(self.manifest)
        self.doc["sources"].pop()
        self.doc["sources"][0]["file"] = "../otro.zip"
        self._save_manifest()
        with self.assertRaisesRegex(ValueError, "nombre de archivo local inválido"):
            load_manifest(self.manifest)

    def test_detects_missing_size_and_wrong_hash(self):
        _, source = self._put_source(b'{"real": 1}', file="probe.json", format="json")
        path = self.root / source.file
        verify_source(self.root, source)
        path.write_bytes(b'{"real": 2}')
        with self.assertRaisesRegex(ValueError, "SHA-256 distinto"):
            verify_source(self.root, source)
        path.write_bytes(b"{}")
        with self.assertRaisesRegex(ValueError, "tamaño distinto"):
            verify_source(self.root, source)
        path.unlink()
        with self.assertRaisesRegex(ValueError, "archivo ausente"):
            verify_source(self.root, source)

    def test_html_does_not_pass_as_pdf(self):
        _, source = self._put_source(b"<html>blocked</html>", file="probe.pdf", format="pdf")
        with self.assertRaisesRegex(ValueError, "cabecera incompatible"):
            verify_source(self.root, source)

    def test_grocery_style_zip_revision_matches(self):
        path = self.root / "images.zip"
        rev = "a" * 40
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr("manifest.txt", "file,label")
            archive.comment = rev.encode("ascii")
        _, actual = self._put_source(path.read_bytes(), file=path.name, format="zip", revision=rev)
        verify_source(self.root, actual)
        _, wrong = self._put_source(path.read_bytes(), file=path.name, format="zip", revision="b" * 40)
        with self.assertRaisesRegex(ValueError, "revisión"):
            verify_source(self.root, wrong)

    def test_cli_returns_distinct_errors_for_wrong_bytes_and_bad_selection(self):
        path, _ = self._put_source(b'{"real": 1}', file="probe.json", format="json")
        args = ["--root", str(self.root), "--manifest", str(self.manifest)]
        with redirect_stdout(StringIO()), redirect_stderr(StringIO()):
            self.assertEqual(main([*args, "--module", "M2"]), 0)
            self.assertEqual(main([*args, "--module", "M3"]), 2)
            path.write_bytes(b"wrong")
            self.assertEqual(main([*args, "--module", "M2"]), 1)


if __name__ == "__main__":
    unittest.main()
