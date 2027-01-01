"""Offline tests for release versioning and first-time publishing."""
import importlib.util
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

spec = importlib.util.spec_from_file_location(
    "release_version", Path(__file__).resolve().parents[1] / "scripts" / "release_version.py"
)
release = importlib.util.module_from_spec(spec)
spec.loader.exec_module(release)


class TestReleaseVersion(unittest.TestCase):
    def test_bumps(self):
        cases = [
            ("0.1.0", "initial", "0.1.0a1"),
            ("0.1.0a1", "alpha", "0.1.0a2"),
            ("0.1.0a2", "final", "0.1.0"),
            ("0.1.0", "patch", "0.1.1"),
            ("0.1.9", "minor", "0.2.0"),
            ("0.9.9", "major", "1.0.0"),
        ]
        for current, bump, expected in cases:
            with self.subTest(current=current, bump=bump):
                self.assertEqual(release.next_version(current, bump), expected)

    def test_invalid_bumps(self):
        for current, bump in [
            ("0.1", "patch"),
            ("0.1.0", "final"),
            ("0.1.0", "alpha"),
            ("0.1.0a1", "initial"),
            ("0.1.0", "bogus"),
        ]:
            with self.subTest(current=current, bump=bump), self.assertRaises(ValueError):
                release.next_version(current, bump)

    def test_first_release(self):
        release.validate_release("0.1.0a1", "initial", None)
        with self.assertRaises(ValueError):
            release.validate_release("0.1.1", "patch", None)
        with self.assertRaises(ValueError):
            release.validate_release("0.1.0a1", "initial", {"0.0.1"})

    def test_existing_releases(self):
        release.validate_release("0.1.0", "final", {"0.1.0a1", "0.1.0a2"})
        release.validate_release("0.1.0a2", "alpha", {"0.1.0a1"})
        for version in ("0.1.0", "0.1.0a2"):
            with self.subTest(version=version), self.assertRaises(ValueError):
                release.validate_release(version, "patch", {"0.1.0", "0.1.1a1"})

    def test_pypi_http_errors(self):
        def error(code):
            return HTTPError("https://pypi.org", code, "error", {}, None)
        with patch.object(release.urllib.request, "urlopen", side_effect=error(404)):
            self.assertIsNone(release.pypi_releases())
        with patch.object(release.urllib.request, "urlopen", side_effect=error(503)):
            with self.assertRaises(HTTPError):
                release.pypi_releases()
        response = io.BytesIO(json.dumps({"releases": {"0.1.0": []}}).encode())
        with patch.object(release.urllib.request, "urlopen", return_value=response):
            self.assertEqual(release.pypi_releases(), {"0.1.0"})

    def test_update_metadata(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "pyproject.toml"
            path.write_text('[project]\nname = "frb-hough"\nversion = "0.1.0"\n')
            with patch.object(release, "pypi_releases", return_value=None):
                self.assertEqual(release.prepare(path, "initial"), "0.1.0a1")
            self.assertEqual(release.tomllib.loads(path.read_text())["project"]["version"], "0.1.0a1")
            original = path.read_bytes()
            with patch.object(release, "pypi_releases", return_value={"0.1.0a2"}):
                with self.assertRaises(ValueError):
                    release.prepare(path, "alpha")
            self.assertEqual(path.read_bytes(), original)


if __name__ == "__main__":
    unittest.main()
