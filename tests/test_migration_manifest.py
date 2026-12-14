"""Verify Stage 0 migration manifest completeness and official default filter scope."""

import json
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "docs" / "migration" / "migration_manifest.md"
DEFAULT_FILTERS = ROOT / "filters" / "Boltz1_default_filters.json"


class MigrationManifestTest(unittest.TestCase):
    def test_all_shell_and_notebook_files_are_documented(self):
        manifest_text = MANIFEST.read_text(encoding="utf-8")
        sh_files = sorted(
            p.relative_to(ROOT).as_posix()
            for p in (ROOT / "workflows").rglob("*.sh")
            if "examples" not in p.parts and ".venv" not in p.parts and ".local" not in p.parts
        )
        nb_files = sorted(
            p.relative_to(ROOT).as_posix()
            for p in ROOT.rglob("*.ipynb")
            if "examples" not in p.parts and ".venv" not in p.parts and ".local" not in p.parts
        )
        self.assertEqual(len(sh_files), 28)
        self.assertEqual(len(nb_files), 2)
        for rel in sh_files + nb_files:
            self.assertIn(rel, manifest_text, f"Missing from migration manifest: {rel}")

    def test_official_default_filter_inventory(self):
        data = json.loads(DEFAULT_FILTERS.read_text(encoding="utf-8"))
        self.assertEqual(len(data), 222)
        categories = set()
        enabled_keys = []
        enabled_categories = set()
        for key, val in data.items():
            _, cat = key.split("_", 1)
            categories.add(cat)
            if "threshold" in val:
                if val["threshold"] is not None:
                    enabled_keys.append(key)
                    enabled_categories.add(cat)
            else:
                if any(sub.get("threshold") is not None for sub in val.values()):
                    enabled_keys.append(key)
                    enabled_categories.add(cat)
        self.assertEqual(len(categories), 37)
        self.assertEqual(len(enabled_categories), 18)
        self.assertEqual(len(enabled_keys), 61)


if __name__ == "__main__":
    unittest.main()
