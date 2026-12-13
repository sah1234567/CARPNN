"""Git-only tests. Run with python -m unittest discover -s tests."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = "config/local.example.json"


class RepositoryFilesTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.repo = Path(temporary.name)
        self.git("init", "--quiet", "--template=")
        shutil.copyfile(ROOT / ".gitignore", self.repo / ".gitignore")

    def git(self, *args):
        # A calling hook may have exported paths to the real index or worktree.
        env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
        env.update(GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull)
        return subprocess.run(
            ["git", "-c", "core.excludesFile=" + os.devnull, *args],
            cwd=self.repo, env=env, text=True, check=True, capture_output=True,
        ).stdout

    def stage_files(self, paths):
        for name in paths:
            file = self.repo / name
            file.parent.mkdir(exist_ok=True, parents=True)
            file.write_text("test\n", encoding="utf-8")
        self.git("add", "--all")
        return set(self.git("ls-files").splitlines()) - {".gitignore"}

    def test_example_uses_only_an_ignored_relative_output_and_no_secrets(self):
        settings = json.loads((ROOT / EXAMPLE).read_text(encoding="utf-8"))
        self.assertEqual(settings["output_dir"], "./outputs")
        self.assertFalse(Path(settings["output_dir"]).is_absolute())
        self.assertFalse(Path(settings["default_filters_path"]).is_absolute())
        raw_lower = json.dumps(settings).lower()
        for forbidden in ("/mnt/", "/home/", "/data1/", "api_key", "password", "token", "secret"):
            self.assertNotIn(forbidden, raw_lower)
        self.assertEqual(self.stage_files(["outputs/a/report.txt"]), set())

    def test_private_files_stay_out_of_index(self):
        private_files = {
            "config/local.json", "config/hosts/private.json", ".env", ".env.local",
            ".local/settings.json", "nested/auth.local.json", "local_env.sh",
            "secrets/token", "credentials.json", "nested/private.key", "cert.pem",
            "logs/history/a.txt", "runs/a/settings.json", "artifacts/b/result.bin",
            "nested/app.log", "nested/app.log.1", "examples/new.log",
        }
        self.assertEqual(self.stage_files(private_files), set())

    def test_docs_examples_and_source_remain_trackable(self):
        public_files = {
            EXAMPLE, "config/README.md", ".env.example", "examples/sample.json",
            "docs/guide.md", "src/module.py", "tests/test_module.py",
        }
        self.assertEqual(self.stage_files(public_files), public_files)
