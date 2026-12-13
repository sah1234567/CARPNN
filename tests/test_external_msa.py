"""Tests for Requirement #6: External MSA API egress control, credential hygiene, and failure detection."""

import json
from pathlib import Path
import subprocess
import tempfile
import unittest

try:
    import yaml  # noqa: F401
    import pandas  # noqa: F401
    HAS_DEPS = True
except ImportError:  # pragma: no cover
    HAS_DEPS = False


ROOT = Path(__file__).resolve().parents[1]


@unittest.skipIf(not HAS_DEPS, "PyYAML/pandas not installed in this interpreter")
class ExternalMSATest(unittest.TestCase):
    def setUp(self):
        from carpnn import config, msa

        self.config = config
        self.msa = msa

    def _make_deployment(self, tmp_path: Path):
        return self.config.DeploymentConfig.load(
            repo_root=ROOT,
            env={
                "CARPNN_OUTPUT_DIR": str(tmp_path / "runs"),
                "CARPNN_MSA_SERVER_URL": "https://api.colabfold.com",
                "BOLTZ_MSA_USERNAME": "secret-user",
                "BOLTZ_MSA_PASSWORD": "secret-password",
            },
        )

    def _populate_fake_boltz_outputs(self, out_dir: Path, batch_name: str, names: list[str], samples: int, make_msa: bool):
        base = out_dir / f"boltz_results_{batch_name}"
        if make_msa:
            msa_dir = base / "msa"
            msa_dir.mkdir(parents=True, exist_ok=True)
            for name in names:
                (msa_dir / f"{name}_1.csv").write_text("key,sequence\n-1,CSQNEYFDSLLH\n-1,CSQNEYFDSLLH\n", encoding="utf-8")
        for name in names:
            pdir = base / "predictions" / name
            pdir.mkdir(parents=True, exist_ok=True)
            for i in range(samples):
                for fname in (
                    f"{name}_model_{i}.pdb",
                    f"confidence_{name}_model_{i}.json",
                    f"pae_{name}_model_{i}.npz",
                    f"plddt_{name}_model_{i}.npz",
                ):
                    (pdir / fname).write_text("ok", encoding="utf-8")

    def test_target_only_egress_reuses_msa_and_keeps_credentials_out_of_cli_and_audit(self):
        from carpnn.legacy.runtime import CommandResult

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            dep = self._make_deployment(tmp_path)
            calls = []

            def fake_runner(cmd, cwd=None, env=None):
                calls.append((list(cmd), dict(env or {})))
                in_dir = Path(cmd[2])
                out_dir = Path(cmd[cmd.index("--out_dir") + 1])
                names = [p.stem for p in sorted(in_dir.glob("*.yaml"))]
                self._populate_fake_boltz_outputs(
                    out_dir, in_dir.name, names, samples=2, make_msa="--use_msa_server" in cmd
                )
                return CommandResult(args=tuple(cmd), returncode=0)

            candidates = [
                self.msa.BoltzCandidate("parent__BCMA", "AAAA", "CSQNEYFDSLLH"),
                self.msa.BoltzCandidate("var1__BCMA", "AAAB", "CSQNEYFDSLLH"),
                self.msa.BoltzCandidate("var2__BCMA", "AAAC", "CSQNEYFDSLLH"),
            ]
            result = self.msa.run_boltz_batch_with_external_msa(
                candidates, tmp_path / "work", dep, diffusion_samples=2, runner=fake_runner
            )

            # First call queries online API for lead candidate ONLY; second call reuses MSA locally.
            self.assertEqual(len(calls), 2)
            self.assertIn("--use_msa_server", calls[0][0])
            self.assertNotIn("--use_msa_server", calls[1][0])
            # Credentials NEVER appear in command line arguments!
            self.assertNotIn("secret-password", " ".join(calls[0][0]))
            self.assertNotIn("secret-user", " ".join(calls[0][0]))
            # Credentials passed ONLY to online child env, not reuse env.
            self.assertEqual(calls[0][1].get("BOLTZ_MSA_PASSWORD"), "secret-password")
            self.assertNotIn("BOLTZ_MSA_PASSWORD", calls[1][1])

            # Audit log records target-only egress and NEVER leaks secrets!
            audit_raw = result["audit_path"].read_text(encoding="utf-8")
            self.assertNotIn("secret-password", audit_raw)
            self.assertNotIn("secret-user", audit_raw)
            audit = json.loads(audit_raw)
            self.assertEqual(audit["status"], "succeeded")
            self.assertEqual(audit["egress_policy"], "target_only")
            self.assertEqual(audit["local_only_sequences_count"], 3)
            self.assertEqual(len(audit["external_sequences_sent"]), 1)
            self.assertEqual(audit["online_candidates"], ["parent__BCMA"])
            self.assertEqual(audit["reuse_candidates"], ["var1__BCMA", "var2__BCMA"])

    def test_silent_exit_zero_skip_and_http_failure_both_detected(self):
        from carpnn.legacy.runtime import CommandResult

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            dep = self._make_deployment(tmp_path)
            cands = [self.msa.BoltzCandidate("parent__BCMA", "AAAA", "CSQNEYFDSLLH")]

            # Case 1: Boltz exits 0 but produces NO outputs (historical BUG-10 silent skip!)
            def silent_skip_runner(cmd, cwd=None, env=None):
                return CommandResult(args=tuple(cmd), returncode=0, stderr="Skipping due to error")

            with self.assertRaises(self.msa.ExternalMSAError) as ctx1:
                self.msa.run_boltz_batch_with_external_msa(cands, tmp_path / "w1", dep, runner=silent_skip_runner)
            self.assertEqual(ctx1.exception.stage, "online_msa_verification")
            audit1 = json.loads((tmp_path / "w1" / "msa_egress_audit.json").read_text(encoding="utf-8"))
            self.assertEqual(audit1["status"], "failed")

            # Case 2: External MSA API returns non-zero exit code (network/503 error)
            def failing_runner(cmd, cwd=None, env=None):
                raise subprocess.CalledProcessError(1, cmd, stderr="503 Service Unavailable")

            with self.assertRaises(self.msa.ExternalMSAError) as ctx2:
                self.msa.run_boltz_batch_with_external_msa(cands, tmp_path / "w2", dep, runner=failing_runner)
            self.assertEqual(ctx2.exception.returncode, 1)
            audit2 = json.loads((tmp_path / "w2" / "msa_egress_audit.json").read_text(encoding="utf-8"))
            self.assertEqual(audit2["status"], "failed")

    def test_forbids_mixing_custom_file_msa_with_auto_msa(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                self.msa.write_boltz_complex_yaml(
                    Path(tmp) / "bad.yaml",
                    binder_seq="AAAA",
                    target_seq="BBBB",
                    binder_msa="/some/file.csv",
                    target_msa=None,
                )


if __name__ == "__main__":
    unittest.main()
