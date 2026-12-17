"""Tests for Requirements #4, #5, #12 and task config isolation/archiving."""

import json
from pathlib import Path
import tempfile
import unittest

try:
    import pandas  # noqa: F401
    HAS_PANDAS = True
except ImportError:  # pragma: no cover
    HAS_PANDAS = False


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FILTERS = ROOT / "filters" / "Boltz1_default_filters.json"


@unittest.skipIf(not HAS_PANDAS, "pandas not installed in this interpreter")
class ConfigIsolationAndOverridesTest(unittest.TestCase):
    def setUp(self):
        from carpnn import config

        self.config = config

    def test_worker_paths_ignore_sibling_install_and_unscoped_environment(self):
        from carpnn.legacy.runtime import LegacyRuntimeConfig

        old = str(ROOT.parent / "BindCraft")
        env = dict.fromkeys(("BINDCRAFT_DIR", "BINDCRAFT_PYTHON", "DALPHABALL_PATH", "DSSP_PATH"), old)
        tools = self.config.ToolPaths.resolve(ROOT, {"bindcraft_dir": old, "bindcraft_python": old}, env)
        local = ROOT / ".local"
        self.assertEqual(Path(tools.af2_python), local / "worker-venv" / "bin" / "python")
        self.assertEqual(tools.rosetta_python, tools.af2_python)
        self.assertEqual(Path(tools.af2_params_dir), local / "params")
        self.assertEqual(Path(tools.dalphaball_path), local / "bin" / "DAlphaBall.gcc")
        self.assertEqual(Path(tools.dssp_path), local / "bin" / "dssp")
        legacy = LegacyRuntimeConfig.from_env(env, ROOT)
        self.assertEqual(legacy.rosetta_python, tools.rosetta_python)
        self.assertEqual(str(legacy.dalphaball_path), tools.dalphaball_path)
        self.assertEqual(str(legacy.dssp_path), tools.dssp_path)
        self.assertNotIn("BINDCRAFT_DIR", legacy.child_env())

    def test_worker_overrides_reach_their_own_process(self):
        from unittest.mock import Mock
        from carpnn import monomer, pipeline_v2

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tools = {key: str(root / key) for key in (
                "af2_python", "rosetta_python", "af2_params_dir", "dalphaball_path", "dssp_path"
            )}
            cfg = root / "test.json"
            cfg.write_text(json.dumps({"tools": tools}), encoding="utf-8")
            override = str(root / "private-python")
            dep = self.config.DeploymentConfig.load(cfg, repo_root=ROOT, env={"CARPNN_AF2_PYTHON": override})
            legacy = pipeline_v2._legacy_cfg_from_deployment(dep)
            self.assertEqual(legacy.rosetta_python, tools["rosetta_python"])
            self.assertEqual(legacy.child_env()["CARPNN_DALPHABALL_PATH"], tools["dalphaball_path"])
            self.assertEqual(legacy.child_env()["CARPNN_DSSP_PATH"], tools["dssp_path"])
            runner = Mock(side_effect=InterruptedError)
            with self.assertRaises(InterruptedError):
                monomer.run_mandatory_monomer_analysis([("stub", "X")], root, dep, runner=runner)
            cmd = runner.call_args.args[0]
            self.assertEqual(cmd[0], override)
            self.assertEqual(cmd[cmd.index("--af_params_dir") + 1], tools["af2_params_dir"])

    def test_default_filter_file_stays_readonly_and_isolated_between_tasks(self):
        before_sha = self.config.sha256_file(DEFAULT_FILTERS)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            dep = self.config.DeploymentConfig.load(
                repo_root=ROOT,
                env={
                    "CARPNN_OUTPUT_DIR": str(tmp_path / "runs"),
                    "CARPNN_API_KEY": "super-secret-api-key",
                    "BOLTZ_MSA_PASSWORD": "super-secret-msa-password",
                },
            )

            # Task A overrides dG and ShapeComplementarity; Task B uses defaults.
            params_a = self.config.JobParameters.from_dict(
                {
                    "design_chain": "B",
                    "target_chain": "A",
                    "interface_designs": 3,
                    "non_interface_designs": 4,
                    "min_hamming_distance": 5,
                    "threshold_overrides": {
                        "dG": -15.0,
                        "ShapeComplementarity": 0.65,
                        "InterfaceAAs": {"K": 2},
                    },
                }
            )
            params_b = self.config.JobParameters.from_dict({})
            self.assertEqual(params_b.min_hamming_distance, 0)
            self.assertEqual(self.config.JobParameters.from_dict({"min_hamming_distance": None}).min_hamming_distance, 0)

            eff_a = self.config.create_effective_task_config(params_a, dep, job_id="job-a")
            eff_b = self.config.create_effective_task_config(params_b, dep, job_id="job-b")

            # Req #5: Explicit override applies uniformly to all 5 Boltz2 outputs AND Average!
            for prefix in ("Average", "1", "2", "3", "4", "5"):
                self.assertEqual(eff_a["effective_filters"][f"{prefix}_dG"]["threshold"], -15.0)
                self.assertEqual(eff_a["effective_filters"][f"{prefix}_ShapeComplementarity"]["threshold"], 0.65)
                self.assertEqual(eff_a["effective_filters"][f"{prefix}_InterfaceAAs"]["K"]["threshold"], 2.0)
            # Non-overridden metrics keep exact official defaults (e.g., 3_complex_plddt remains null)
            self.assertEqual(eff_a["effective_filters"]["Average_complex_plddt"]["threshold"], 0.8)
            self.assertEqual(eff_a["effective_filters"]["2_complex_plddt"]["threshold"], 0.8)
            self.assertIsNone(eff_a["effective_filters"]["3_complex_plddt"]["threshold"])
            self.assertEqual(eff_a["effective_filters"]["Average_InterfaceAAs"]["M"]["threshold"], 3)

            # Isolation: Task B is completely unaffected by Task A!
            self.assertEqual(eff_b["effective_filters"]["Average_dG"]["threshold"], 0)
            self.assertIsNone(eff_b["effective_filters"]["3_dG"]["threshold"])
            self.assertEqual(eff_b["effective_filters"]["Average_ShapeComplementarity"]["threshold"], 0.6)
            self.assertEqual(eff_b["effective_filters"]["1_ShapeComplementarity"]["threshold"], 0.55)
            self.assertEqual(eff_b["filter_override_audit"]["effective_enabled_top_level_count"], 61)
            self.assertEqual(len(eff_b["filter_override_audit"]["effective_enabled_categories"]), 18)

            # Archiving strips all credentials
            archive_a = self.config.archive_task_config(tmp_path / "runs" / "job-a", eff_a)
            raw_text = archive_a.read_text(encoding="utf-8")
            self.assertNotIn("super-secret-api-key", raw_text)
            self.assertNotIn("super-secret-msa-password", raw_text)
            archived = json.loads(raw_text)
            self.assertEqual(archived["official_filter_source"]["sha256"], before_sha)
            self.assertTrue(archived["deployment"]["api_auth_enabled"])
            self.assertTrue(archived["deployment"]["msa_auth_configured"])

        after_sha = self.config.sha256_file(DEFAULT_FILTERS)
        self.assertEqual(before_sha, after_sha)

    def test_optional_thresholds_must_be_finite_numbers_or_null(self):
        for name in ("min_ipsae", "max_net_charge"):
            for value in (None, 0, 0.5):
                self.config.JobParameters.from_dict({name: value})
            for value in (True, "NaN", float("nan"), float("inf"), float("-inf")):
                with self.subTest(name=name, value=value), self.assertRaisesRegex(ValueError, name):
                    self.config.JobParameters.from_dict({name: value})

    def test_invalid_or_null_overrides_rejected(self):
        defaults, _, _ = self.config.load_official_default_filters(DEFAULT_FILTERS)
        # Non-default-enabled metric (e.g. PackStat) cannot shrink or bypass official scope
        with self.assertRaises(ValueError):
            self.config.build_effective_filters(defaults, {"PackStat": 0.5})
        # Null threshold cannot disable an official default-enabled metric
        with self.assertRaises(ValueError):
            self.config.build_effective_filters(defaults, {"dG": None})
        # Unknown metric rejected
        with self.assertRaises(ValueError):
            self.config.build_effective_filters(defaults, {"nonexistent_metric": 1.0})


if __name__ == "__main__":
    unittest.main()
