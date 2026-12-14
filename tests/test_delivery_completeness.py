"""Tests for Requirements #10, #13 and Section 4's four batch-delivery acceptance cases."""

import json
from pathlib import Path
import tempfile
import threading
import unittest

try:
    import pandas as pd
except ImportError:  # pragma: no cover
    pd = None


ROOT = Path(__file__).resolve().parents[1]


@unittest.skipIf(pd is None, "pandas not installed in this interpreter")
class BatchDeliveryCompletenessTest(unittest.TestCase):
    def setUp(self):
        from carpnn import config, delivery, pipeline_v2

        self.config = config
        self.delivery = delivery
        self.pipeline_v2 = pipeline_v2

    def _base_effective_cfg(self, tmp_path: Path):
        dep = self.config.DeploymentConfig.load(
            repo_root=ROOT, env={"CARPNN_OUTPUT_DIR": str(tmp_path)}
        )
        params = self.config.JobParameters.from_dict({})
        return self.config.create_effective_task_config(params, dep, job_id="job-test")

    def _make_df(self, tmp_path: Path, *, passed: bool = True, missing_metrics=None, create_monomer=True, create_complex=True):
        mono = tmp_path / "m1.pdb"
        comp = tmp_path / "c1.pdb"
        if create_monomer:
            mono.write_text("ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00 90.00           C\nEND\n", encoding="utf-8")
        if create_complex:
            comp.write_text("ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00 90.00           C\nEND\n", encoding="utf-8")
        row = {
            "prediction_name": "p1_int_0001__BCMA",
            "binder_name": "p1_int_0001",
            "binder_sequence": "ACDEFGHIKLM",
            "Average_ipSAE": 0.91,
            "Average_dG": -35.0,
            "Average_dG/dSASA": -2.1,
            "Average_monomer_RMSD": 1.1,
            "Average_monomer_lDDT": 92.0,
            "Average_Binder_pLDDT": 0.93,
            "representative_complex_pdb": str(comp),
            "monomer_pdb": str(mono),
            "unmet_conditions": [] if passed else ["Average_dG"],
            "missing_required_conditions": list(missing_metrics or []),
            "unmet_conditions_length": 0 if passed else 1,
            "missing_required_count": len(missing_metrics or []),
            "passed_filters": passed and not missing_metrics,
        }
        return pd.DataFrame([row])

    def test_case1_completed_with_hits_has_1to1_metrics_and_both_structures(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            df = self._make_df(tmp_path, passed=True)
            report = self.delivery.build_batch_delivery(
                job_id="j-hit",
                job_dir=tmp_path / "j-hit",
                all_candidates_df=df,
                selected_df=df,
                completed_stages=self.delivery.REQUIRED_MANDATORY_STAGES,
                effective_config=self._base_effective_cfg(tmp_path),
                monomer_evidence={"completed": True, "candidates_covered": 1},
            )
            self.assertEqual(report["delivery_status"], self.delivery.DELIVERY_COMPLETED_WITH_HITS)
            self.assertTrue(report["delivery_complete"])
            self.assertEqual(report["summary"]["selected_count"], 1)
            entry = report["selected_candidates"][0]
            self.assertTrue(entry["attachments_complete"])
            self.assertIn("Average_dG/dSASA", entry["metrics"])
            self.assertIn("Average_ipSAE", entry["metrics"])
            self.assertTrue((tmp_path / "j-hit" / "delivery" / entry["complex_structure"]["relative_path"]).is_file())
            self.assertTrue((tmp_path / "j-hit" / "delivery" / entry["monomer_structure"]["relative_path"]).is_file())

    def test_case2_completed_zero_hits_retains_mandatory_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            df = self._make_df(tmp_path, passed=False)
            report = self.delivery.build_batch_delivery(
                job_id="j-zero",
                job_dir=tmp_path / "j-zero",
                all_candidates_df=df,
                selected_df=df.iloc[0:0],
                completed_stages=self.delivery.REQUIRED_MANDATORY_STAGES,
                effective_config=self._base_effective_cfg(tmp_path),
                monomer_evidence={"completed": True, "candidates_covered": 1},
            )
            self.assertEqual(report["delivery_status"], self.delivery.DELIVERY_COMPLETED_ZERO_HITS)
            self.assertTrue(report["delivery_complete"])
            self.assertEqual(report["summary"]["selected_count"], 0)
            self.assertTrue(report["mandatory_analysis_evidence"]["all_mandatory_stages_completed"])
            self.assertTrue(report["mandatory_analysis_evidence"]["monomer_analysis"]["completed"])

    def test_missing_ipsae_column_is_incomplete_only_when_requested(self):
        from carpnn import metrics

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            frame = self._make_df(root).drop(columns="Average_ipSAE")
            unchecked = metrics.apply_filters_strict(frame, {})
            self.assertTrue(unchecked.at[0, "selected_for_delivery"])
            self.assertEqual(unchecked.at[0, "missing_required_count"], 0)

            checked = metrics.apply_filters_strict(frame, {}, min_ipsae=0.0)
            self.assertFalse(checked.at[0, "selected_for_delivery"])
            self.assertEqual(checked.at[0, "missing_required_conditions"], ["Average_ipSAE"])
            self.assertEqual(checked.at[0, "missing_required_count"], 1)
            report = self.delivery.build_batch_delivery(
                job_id="missing-score",
                job_dir=root / "missing-score",
                all_candidates_df=checked,
                selected_df=checked[checked["selected_for_delivery"]],
                completed_stages=self.delivery.REQUIRED_MANDATORY_STAGES,
                effective_config=self._base_effective_cfg(root),
                monomer_evidence={"completed": True, "candidates_covered": 1},
            )
            self.assertEqual(report["delivery_status"], self.delivery.DELIVERY_INCOMPLETE)
            self.assertFalse(report["final_report"])
            self.assertTrue(any("Average_ipSAE" in item for item in report["missing_items"]))

    def test_case3_missing_structure_or_missing_metric_or_missing_monomer_marked_incomplete(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            # 3a: Selected candidate missing monomer PDB -> MUST NOT be marked complete!
            df_no_mono = self._make_df(tmp_path, passed=True, create_monomer=False)
            rep_no_mono = self.delivery.build_batch_delivery(
                job_id="j-inc-mono",
                job_dir=tmp_path / "j-inc-mono",
                all_candidates_df=df_no_mono,
                selected_df=df_no_mono,
                completed_stages=self.delivery.REQUIRED_MANDATORY_STAGES,
                effective_config=self._base_effective_cfg(tmp_path),
                monomer_evidence={"completed": True, "candidates_covered": 1},
            )
            self.assertEqual(rep_no_mono["delivery_status"], self.delivery.DELIVERY_INCOMPLETE)
            self.assertFalse(rep_no_mono["delivery_complete"])
            self.assertTrue(any("missing_monomer_structure" in x for x in rep_no_mono["missing_items"]))

            # 3b: Missing required metric with 0 hits -> MUST be incomplete, NOT zero_hits!
            df_miss_metric = self._make_df(tmp_path, passed=False, missing_metrics=["Average_Binder_pLDDT"])
            rep_miss_metric = self.delivery.build_batch_delivery(
                job_id="j-inc-metric",
                job_dir=tmp_path / "j-inc-metric",
                all_candidates_df=df_miss_metric,
                selected_df=df_miss_metric.iloc[0:0],
                completed_stages=self.delivery.REQUIRED_MANDATORY_STAGES,
                effective_config=self._base_effective_cfg(tmp_path),
                monomer_evidence={"completed": True, "candidates_covered": 1},
            )
            self.assertEqual(rep_miss_metric["delivery_status"], self.delivery.DELIVERY_INCOMPLETE)
            self.assertFalse(rep_miss_metric["delivery_complete"])

            # 3c: Missing mandatory monomer stage -> MUST be incomplete!
            df_ok = self._make_df(tmp_path, passed=False)
            stages_without_monomer = [s for s in self.delivery.REQUIRED_MANDATORY_STAGES if s != "monomer_prediction"]
            rep_no_stage = self.delivery.build_batch_delivery(
                job_id="j-inc-stage",
                job_dir=tmp_path / "j-inc-stage",
                all_candidates_df=df_ok,
                selected_df=df_ok.iloc[0:0],
                completed_stages=stages_without_monomer,
                effective_config=self._base_effective_cfg(tmp_path),
                monomer_evidence=None,
            )
            self.assertEqual(rep_no_stage["delivery_status"], self.delivery.DELIVERY_INCOMPLETE)
            self.assertFalse(rep_no_stage["delivery_complete"])

    def test_case4_interrupted_job_records_non_final_status_and_preserves_logs(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            pdb = tmp_path / "parent.pdb"
            pdb.write_text(
                "ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00 90.00           C\n"
                "TER\n"
                "ATOM      2  CA  ALA B   1       5.000   0.000   0.000  1.00 90.00           C\n"
                "TER\nEND\n",
                encoding="utf-8",
            )
            dep = self.config.DeploymentConfig.load(repo_root=ROOT, env={"CARPNN_OUTPUT_DIR": str(tmp_path / "runs")})
            params = self.config.JobParameters.from_dict({"interface_designs": 1, "non_interface_designs": 1})
            cancel_event = threading.Event()
            cancel_event.set()
            with self.assertRaises(self.pipeline_v2.JobCancelledError):
                self.pipeline_v2.run_service_job(
                    job_id="j-cancel",
                    input_pdb=pdb,
                    params=params,
                    deployment=dep,
                    cancel_event=cancel_event,
                )
            job_dir = tmp_path / "runs" / "j-cancel"
            self.assertFalse((job_dir / "delivery" / "batch_report.json").exists())
            interrupted = json.loads((job_dir / "interrupted_report.json").read_text(encoding="utf-8"))
            self.assertEqual(interrupted["delivery_status"], self.delivery.DELIVERY_INTERRUPTED)
            self.assertFalse(interrupted["delivery_complete"])
            self.assertFalse(interrupted["final_report"])
            self.assertTrue((job_dir / "job.log").is_file())


if __name__ == "__main__":
    unittest.main()
