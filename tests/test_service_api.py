"""Simulated backend caller tests for CARPNN HTTP service (Requirements #9, #10, #11, #12)."""

import base64
import json
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

try:
    import pandas as pd
except ImportError:  # pragma: no cover
    pd = None


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FILTERS = ROOT / "filters" / "Boltz1_default_filters.json"

SAMPLE_PDB = (
    "ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00 90.00           C  \n"
    "TER\n"
    "ATOM      2  CA  ALA B   1       3.500   0.000   0.000  1.00 90.00           C  \n"
    "TER\n"
    "END\n"
)


def _http_json(url: str, *, method: str = "GET", body: dict | None = None, api_key: str | None = None):
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {}
    if data is not None:
        headers["Content-Type"] = "application/json"
    if api_key is not None:
        headers["X-API-Key"] = api_key
    req = Request(url, data=data, headers=headers, method=method)
    try:
        with urlopen(req, timeout=10) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except HTTPError as err:
        return err.code, json.loads(err.read().decode("utf-8"))


def _http_raw(url: str, *, api_key: str | None = None):
    headers = {"X-API-Key": api_key} if api_key is not None else {}
    req = Request(url, headers=headers, method="GET")
    try:
        with urlopen(req, timeout=10) as resp:
            return resp.status, resp.read()
    except HTTPError as err:
        return err.code, err.read()


@unittest.skipIf(pd is None, "pandas not installed in this interpreter")
class ServiceAPISimulatedCallerTest(unittest.TestCase):
    def setUp(self):
        from carpnn import config, delivery, pipeline_v2
        from carpnn.service import create_server

        self.config = config
        self.delivery = delivery
        self.pipeline_v2 = pipeline_v2
        self.create_server = create_server
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.tmp_path = Path(self.tmp.name)
        self.api_key = "test-caller-secret-key"

        self.dep = self.config.DeploymentConfig.load(
            repo_root=ROOT,
            env={
                "CARPNN_OUTPUT_DIR": str(self.tmp_path / "service_runs"),
                "CARPNN_API_KEY": self.api_key,
            },
        )
        self.behavior_by_job: dict[str, str] = {}
        self.cancel_gate = threading.Event()
        self.running_started = threading.Event()

        def mock_executor(*, job_id, input_pdb, params, deployment, job_dir, on_progress=None, cancel_event=None):
            mode = self.behavior_by_job.get(job_id, "with_hits")
            eff = self.config.create_effective_task_config(params, deployment, job_id=job_id)
            self.config.archive_task_config(job_dir, eff)
            if on_progress:
                on_progress("interface_analysis", 20, "mock interface")
            if mode == "block_for_cancel":
                self.running_started.set()
                while not (cancel_event and cancel_event.is_set()):
                    time.sleep(0.02)
                self.delivery.build_interrupted_report(
                    job_id=job_id,
                    job_dir=job_dir,
                    failed_stage="boltz_complex_prediction",
                    reason="JobCancelledError: cancelled by caller",
                    completed_stages=["interface_analysis"],
                    effective_config=eff,
                    log_path=str(job_dir / "job.log"),
                )
                (job_dir / "job.log").write_text("cancelled mid-run\n", encoding="utf-8")
                raise self.pipeline_v2.JobCancelledError("cancelled by caller")

            mono = job_dir / "raw_monomer.pdb"
            comp = job_dir / "raw_complex.pdb"
            comp.write_text(SAMPLE_PDB, encoding="utf-8")
            if mode != "missing_monomer_attachment":
                mono.write_text(SAMPLE_PDB, encoding="utf-8")

            passed = mode in ("with_hits", "missing_monomer_attachment")
            df = pd.DataFrame(
                [
                    {
                        "prediction_name": f"{params.parental_name}_int_0001__{params.target_name}",
                        "binder_name": f"{params.parental_name}_int_0001",
                        "binder_sequence": "ACDEFGHIKLM",
                        "Average_ipSAE": 0.91,
                        "Average_dG": -32.5,
                        "Average_dG/dSASA": -2.1,
                        "Average_monomer_RMSD": 1.2,
                        "Average_monomer_lDDT": 91.5,
                        "Average_Binder_pLDDT": 0.92,
                        "representative_complex_pdb": str(comp),
                        "monomer_pdb": str(mono),
                        "unmet_conditions": [] if passed else ["Average_dG"],
                        "missing_required_conditions": [],
                        "unmet_conditions_length": 0 if passed else 1,
                        "missing_required_count": 0,
                        "passed_filters": passed,
                    }
                ]
            )
            sel = df if passed else df.iloc[0:0]
            report = self.delivery.build_batch_delivery(
                job_id=job_id,
                job_dir=job_dir,
                all_candidates_df=df,
                selected_df=sel,
                completed_stages=self.delivery.REQUIRED_MANDATORY_STAGES,
                effective_config=eff,
                monomer_evidence={"completed": True, "candidates_covered": 1},
            )
            if mode == "pause_after_report":
                self.running_started.set()
                if not self.cancel_gate.wait(timeout=5.0):
                    raise TimeoutError("Timed out waiting to return the batch report")
                if on_progress:
                    on_progress("completed", 100, "mock completed")
            return report

        self.server, self.manager = self.create_server(
            self.dep, host="127.0.0.1", port=0, executor=mock_executor
        )
        self.port = self.server.server_address[1]
        self.base_url = f"http://127.0.0.1:{self.port}"
        self.server_thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.server_thread.start()
        self.addCleanup(self._stop_server)

    def _stop_server(self):
        self.server.shutdown()
        self.server.server_close()
        self.manager.shutdown()

    def _wait_terminal(self, job_id: str, timeout: float = 5.0) -> dict:
        deadline = time.time() + timeout
        while time.time() < deadline:
            code, snap = _http_json(f"{self.base_url}/api/v1/jobs/{job_id}", api_key=self.api_key)
            self.assertEqual(code, 200)
            if snap["status"] in ("completed", "incomplete", "failed", "cancelled"):
                return snap
            time.sleep(0.03)
        self.fail(f"Job {job_id} did not reach terminal state in time")

    def test_validate_matches_submission_without_creating_job(self):
        jobs = f"{self.base_url}/api/v1/jobs"
        validate = f"{jobs}/validate"
        body = {
            "job_id": "preview",
            "parental_pdb_base64": base64.b64encode(SAMPLE_PDB.encode()).decode("ascii"),
            "interface_designs": 2,
            "threshold_overrides": {"dG": -10.0},
        }
        self.assertEqual(_http_json(validate, method="POST", body=body)[0], 401)
        status, preview = _http_json(validate, method="POST", api_key=self.api_key, body=body)
        self.assertEqual(status, 200)
        self.assertIs(preview["valid"], True)
        self.assertEqual(preview["params"]["interface_designs"], 2)
        self.assertEqual(preview["params"]["seed"], self.config.JobParameters().seed)
        self.assertEqual(preview["filter_override_audit"]["applied_overrides"], body["threshold_overrides"])
        self.assertEqual(self.manager.list_jobs(), [])
        self.assertFalse((self.dep.output_dir / "preview").exists())

        for invalid in (
            {"parental_pdb_base64": "!"},
            {"threshold_overrides": {"PackStat": 0.5}},
            {"job_id": "."},
            {"job_id": ".."},
            {"job_id": "service_state.sqlite3-wal"},
            {"temperature": None},
            {"target_chain": ["A"]},
            {"unknown_field": True},
        ):
            with self.subTest(invalid=invalid):
                bad = {**body, **invalid}
                check = _http_json(validate, method="POST", api_key=self.api_key, body=bad)
                self.assertEqual(check[0], 422)
                self.assertEqual(check, _http_json(jobs, method="POST", api_key=self.api_key, body=bad))

        status, submitted = _http_json(jobs, method="POST", api_key=self.api_key, body=body)
        self.assertEqual(status, 202)
        for key in ("params", "filter_override_audit"):
            self.assertEqual(preview[key], submitted[key])
        self._wait_terminal("preview")

    def test_delete_only_removes_requested_terminal_job(self):
        jobs = f"{self.base_url}/api/v1/jobs"
        b64 = base64.b64encode(SAMPLE_PDB.encode()).decode("ascii")
        self.behavior_by_job["active"] = "block_for_cancel"
        for job_id in ("finished", "active"):
            body = {"job_id": job_id, "parental_pdb_base64": b64}
            status, _ = _http_json(jobs, method="POST", api_key=self.api_key, body=body)
            self.assertEqual(status, 202)
        self.assertEqual(self._wait_terminal("finished")["status"], "completed")
        self.assertTrue(self.running_started.wait(timeout=3.0))
        self.assertEqual(_http_json(f"{jobs}/active", method="DELETE", api_key=self.api_key)[0], 409)

        url = f"{jobs}/finished"
        self.assertEqual(_http_json(url, method="DELETE")[0], 401)
        self.assertTrue((self.dep.output_dir / "finished" / "effective_config.json").is_file())
        deleted = _http_json(url, method="DELETE", api_key=self.api_key)
        self.assertEqual(deleted, (200, {"deleted": True, "job_id": "finished"}))
        self.assertFalse((self.dep.output_dir / "finished").exists())
        self.assertIsNone(self.manager.store.get_job("finished"))
        self.assertEqual(_http_json(url, api_key=self.api_key)[0], 404)
        self.assertEqual(_http_json(url, method="DELETE", api_key=self.api_key)[0], 404)
        self.assertTrue((self.dep.output_dir / "active" / "effective_config.json").is_file())
        self.assertEqual(_http_json(f"{jobs}/active/cancel", method="POST", api_key=self.api_key)[0], 200)
        self.assertEqual(self._wait_terminal("active")["status"], "cancelled")

    def test_http_cancel_stops_running_command_and_preserves_log(self):
        job_id = "stop-command"
        jobs = f"{self.base_url}/api/v1/jobs"
        body = {"job_id": job_id, "parental_pdb_base64": base64.b64encode(SAMPLE_PDB.encode()).decode("ascii")}
        marker = self.tmp_path / "started"

        def run_sleeper(*args, runner, **kwargs):
            script = "from pathlib import Path; import time; Path('started').touch(); time.sleep(20)"
            return runner([sys.executable, "-c", script], self.tmp_path, None)

        with patch.object(self.manager, "_executor", self.pipeline_v2.run_service_job), patch.object(
            self.pipeline_v2.legacy_mpnn, "extract_interface_residues", run_sleeper
        ):
            self.assertEqual(_http_json(jobs, method="POST", api_key=self.api_key, body=body)[0], 202)
            deadline = time.monotonic() + 5
            while not marker.exists() and time.monotonic() < deadline:
                time.sleep(0.05)
            self.assertTrue(marker.exists())
            url = f"{jobs}/{job_id}"
            self.assertEqual(_http_json(f"{url}/cancel", method="POST", api_key=self.api_key)[0], 200)
            snap = self._wait_terminal(job_id, timeout=8)
            self.assertEqual((snap["status"], snap["delivery_status"]), ("cancelled", "interrupted"))
            status, report = _http_json(f"{url}/report", api_key=self.api_key)
            self.assertEqual(status, 200)
            self.assertFalse(report["final_report"])
            status, log = _http_raw(f"{url}/artifacts/job.log", api_key=self.api_key)
            self.assertEqual(status, 200)
            self.assertIn(b"[INTERRUPTED]", log)

    def test_cancel_after_report_written_before_executor_returns(self):
        jobs = f"{self.base_url}/api/v1/jobs"
        job_id = "late-cancel"
        url = f"{jobs}/{job_id}"
        self.behavior_by_job[job_id] = "pause_after_report"
        body = {"job_id": job_id, "parental_pdb_base64": base64.b64encode(SAMPLE_PDB.encode()).decode("ascii")}
        try:
            self.assertEqual(_http_json(jobs, method="POST", api_key=self.api_key, body=body)[0], 202)
            self.assertTrue(self.running_started.wait(timeout=3.0))
            batch = self.dep.output_dir / job_id / "delivery" / "batch_report.json"
            self.assertTrue(json.loads(batch.read_text(encoding="utf-8"))["final_report"])
            self.assertEqual(_http_json(f"{url}/cancel", method="POST", api_key=self.api_key)[0], 200)
        finally:
            self.cancel_gate.set()

        snap = self._wait_terminal(job_id)
        self.assertEqual(snap["status"], "cancelled")
        self.assertEqual(snap["delivery_status"], "interrupted")
        self.assertFalse(snap["delivery_complete"])
        status, report = _http_json(f"{url}/report", api_key=self.api_key)
        self.assertEqual(status, 200)
        self.assertEqual(report["delivery_status"], "interrupted")
        self.assertFalse(report["final_report"])
        status, _ = _http_raw(f"{url}/artifacts/delivery/batch_report.json", api_key=self.api_key)
        self.assertIn(status, (403, 404, 409))
        status, log = _http_raw(f"{url}/artifacts/job.log", api_key=self.api_key)
        self.assertEqual(status, 200)
        self.assertIn(b"[INTERRUPTED]", log)

    def test_delete_cancelled_queue_entry_then_reuse_id(self):
        jobs = f"{self.base_url}/api/v1/jobs"
        body = {"parental_pdb_base64": base64.b64encode(SAMPLE_PDB.encode()).decode("ascii")}
        self.behavior_by_job["blocker"] = "block_for_cancel"
        self.manager.submit_job({**body, "job_id": "blocker"})
        self.assertTrue(self.running_started.wait(timeout=3.0))

        self.manager.submit_job({**body, "job_id": "reuse", "parental_filename": "old.pdb"})
        url = f"{jobs}/reuse"
        self.assertEqual(_http_json(url, method="DELETE", api_key=self.api_key)[0], 409)
        self.assertEqual(self.manager.cancel_job("reuse")["status"], "cancelled")
        self.assertEqual(_http_json(url, method="DELETE", api_key=self.api_key)[0], 200)

        with patch.object(self.manager, "_executor", wraps=self.manager._executor) as execute:
            self.manager.submit_job({**body, "job_id": "reuse", "parental_filename": "new.pdb"})
            self.manager.cancel_job("blocker")
            self.assertEqual(self._wait_terminal("reuse")["status"], "completed")
            execute.assert_called_once()
            self.assertEqual(execute.call_args.kwargs["input_pdb"].name, "new.pdb")

    def test_delete_protects_unmanaged_files_and_can_retry_cleanup(self):
        jobs = f"{self.base_url}/api/v1/jobs"
        source = self.tmp_path / "source.pdb"
        source.write_text(SAMPLE_PDB, encoding="utf-8")
        body = {"parental_pdb_path": str(source), "job_id": "existing"}
        existing = self.dep.output_dir / "existing"
        existing.mkdir()
        for endpoint in (jobs, f"{jobs}/validate"):
            self.assertEqual(_http_json(endpoint, method="POST", api_key=self.api_key, body=body)[0], 409)
        self.manager.store.create_job(job_id="mismatch", job_dir=existing, params={})
        self.manager.store.update_job("mismatch", status="failed", finished=True)
        self.assertEqual(_http_json(f"{jobs}/mismatch", method="DELETE", api_key=self.api_key)[0], 409)
        self.assertTrue(existing.is_dir())

        retry_body = {**body, "job_id": "retry"}
        with patch("carpnn.service.manager.shutil.copy2", side_effect=PermissionError):
            with self.assertRaises(PermissionError):
                self.manager.submit_job(retry_body)
        self.assertIsNone(self.manager.store.get_job("retry"))
        self.assertFalse((self.dep.output_dir / "retry").exists())
        self.manager.submit_job(retry_body)
        self._wait_terminal("retry")
        with patch("carpnn.service.manager.shutil.rmtree", side_effect=PermissionError):
            code, error = _http_json(f"{jobs}/retry", method="DELETE", api_key=self.api_key)
            self.assertEqual((code, error["error"]["code"]), (500, "JOB_DELETE_FAILED"))
        self.assertIsNotNone(self.manager.store.get_job("retry"))
        self.assertEqual(_http_json(f"{jobs}/retry", method="DELETE", api_key=self.api_key)[0], 200)
        self.assertEqual(source.read_text(encoding="utf-8"), SAMPLE_PDB)

    def test_insufficient_diffusion_samples_rejected_before_job_creation(self):
        b64 = base64.b64encode(SAMPLE_PDB.encode("utf-8")).decode("ascii")
        for count in range(1, 5):
            with self.subTest(count=count):
                job_id = f"too-few-{count}"
                status, body = _http_json(
                    f"{self.base_url}/api/v1/jobs",
                    method="POST",
                    api_key=self.api_key,
                    body={"job_id": job_id, "boltz_diffusion_samples": count, "parental_pdb_base64": b64},
                )
                self.assertEqual(status, 422)
                self.assertEqual(body["error"]["code"], "INVALID_PARAMETERS")
                self.assertIn("boltz_diffusion_samples", body["error"]["message"])
                self.assertIn("at least 5 diffusion samples", body["error"]["message"])
                self.assertIsNone(self.manager.store.get_job(job_id))
                self.assertFalse((self.dep.output_dir / job_id).exists())

    def test_defaults_expose_temperature_without_creating_jobs(self):
        url = f"{self.base_url}/api/v1"
        status, defaults = _http_json(f"{url}/defaults", api_key=self.api_key)
        self.assertEqual(status, 200)
        params = defaults["default_job_parameters"]
        self.assertEqual(params["temperature"], self.config.JobParameters().temperature)
        self.assertEqual(params["min_hamming_distance"], 0)
        self.assertNotIn("sampling_temp", params)
        status, result = _http_json(f"{url}/jobs", api_key=self.api_key)
        self.assertEqual(status, 200)
        self.assertEqual(result["jobs"], [])

    def test_auth_health_defaults_and_all_four_delivery_scenarios(self):
        before_sha = self.config.sha256_file(DEFAULT_FILTERS)
        b64 = base64.b64encode(SAMPLE_PDB.encode("utf-8")).decode("ascii")

        # Health open; API requires X-API-Key
        st, health = _http_json(f"{self.base_url}/health")
        self.assertEqual(st, 200)
        self.assertEqual(health["status"], "ok")
        self.assertTrue(health["api_auth_enabled"])

        st_unauth, _ = _http_json(f"{self.base_url}/api/v1/defaults")
        self.assertEqual(st_unauth, 401)

        st_def, defs = _http_json(f"{self.base_url}/api/v1/defaults", api_key=self.api_key)
        self.assertEqual(st_def, 200)
        self.assertEqual(defs["filter_schema"]["total_top_level_keys"], 222)
        self.assertEqual(len(defs["filter_schema"]["enabled_categories"]), 18)
        self.assertEqual(len(defs["filter_schema"]["enabled_top_level_keys"]), 61)

        # Scenario 1: completed_with_hits + custom override + artifact downloads
        self.behavior_by_job["sim-hit"] = "with_hits"
        st, sub = _http_json(
            f"{self.base_url}/api/v1/jobs",
            method="POST",
            api_key=self.api_key,
            body={
                "job_id": "sim-hit",
                "parental_filename": "p.pdb",
                "parental_pdb_base64": b64,
                "interface_designs": 2,
                "non_interface_designs": 3,
                "min_hamming_distance": 4,
                "threshold_overrides": {"dG": -10.0},
            },
        )
        self.assertEqual(st, 202)
        snap = self._wait_terminal("sim-hit")
        self.assertEqual(snap["status"], "completed")
        self.assertEqual(snap["delivery_status"], "completed_with_hits")
        self.assertTrue(snap["delivery_complete"])
        st_can, _ = _http_json(f"{self.base_url}/api/v1/jobs/sim-hit/cancel", method="POST", api_key=self.api_key)
        self.assertEqual(st_can, 409)

        st_rep, rep = _http_json(f"{self.base_url}/api/v1/jobs/sim-hit/report", api_key=self.api_key)
        self.assertEqual(st_rep, 200)
        self.assertEqual(rep["summary"]["selected_count"], 1)
        sel0 = rep["selected_candidates"][0]
        # Download complex PDB, monomer PDB, TSV, and effective_config.json
        for rel in (
            f"delivery/{sel0['complex_structure']['relative_path']}",
            f"delivery/{sel0['monomer_structure']['relative_path']}",
            "delivery/all_candidates_metrics.tsv",
            "effective_config.json",
        ):
            code, raw = _http_raw(f"{self.base_url}/api/v1/jobs/sim-hit/artifacts/{rel}", api_key=self.api_key)
            self.assertEqual(code, 200)
            self.assertGreater(len(raw), 10)
            self.assertNotIn(self.api_key.encode(), raw)

        # Path traversal blocked
        code_trav, _ = _http_raw(
            f"{self.base_url}/api/v1/jobs/sim-hit/artifacts/..%2F..%2Fetc%2Fpasswd", api_key=self.api_key
        )
        self.assertIn(code_trav, (400, 403, 404))

        # Scenario 2: completed_zero_hits (and verify Job A override did NOT leak!)
        self.behavior_by_job["sim-zero"] = "zero_hits"
        st, _ = _http_json(
            f"{self.base_url}/api/v1/jobs",
            method="POST",
            api_key=self.api_key,
            body={"job_id": "sim-zero", "parental_filename": "p.pdb", "parental_pdb_base64": b64},
        )
        self.assertEqual(st, 202)
        snap_z = self._wait_terminal("sim-zero")
        self.assertEqual(snap_z["delivery_status"], "completed_zero_hits")
        self.assertTrue(snap_z["delivery_complete"])
        _, cfg_z_raw = _http_raw(f"{self.base_url}/api/v1/jobs/sim-zero/artifacts/effective_config.json", api_key=self.api_key)
        cfg_z = json.loads(cfg_z_raw.decode("utf-8"))
        self.assertEqual(cfg_z["effective_filters"]["Average_dG"]["threshold"], 0)
        self.assertIsNone(cfg_z["effective_filters"]["3_dG"]["threshold"])

        # Scenario 3: incomplete_delivery (missing monomer attachment)
        self.behavior_by_job["sim-inc"] = "missing_monomer_attachment"
        st, _ = _http_json(
            f"{self.base_url}/api/v1/jobs",
            method="POST",
            api_key=self.api_key,
            body={"job_id": "sim-inc", "parental_filename": "p.pdb", "parental_pdb_base64": b64},
        )
        self.assertEqual(st, 202)
        snap_inc = self._wait_terminal("sim-inc")
        self.assertEqual(snap_inc["status"], "incomplete")
        self.assertEqual(snap_inc["delivery_status"], "incomplete_delivery")
        self.assertFalse(snap_inc["delivery_complete"])
        _, rep_inc = _http_json(f"{self.base_url}/api/v1/jobs/sim-inc/report", api_key=self.api_key)
        self.assertFalse(rep_inc["delivery_complete"])
        self.assertTrue(any("missing_monomer_structure" in x for x in rep_inc["missing_items"]))

        # Scenario 4: interrupted / cancelled job
        self.behavior_by_job["sim-cancel"] = "block_for_cancel"
        st, _ = _http_json(
            f"{self.base_url}/api/v1/jobs",
            method="POST",
            api_key=self.api_key,
            body={"job_id": "sim-cancel", "parental_filename": "p.pdb", "parental_pdb_base64": b64},
        )
        self.assertEqual(st, 202)
        self.assertTrue(self.running_started.wait(timeout=3.0))
        # While running, /report must return 409 Conflict
        st_early, _ = _http_json(f"{self.base_url}/api/v1/jobs/sim-cancel/report", api_key=self.api_key)
        self.assertEqual(st_early, 409)
        # Cancel
        st_can, _ = _http_json(f"{self.base_url}/api/v1/jobs/sim-cancel/cancel", method="POST", api_key=self.api_key)
        self.assertEqual(st_can, 200)
        snap_can = self._wait_terminal("sim-cancel")
        self.assertEqual(snap_can["status"], "cancelled")
        self.assertEqual(snap_can["delivery_status"], "interrupted")
        self.assertFalse(snap_can["delivery_complete"])
        _, rep_can = _http_json(f"{self.base_url}/api/v1/jobs/sim-cancel/report", api_key=self.api_key)
        self.assertFalse(rep_can["final_report"])

        # Invalid parameters rejected upfront with 422
        st_bad, _ = _http_json(
            f"{self.base_url}/api/v1/jobs",
            method="POST",
            api_key=self.api_key,
            body={
                "job_id": "sim-bad",
                "parental_filename": "p.pdb",
                "parental_pdb_base64": b64,
                "threshold_overrides": {"PackStat": 0.5},
            },
        )
        self.assertEqual(st_bad, 422)

        # Official default JSON untouched
        self.assertEqual(before_sha, self.config.sha256_file(DEFAULT_FILTERS))


if __name__ == "__main__":
    unittest.main()
