"""Background job queue manager and worker lifecycle for CARPNN service."""

from __future__ import annotations

import base64
import binascii
from contextlib import ExitStack
from dataclasses import asdict
from datetime import datetime, timezone
import io
import json
from pathlib import Path
import queue
import re
import secrets
import shutil
import threading
from typing import Any, Callable, Mapping

from .. import config, delivery, metrics, pipeline_v2
from .store import JobStore


SAFE_JOB_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,128}$")
SAFE_FILENAME_RE = re.compile(r"^[A-Za-z0-9._-]{1,128}$")
MAX_PDB_BYTES = 25 * 1024 * 1024  # 25 MiB
TERMINAL_STATES = ("completed", "incomplete", "failed", "cancelled")

JobExecutor = Callable[..., dict[str, Any]]


class ServiceError(Exception):
    def __init__(self, status_code: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message


class JobManager:
    def __init__(
        self,
        deployment: config.DeploymentConfig,
        *,
        executor: JobExecutor | None = None,
    ) -> None:
        self.deployment = deployment
        self.deployment.output_dir.mkdir(parents=True, exist_ok=True)
        self.store = JobStore(self.deployment.output_dir / "service_state.sqlite3")
        self.store.recover_interrupted_jobs()
        self._executor = executor or pipeline_v2.run_service_job
        self._queue: queue.Queue[tuple[str, Path, config.JobParameters, threading.Event] | None] = queue.Queue()
        self._cancel_events: dict[str, threading.Event] = {}
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._workers: list[threading.Thread] = []
        self._started = False

    def start(self) -> None:
        with self._lock:
            if self._started:
                return
            self._stop_event.clear()
            n_workers = max(1, self.deployment.max_concurrent_jobs)
            for idx in range(n_workers):
                t = threading.Thread(
                    target=self._worker_loop,
                    name=f"carpnn-worker-{idx}",
                    daemon=True,
                )
                t.start()
                self._workers.append(t)
            self._started = True

    def shutdown(self, timeout: float = 10.0) -> None:
        with self._lock:
            if not self._started:
                return
            self._stop_event.set()
            for ev in self._cancel_events.values():
                ev.set()
            for _ in self._workers:
                self._queue.put(None)
            workers = list(self._workers)
            self._workers.clear()
            self._started = False
        for t in workers:
            t.join(timeout=timeout)

    def health(self) -> dict[str, Any]:
        jobs = self.store.list_jobs(limit=1000)
        queued = sum(1 for j in jobs if j["status"] == "queued")
        running = sum(1 for j in jobs if j["status"] == "running")
        usage = shutil.disk_usage(self.deployment.output_dir)
        git_ver = config.current_git_version(self.deployment.repo_root)
        return {
            "status": "ok",
            "service": "carpnn",
            "version": git_ver,
            "gpu_id": self.deployment.gpu_id,
            "output_dir": str(self.deployment.output_dir),
            "queued_jobs": queued,
            "running_jobs": running,
            "max_concurrent_jobs": self.deployment.max_concurrent_jobs,
            "api_auth_enabled": bool(self.deployment.api_key),
            "msa_server_url": self.deployment.msa_server_url,
            "msa_egress_policy": self.deployment.msa_egress_policy,
            "disk": {
                "total_bytes": usage.total,
                "used_bytes": usage.used,
                "free_bytes": usage.free,
            },
        }

    def defaults_payload(self) -> dict[str, Any]:
        official, digest, path = config.load_official_default_filters(self.deployment.default_filters_path)
        schema = metrics.inspect_filter_schema(official)
        default_params = config.JobParameters.from_dict({})
        return {
            "version": config.current_git_version(self.deployment.repo_root),
            "official_filter_source": {
                "path": str(path),
                "sha256": digest,
                "read_only": True,
            },
            "filter_schema": schema,
            "official_default_filters": official,
            "default_job_parameters": asdict(default_params),
            "override_semantics": (
                "Omitted threshold fields retain official defaults verbatim. "
                "When a user explicitly passes a threshold for an official default-enabled metric, "
                "that threshold is applied uniformly across all 5 Boltz2 outputs (1..5) and Average."
            ),
            "mandatory_analyses": list(delivery.REQUIRED_MANDATORY_STAGES),
        }

    def _job_dir(self, job_id: str) -> Path:
        db_name = self.store.db_path.name.casefold()
        if (
            not SAFE_JOB_ID_RE.fullmatch(job_id)
            or job_id.endswith(".")
            or Path(job_id).is_reserved()
            or job_id.casefold() in (db_name, db_name + "-wal", db_name + "-shm", db_name + "-journal")
        ):
            raise ServiceError(422, "INVALID_JOB_ID", f"Invalid job_id: {job_id!r}")
        return self.deployment.output_dir.resolve() / job_id

    def validate_job(self, body: Mapping[str, Any]) -> dict[str, Any]:
        return self._prepare_job(body, validate_only=True)

    def submit_job(self, body: Mapping[str, Any]) -> dict[str, Any]:
        return self._prepare_job(body, validate_only=False)

    def _prepare_job(self, body: Mapping[str, Any], *, validate_only: bool) -> dict[str, Any]:
        if not isinstance(body, Mapping):
            raise ServiceError(400, "INVALID_BODY", "Request body must be a JSON object.")

        raw_job_id = body.get("job_id")
        if raw_job_id is None:
            stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
            job_id = f"carpnn-{stamp}-{secrets.token_hex(3)}"
        else:
            job_id = str(raw_job_id).strip()

        job_dir = self._job_dir(job_id)
        if self.store.get_job(job_id) is not None or job_dir.exists() or job_dir.is_symlink():
            raise ServiceError(409, "JOB_ALREADY_EXISTS", f"Job already exists: {job_id}")

        # Extract structure input
        pdb_b64 = body.get("parental_pdb_base64")
        pdb_path_str = body.get("parental_pdb_path")
        pdb_filename = str(body.get("parental_filename") or "parental.pdb").strip()
        if not SAFE_FILENAME_RE.match(pdb_filename):
            raise ServiceError(422, "INVALID_FILENAME", f"Invalid parental_filename: {pdb_filename!r}")
        if not pdb_filename.lower().endswith(".pdb"):
            pdb_filename += ".pdb"

        if bool(pdb_b64) == bool(pdb_path_str):
            raise ServiceError(
                422,
                "INVALID_INPUT_STRUCTURE",
                "Provide exactly one of 'parental_pdb_base64' or 'parental_pdb_path'.",
            )

        pdb_bytes: bytes | None = None
        src_pdb_path: Path | None = None
        if pdb_b64:
            try:
                pdb_bytes = base64.b64decode(str(pdb_b64), validate=True)
            except (binascii.Error, ValueError) as exc:
                raise ServiceError(422, "INVALID_BASE64", "parental_pdb_base64 is not valid base64.") from exc
            if not pdb_bytes or len(pdb_bytes) > MAX_PDB_BYTES:
                raise ServiceError(413, "STRUCTURE_TOO_LARGE", "Parental PDB size is invalid or exceeds 25 MiB.")
        else:
            src_pdb_path = Path(str(pdb_path_str))
            if not src_pdb_path.is_file():
                raise ServiceError(422, "INPUT_NOT_FOUND", f"parental_pdb_path not found: {src_pdb_path}")

        # Extract and validate JobParameters + threshold overrides upfront
        param_keys = set(config.JobParameters.__dataclass_fields__.keys())
        raw_params = {k: v for k, v in body.items() if k in param_keys}
        ignored_meta = {"job_id", "parental_pdb_base64", "parental_pdb_path", "parental_filename"}
        unknown_keys = set(body.keys()) - param_keys - ignored_meta
        if unknown_keys:
            raise ServiceError(422, "UNKNOWN_PARAMETERS", f"Unknown request field(s): {sorted(unknown_keys)}")
        for key in ("design_chain", "target_chain"):
            if raw_params.get(key) is not None and not isinstance(raw_params[key], str):
                raise ServiceError(422, "INVALID_PARAMETERS", f"{key} must be a string.")

        # Resolve & validate design_chain / target_chain upfront when binder_sequence or target_sequence is supplied
        chain_resolution: dict[str, Any] | None = None
        if raw_params.get("binder_sequence") is not None or raw_params.get("target_sequence") is not None:
            explicit_design = raw_params.get("design_chain")
            explicit_target = raw_params.get("target_chain")
            pdb_source: Path | io.StringIO = (
                io.StringIO(pdb_bytes.decode("utf-8", errors="replace"))
                if pdb_bytes is not None
                else src_pdb_path  # type: ignore[assignment]
            )
            try:
                resolved_design, resolved_target, chain_resolution = pipeline_v2.resolve_chains_for_complex(
                    pdb_source,
                    design_chain=explicit_design,
                    target_chain=explicit_target,
                    target_sequence=raw_params.get("target_sequence"),
                    binder_sequence=raw_params.get("binder_sequence"),
                )
            except (TypeError, ValueError) as exc:
                raise ServiceError(422, "INVALID_CHAIN_RESOLUTION", str(exc)) from exc
            raw_params["design_chain"] = resolved_design
            raw_params["target_chain"] = resolved_target

        try:
            params = config.JobParameters.from_dict(raw_params)
            effective_cfg = config.create_effective_task_config(params, self.deployment, job_id=job_id)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ServiceError(422, "INVALID_PARAMETERS", str(exc)) from exc

        details = {"filter_override_audit": effective_cfg["filter_override_audit"]}
        if chain_resolution is not None:
            effective_cfg["chain_resolution"] = chain_resolution
            details["chain_resolution"] = chain_resolution
        if validate_only:
            return {"valid": True, "params": effective_cfg["job_parameters"], **details}

        # Never adopt an existing directory as a deletable job.
        try:
            job_dir.mkdir()
        except FileExistsError as exc:
            raise ServiceError(409, "JOB_ALREADY_EXISTS", f"Job already exists: {job_id}") from exc
        with ExitStack() as rollback:
            rollback.callback(shutil.rmtree, job_dir, ignore_errors=True)
            input_dir = job_dir / "input_structure"
            input_dir.mkdir()
            staged_pdb = input_dir / pdb_filename
            if pdb_bytes is not None:
                staged_pdb.write_bytes(pdb_bytes)
            else:
                assert src_pdb_path is not None
                shutil.copy2(src_pdb_path, staged_pdb)

            config.archive_task_config(job_dir, effective_cfg)
            cancel_event = threading.Event()
            with self._lock:
                snapshot = self.store.create_job(job_id=job_id, job_dir=job_dir, params=effective_cfg["job_parameters"])
                rollback.pop_all()
                self._cancel_events[job_id] = cancel_event
                self._queue.put((job_id, staged_pdb, params, cancel_event))
        return {**snapshot, **details}

    def get_job(self, job_id: str) -> dict[str, Any]:
        job = self.store.get_job(job_id)
        if job is None:
            raise ServiceError(404, "JOB_NOT_FOUND", f"Job not found: {job_id}")
        return job

    def list_jobs(self, limit: int = 100) -> list[dict[str, Any]]:
        return self.store.list_jobs(limit=limit)

    def delete_job(self, job_id: str) -> dict[str, Any]:
        with self._lock:
            job = self.get_job(job_id)
            if job["status"] not in TERMINAL_STATES:
                raise ServiceError(409, "INVALID_JOB_STATE", "Cancel the job and wait for it to finish before deleting.")
            job_dir = self._job_dir(job_id)
            if Path(job["job_dir"]) != job_dir or job_dir.is_symlink() or job_dir.resolve() != job_dir:
                raise ServiceError(409, "UNSAFE_JOB_DIRECTORY", "Job directory does not match its managed path.")
            try:
                if job_dir.exists():
                    shutil.rmtree(job_dir)
            except OSError as exc:
                raise ServiceError(500, "JOB_DELETE_FAILED", "Could not remove job files. Retry deletion.") from exc
            if not self.store.delete_job(job_id):
                raise ServiceError(409, "INVALID_JOB_STATE", "Job no longer eligible for deletion.")
            self._cancel_events.pop(job_id, None)
            return {"job_id": job_id, "deleted": True}

    def cancel_job(self, job_id: str) -> dict[str, Any]:
        with self._lock:
            return self._cancel_job_locked(job_id)

    def _cancel_job_locked(self, job_id: str) -> dict[str, Any]:
        job = self.get_job(job_id)
        if job["status"] in TERMINAL_STATES:
            raise ServiceError(409, "INVALID_JOB_STATE", f"Job {job_id} is already in terminal state {job['status']}.")
        ev = self._cancel_events.get(job_id)
        if ev is not None:
            ev.set()
        if job["status"] == "queued":
            job_dir = Path(job["job_dir"])
            delivery.build_interrupted_report(
                job_id=job_id,
                job_dir=job_dir,
                failed_stage="queued",
                reason="Cancelled by caller before execution started",
                completed_stages=[],
            )
            updated = self.store.update_job(
                job_id,
                status="cancelled",
                stage="cancelled",
                message="Cancelled while queued",
                delivery_status=delivery.DELIVERY_INTERRUPTED,
                delivery_complete=False,
                error={"code": "JOB_CANCELLED", "message": "Cancelled while queued"},
                finished=True,
            )
            assert updated is not None
            self._cancel_events.pop(job_id, None)
            return updated
        updated = self.store.update_job(job_id, message="Cancellation requested")
        assert updated is not None
        return updated

    def get_report(self, job_id: str) -> dict[str, Any]:
        job = self.get_job(job_id)
        if job["status"] in ("queued", "running"):
            raise ServiceError(
                409,
                "JOB_NOT_FINISHED",
                f"Job {job_id} is currently {job['status']} (stage={job['stage']}, progress={job['progress_percent']}%).",
            )
        job_dir = Path(job["job_dir"])
        batch_report = job_dir / "delivery" / "batch_report.json"
        if job["status"] in ("completed", "incomplete") and batch_report.is_file():
            return json.loads(batch_report.read_text(encoding="utf-8"))
        interrupted_report = job_dir / "interrupted_report.json"
        if interrupted_report.is_file():
            return json.loads(interrupted_report.read_text(encoding="utf-8"))
        raise ServiceError(500, "REPORT_MISSING", f"No final or interrupted report found for job {job_id}.")

    def resolve_artifact_path(self, job_id: str, rel_path: str) -> Path:
        job = self.get_job(job_id)
        clean_rel = rel_path.lstrip("/")
        if not clean_rel or ".." in Path(clean_rel).parts:
            raise ServiceError(400, "INVALID_ARTIFACT_PATH", "Artifact path traversal is forbidden.")
        job_root = Path(job["job_dir"]).resolve()
        candidate = (job_root / clean_rel).resolve()
        try:
            candidate.relative_to(job_root)
        except ValueError as exc:
            raise ServiceError(403, "ARTIFACT_OUT_OF_SCOPE", "Artifact path escapes job directory.") from exc
        if job["status"] not in ("completed", "incomplete") and candidate == job_root / "delivery" / "batch_report.json":
            raise ServiceError(409, "REPORT_NOT_PUBLISHED", "No batch report was published for this job.")
        if not candidate.is_file():
            raise ServiceError(404, "ARTIFACT_NOT_FOUND", f"Artifact not found: {clean_rel}")
        return candidate

    def _worker_loop(self) -> None:
        while not self._stop_event.is_set():
            item = self._queue.get()
            if item is None:
                self._queue.task_done()
                return
            try:
                self._run_one(*item)
            finally:
                self._queue.task_done()

    def _run_one(
        self, job_id: str, staged_pdb: Path, params: config.JobParameters, cancel_event: threading.Event
    ) -> None:
        with self._lock:
            # A cancelled queue entry can outlive deletion and reuse of its job ID.
            if self._cancel_events.get(job_id) is not cancel_event:
                return
            current = self.store.get_job(job_id)
            if current is None or current["status"] != "queued":
                return
            if cancel_event.is_set():
                self._cancel_job_locked(job_id)
                return
            job_dir = Path(current["job_dir"])
            self.store.update_job(
                job_id,
                status="running",
                stage="starting",
                progress_percent=1,
                message="Starting CARPNN batch workflow",
                started=True,
            )

        def on_progress(stage: str, pct: int, detail: str) -> None:
            with self._lock:
                if not cancel_event.is_set():
                    self.store.update_job(job_id, stage=stage, progress_percent=pct, message=detail)

        report: dict[str, Any] = {}
        outcome: dict[str, Any] | None = None
        cancel_reason = "Job cancelled by caller"
        try:
            report = self._executor(
                job_id=job_id,
                input_pdb=staged_pdb,
                params=params,
                deployment=self.deployment,
                job_dir=job_dir,
                on_progress=on_progress,
                cancel_event=cancel_event,
            )
            d_status = str(report.get("delivery_status", delivery.DELIVERY_INCOMPLETE))
            d_complete = bool(report.get("delivery_complete", False))
            if d_complete:
                outcome = dict(
                    status="completed",
                    stage="completed",
                    progress_percent=100,
                    message=f"Completed ({d_status}, selected={report.get('summary', {}).get('selected_count', 0)})",
                    delivery_status=d_status,
                    delivery_complete=True,
                )
            else:
                outcome = dict(
                    status="incomplete",
                    stage="batch_delivery",
                    progress_percent=100,
                    message=f"Delivery incomplete: {len(report.get('missing_items', []))} missing item(s)",
                    delivery_status=d_status,
                    delivery_complete=False,
                    error={
                        "code": "INCOMPLETE_DELIVERY",
                        "message": "Batch delivery failed completeness verification",
                        "missing_items": report.get("missing_items", []),
                    },
                )
        except pipeline_v2.JobCancelledError as exc:
            cancel_reason = str(exc)
        except Exception as exc:
            outcome = dict(
                status="failed",
                stage="failed",
                message=f"{type(exc).__name__}: {exc}",
                delivery_status=delivery.DELIVERY_INTERRUPTED,
                delivery_complete=False,
                error={"code": type(exc).__name__, "message": str(exc)},
            )

        # Serialize final publication with cancel_job, including cancellation during packaging.
        with self._lock:
            if outcome is None or cancel_event.is_set():
                if not (job_dir / "interrupted_report.json").is_file():
                    try:
                        with (job_dir / "job.log").open("a", encoding="utf-8") as log:
                            log.write(f"[INTERRUPTED] {cancel_reason}\n")
                        delivery.build_interrupted_report(
                            job_id=job_id,
                            job_dir=job_dir,
                            failed_stage=self.get_job(job_id)["stage"],
                            reason=cancel_reason,
                            log_path=str(job_dir / "job.log"),
                            effective_config=report,
                            completed_stages=report.get("mandatory_analysis_evidence", {}).get("completed_stages", []),
                        )
                    except OSError as exc:
                        cancel_reason += f" (could not write interruption report: {exc})"
                outcome = dict(
                    status="cancelled",
                    stage="cancelled",
                    message=cancel_reason,
                    delivery_status=delivery.DELIVERY_INTERRUPTED,
                    delivery_complete=False,
                    error={"code": "JOB_CANCELLED", "message": cancel_reason},
                )
            self.store.update_job(job_id, **outcome, finished=True)
            self._cancel_events.pop(job_id, None)
