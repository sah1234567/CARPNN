"""External MSA API integration with data-egress governance and silent-failure detection (Req #6)."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import inspect
import json
import os
from pathlib import Path
import shutil
import subprocess
import threading
import time
from typing import Any, Callable, Mapping, Sequence

import yaml

from .config import DeploymentConfig, sanitize_for_archive
from .legacy.runtime import CommandResult, CommandRunner, JobCancelledError, default_command_runner


VALID_EGRESS_POLICIES = ("target_only", "both_chains")
DEFAULT_ONLINE_MAX_ATTEMPTS = 3
DEFAULT_RETRY_BACKOFF_SECONDS: tuple[float, ...] = (15.0, 30.0)
_NON_RETRYABLE_ERROR_MARKERS = (
    "cuda out of memory",
    "out of memory",
    "cublas_status_alloc_failed",
    "no cuda gpus are available",
    "cuda error:",
    "no such option",
    "unrecognized arguments",
)


class ExternalMSAError(RuntimeError):
    """Raised when external MSA fetching or downstream Boltz prediction fails."""

    def __init__(
        self,
        message: str,
        *,
        provider_url: str,
        stage: str,
        returncode: int | None = None,
        stderr_tail: str = "",
    ) -> None:
        super().__init__(message)
        self.provider_url = provider_url
        self.stage = stage
        self.returncode = returncode
        self.stderr_tail = stderr_tail


@dataclass(frozen=True)
class BoltzCandidate:
    prediction_name: str
    binder_seq: str
    target_seq: str
    target_chains: tuple[tuple[str, str], ...] = ()

    def resolved_target_chains(self) -> tuple[tuple[str, str], ...]:
        if self.target_chains:
            return self.target_chains
        return (("B", self.target_seq),)


def _group_target_entities(target_chains: Sequence[tuple[str, str]]) -> list[tuple[list[str], str]]:
    """Group target chains with identical sequences into shared Boltz protein entities."""
    grouped: list[tuple[list[str], str]] = []
    by_seq: dict[str, list[str]] = {}
    for cid, seq in target_chains:
        if seq in by_seq:
            by_seq[seq].append(cid)
        else:
            ids = [cid]
            by_seq[seq] = ids
            grouped.append((ids, seq))
    return grouped


def _seq_sha256(seq: str) -> str:
    return hashlib.sha256(seq.encode("utf-8")).hexdigest()


def write_boltz_complex_yaml(
    yaml_path: Path,
    *,
    binder_seq: str,
    target_seq: str = "",
    binder_msa: str | None = "empty",
    target_msa: str | None = None,
    target_chains: Sequence[tuple[str, str]] | None = None,
    target_msas: Mapping[str, str | None] | None = None,
) -> Path:
    """Write a Boltz v1 YAML for a binder (chain A) + single- or multi-chain target complex.

    Note: Boltz 2.2.1 forbids mixing an explicit MSA file path with an omitted
    `msa` field in the same YAML, whereas `msa: empty` paired with an omitted
    `msa` field succeeds and queries the external MSA server only for target chain(s).
    """
    resolved_targets = list(target_chains) if target_chains else [("B", target_seq)]
    entities = _group_target_entities(resolved_targets)

    entity_msas: list[str | None] = []
    for _ids, seq in entities:
        if target_msas is not None:
            entity_msas.append(target_msas.get(seq))
        else:
            entity_msas.append(target_msa)

    has_auto = binder_msa is None or any(m is None for m in entity_msas)
    has_file = (binder_msa not in (None, "empty")) or any(m not in (None, "empty") for m in entity_msas)
    if has_auto and has_file:
        raise ValueError("Cannot mix custom file MSA with auto-generated MSA in Boltz 2.2.1")

    protein_a: dict[str, Any] = {"id": "A", "sequence": binder_seq}
    if binder_msa is not None:
        protein_a["msa"] = binder_msa

    sequences: list[dict[str, Any]] = [{"protein": protein_a}]
    for (chain_ids, seq), ent_msa in zip(entities, entity_msas):
        entry: dict[str, Any] = {
            "id": chain_ids[0] if len(chain_ids) == 1 else list(chain_ids),
            "sequence": seq,
        }
        if ent_msa is not None:
            entry["msa"] = ent_msa
        sequences.append({"protein": entry})

    payload = {
        "version": 1,
        "sequences": sequences,
    }
    yaml_path.parent.mkdir(parents=True, exist_ok=True)
    with open(yaml_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(payload, f, sort_keys=False)
    return yaml_path


def _count_msa_rows(csv_path: Path) -> int:
    with open(csv_path, "r", encoding="utf-8") as f:
        lines = [line for line in f if line.strip()]
    return max(0, len(lines) - 1)


def _verify_candidate_outputs(
    predictions_root: Path,
    candidate_names: Sequence[str],
    expected_samples: int,
) -> list[str]:
    """Verify every expected model PDB and confidence/PAE/pLDDT artifact exists."""
    missing: list[str] = []
    pred_dirs = [p for p in predictions_root.rglob("predictions") if p.is_dir()]
    for name in candidate_names:
        found_dir = None
        for pd_dir in pred_dirs:
            cand = pd_dir / name
            if cand.is_dir():
                found_dir = cand
                break
        if found_dir is None:
            missing.append(f"{name}: missing prediction directory")
            continue
        for idx in range(expected_samples):
            stem = f"{name}_model_{idx}"
            for fname in (f"{stem}.pdb", f"confidence_{stem}.json", f"pae_{stem}.npz", f"plddt_{stem}.npz"):
                fpath = found_dir / fname
                if not fpath.is_file() or fpath.stat().st_size == 0:
                    missing.append(f"{name}: missing or empty {fname}")
    return missing


def _find_generated_target_msa(online_out_dir: Path, prediction_name: str, entity_idx: int = 1) -> Path | None:
    candidates = sorted(online_out_dir.rglob(f"msa/{prediction_name}_{entity_idx}.csv"))
    for p in candidates:
        if p.is_file() and p.stat().st_size > 0:
            return p
    return None


def _build_boltz_env(deployment: DeploymentConfig, *, include_msa_creds: bool) -> dict[str, str]:
    env: dict[str, str] = {
        "BOLTZ_CACHE": str(deployment.tools.boltz_cache),
        # Keep TMPDIR short to avoid AF_UNIX socket path length errors in PyTorch DataLoader.
        "TMPDIR": "/tmp" if os.name != "nt" else os.environ.get("TEMP", ""),
    }
    if deployment.gpu_id is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(deployment.gpu_id)
    if include_msa_creds:
        if deployment.msa_server_username:
            env["BOLTZ_MSA_USERNAME"] = deployment.msa_server_username
        if deployment.msa_server_password:
            env["BOLTZ_MSA_PASSWORD"] = deployment.msa_server_password
        if deployment.msa_api_key:
            env["BOLTZ_MSA_API_KEY"] = deployment.msa_api_key
    return env


def _tail_text(raw: Any, limit: int = 800) -> str:
    if raw is None:
        return ""
    if isinstance(raw, bytes):
        text = raw.decode("utf-8", errors="replace")
    else:
        text = str(raw)
    return text[-limit:]


def _is_non_retryable_output(text: str) -> bool:
    lowered = text.lower()
    return any(marker in lowered for marker in _NON_RETRYABLE_ERROR_MARKERS)


def _runner_accepts_timeout(runner: CommandRunner) -> bool:
    try:
        sig = inspect.signature(runner)
    except (TypeError, ValueError):
        return False
    for name, param in sig.parameters.items():
        if name == "timeout_seconds" or param.kind == inspect.Parameter.VAR_KEYWORD:
            return True
    return False


def _invoke_runner(
    runner: CommandRunner,
    cmd: Sequence[str],
    cwd: Path | None,
    env: Mapping[str, str] | None,
    *,
    timeout_seconds: float | None = None,
) -> CommandResult:
    if timeout_seconds is not None and _runner_accepts_timeout(runner):
        return runner(cmd, cwd, env, timeout_seconds=timeout_seconds)  # type: ignore[call-arg]
    return runner(cmd, cwd, env)


def _clean_online_attempt_outputs(folded_dir: Path) -> None:
    """Remove partial/corrupted outputs (including stale out.tar.gz) before retrying."""
    if not folded_dir.exists():
        return
    for child in list(folded_dir.iterdir()):
        if child.is_dir() and not child.is_symlink():
            shutil.rmtree(child, ignore_errors=True)
        else:
            try:
                child.unlink()
            except OSError:
                pass


def _wait_for_retry(delay: float, cancel_event: threading.Event | None) -> None:
    if cancel_event is not None:
        if cancel_event.is_set() or (delay > 0 and cancel_event.wait(delay)):
            raise JobCancelledError("Job cancelled while waiting to retry external MSA fetch")
    elif delay > 0:
        time.sleep(delay)


def _run_online_boltz_with_retry(
    *,
    online_cmd: Sequence[str],
    folded_dir: Path,
    deployment: DeploymentConfig,
    expected_candidates: Sequence[str],
    diffusion_samples: int,
    require_target_msa_for: Sequence[tuple[str, str, int]],
    runner: CommandRunner,
    audit: dict[str, Any],
    max_attempts: int,
    retry_backoff_seconds: Sequence[float],
    cancel_event: threading.Event | None,
    on_retry: Callable[[int, int, float, str], None] | None,
) -> dict[str, tuple[Path, int]]:
    timeout_seconds = float(deployment.msa_timeout_seconds) if deployment.msa_timeout_seconds > 0 else None

    for attempt in range(1, max_attempts + 1):
        if cancel_event is not None and cancel_event.is_set():
            raise JobCancelledError("Job cancelled before external MSA fetch attempt")
        if attempt > 1:
            _clean_online_attempt_outputs(folded_dir)

        attempt_error: ExternalMSAError | None = None
        retryable = True
        timed_out = False

        try:
            res = _invoke_runner(
                runner,
                online_cmd,
                None,
                _build_boltz_env(deployment, include_msa_creds=True),
                timeout_seconds=timeout_seconds,
            )
        except JobCancelledError:
            raise
        except (FileNotFoundError, PermissionError) as exc:
            retryable = False
            attempt_error = ExternalMSAError(
                f"External MSA Boltz executable error: {exc}",
                provider_url=deployment.msa_server_url,
                stage="online_msa_fetch",
                returncode=None,
                stderr_tail=_tail_text(exc),
            )
        except subprocess.TimeoutExpired as exc:
            timed_out = True
            tail = _tail_text(exc.stderr or exc.output)
            attempt_error = ExternalMSAError(
                f"External MSA Boltz run timed out after {deployment.msa_timeout_seconds}s "
                f"(attempt {attempt}/{max_attempts})",
                provider_url=deployment.msa_server_url,
                stage="online_msa_fetch",
                returncode=None,
                stderr_tail=tail,
            )
        except subprocess.CalledProcessError as exc:
            tail = _tail_text(exc.stderr or exc.output)
            retryable = not _is_non_retryable_output(tail)
            attempt_error = ExternalMSAError(
                f"External MSA Boltz run failed (exit code {exc.returncode})",
                provider_url=deployment.msa_server_url,
                stage="online_msa_fetch",
                returncode=exc.returncode,
                stderr_tail=tail,
            )
        else:
            tail = _tail_text(res.stderr or res.stdout)
            if res.returncode != 0:
                retryable = not _is_non_retryable_output(tail)
                attempt_error = ExternalMSAError(
                    f"External MSA Boltz run returned non-zero exit code {res.returncode}",
                    provider_url=deployment.msa_server_url,
                    stage="online_msa_fetch",
                    returncode=res.returncode,
                    stderr_tail=tail,
                )
            else:
                missing_online = _verify_candidate_outputs(folded_dir, expected_candidates, diffusion_samples)
                if missing_online:
                    retryable = not _is_non_retryable_output(tail)
                    attempt_error = ExternalMSAError(
                        "External MSA Boltz run exited 0 but failed to produce expected outputs: "
                        + "; ".join(missing_online[:5]),
                        provider_url=deployment.msa_server_url,
                        stage="online_msa_verification",
                        returncode=0,
                        stderr_tail=tail,
                    )
                else:
                    verified_msas: dict[str, tuple[Path, int]] = {}
                    for target_seq, lead_name, entity_idx in require_target_msa_for:
                        msa_csv = _find_generated_target_msa(folded_dir, lead_name, entity_idx=entity_idx)
                        if msa_csv is None:
                            attempt_error = ExternalMSAError(
                                f"External MSA server did not produce target MSA CSV for {lead_name} (entity {entity_idx})",
                                provider_url=deployment.msa_server_url,
                                stage="online_msa_verification",
                                returncode=0,
                                stderr_tail=tail,
                            )
                            break
                        row_count = _count_msa_rows(msa_csv)
                        if row_count <= 0:
                            attempt_error = ExternalMSAError(
                                f"Generated target MSA CSV for {lead_name} (entity {entity_idx}) is empty",
                                provider_url=deployment.msa_server_url,
                                stage="online_msa_verification",
                                returncode=0,
                                stderr_tail=tail,
                            )
                            break
                        verified_msas[target_seq] = (msa_csv, row_count)

                    if attempt_error is None:
                        audit["online_attempts"].append(
                            {
                                "attempt": attempt,
                                "status": "succeeded",
                                "returncode": 0,
                                "timed_out": False,
                            }
                        )
                        return verified_msas

        assert attempt_error is not None
        audit["online_attempts"].append(
            {
                "attempt": attempt,
                "status": "failed",
                "stage": attempt_error.stage,
                "returncode": attempt_error.returncode,
                "timed_out": timed_out,
                "retryable": retryable,
                "error": str(attempt_error),
            }
        )
        if not retryable or attempt >= max_attempts:
            raise attempt_error

        delay = (
            float(retry_backoff_seconds[min(attempt - 1, len(retry_backoff_seconds) - 1)])
            if retry_backoff_seconds
            else 0.0
        )
        if on_retry is not None:
            on_retry(attempt, max_attempts, delay, str(attempt_error))
        _wait_for_retry(delay, cancel_event)

    raise AssertionError("Unreachable: retry loop must either return or raise")


def run_boltz_batch_with_external_msa(
    candidates: Sequence[BoltzCandidate],
    work_dir: Path | str,
    deployment: DeploymentConfig,
    *,
    diffusion_samples: int = 5,
    recycling_steps: int = 10,
    runner: CommandRunner = default_command_runner,
    on_stage: Callable[[str], None] | None = None,
    on_retry: Callable[[int, int, float, str], None] | None = None,
    cancel_event: threading.Event | None = None,
    max_online_attempts: int = DEFAULT_ONLINE_MAX_ATTEMPTS,
    retry_backoff_seconds: Sequence[float] = DEFAULT_RETRY_BACKOFF_SECONDS,
) -> dict[str, Any]:
    """Run Boltz-2 predictions using external MSA API with target-only egress & MSA reuse."""
    if not candidates:
        raise ValueError("Candidate list cannot be empty.")
    if max_online_attempts < 1:
        raise ValueError(f"max_online_attempts must be >= 1, got {max_online_attempts}")

    policy = deployment.msa_egress_policy
    if policy not in VALID_EGRESS_POLICIES:
        raise ValueError(f"Unsupported msa_egress_policy {policy!r}; expected one of {VALID_EGRESS_POLICIES}")

    work = Path(work_dir)
    online_in_dir = work / "online_input"
    reuse_in_dir = work / "reuse_input"
    folded_dir = work / "folded"
    online_in_dir.mkdir(parents=True, exist_ok=True)
    reuse_in_dir.mkdir(parents=True, exist_ok=True)
    folded_dir.mkdir(parents=True, exist_ok=True)

    audit: dict[str, Any] = {
        "provider_url": deployment.msa_server_url,
        "egress_policy": policy,
        "auth_configured": bool(
            deployment.msa_server_username or deployment.msa_server_password or deployment.msa_api_key
        ),
        "msa_timeout_seconds": deployment.msa_timeout_seconds,
        "max_online_attempts": max_online_attempts,
        "online_attempts": [],
        "external_sequences_sent": [],
        "local_only_sequences_count": 0,
        "cached_target_msa_files": {},
        "online_candidates": [],
        "reuse_candidates": [],
        "status": "running",
        "error": None,
    }
    audit_path = work / "msa_egress_audit.json"

    try:
        # Group by target chain composition so we query the external MSA API at most once per unique target set.
        by_target: dict[tuple[tuple[str, str], ...], list[BoltzCandidate]] = {}
        for cand in candidates:
            by_target.setdefault(cand.resolved_target_chains(), []).append(cand)

        if policy == "target_only":
            audit["local_only_sequences_count"] = len(candidates)
            required_leads: list[tuple[str, str, int]] = []
            seen_target_seqs: set[str] = set()
            for target_chains, group in by_target.items():
                lead = group[0]
                entities = _group_target_entities(target_chains)
                for entity_idx, (chain_ids, t_seq) in enumerate(entities, start=1):
                    t_hash = _seq_sha256(t_seq)
                    audit["external_sequences_sent"].append(
                        {
                            "chain_role": "target",
                            "target_chains": list(chain_ids),
                            "candidate_used_for_query": lead.prediction_name,
                            "length": len(t_seq),
                            "sha256": t_hash,
                        }
                    )
                    if t_seq not in seen_target_seqs:
                        seen_target_seqs.add(t_seq)
                        required_leads.append((t_seq, lead.prediction_name, entity_idx))
                lead_yaml = online_in_dir / f"{lead.prediction_name}.yaml"
                write_boltz_complex_yaml(
                    lead_yaml,
                    binder_seq=lead.binder_seq,
                    target_seq=lead.target_seq,
                    target_chains=target_chains,
                    binder_msa="empty",
                    target_msa=None,
                )
                audit["online_candidates"].append(lead.prediction_name)

            if on_stage:
                on_stage("boltz_external_msa_fetch")
            online_cmd = [
                str(deployment.tools.boltz_path),
                "predict",
                str(online_in_dir),
                "--out_dir",
                str(folded_dir),
                "--cache",
                str(deployment.tools.boltz_cache),
                "--recycling_steps",
                str(recycling_steps),
                "--diffusion_samples",
                str(diffusion_samples),
                "--output_format",
                "pdb",
                "--use_msa_server",
                "--msa_server_url",
                deployment.msa_server_url,
                "--write_full_pae",
            ]
            verified_msas = _run_online_boltz_with_retry(
                online_cmd=online_cmd,
                folded_dir=folded_dir,
                deployment=deployment,
                expected_candidates=audit["online_candidates"],
                diffusion_samples=diffusion_samples,
                require_target_msa_for=required_leads,
                runner=runner,
                audit=audit,
                max_attempts=max_online_attempts,
                retry_backoff_seconds=retry_backoff_seconds,
                cancel_event=cancel_event,
                on_retry=on_retry,
            )

            # Prepare local-reuse YAMLs for remaining candidates using verified target MSA CSVs.
            for t_seq, (msa_csv, row_count) in verified_msas.items():
                t_hash = _seq_sha256(t_seq)
                audit["cached_target_msa_files"][t_hash] = {
                    "path": str(msa_csv),
                    "row_count": row_count,
                }
            msa_path_by_seq = {t_seq: str(msa_csv) for t_seq, (msa_csv, _rc) in verified_msas.items()}
            for target_chains, group in by_target.items():
                for rest in group[1:]:
                    reuse_yaml = reuse_in_dir / f"{rest.prediction_name}.yaml"
                    write_boltz_complex_yaml(
                        reuse_yaml,
                        binder_seq=rest.binder_seq,
                        target_seq=rest.target_seq,
                        target_chains=target_chains,
                        binder_msa="empty",
                        target_msas=msa_path_by_seq,
                    )
                    audit["reuse_candidates"].append(rest.prediction_name)

            if audit["reuse_candidates"]:
                if on_stage:
                    on_stage("boltz_local_msa_reuse")
                reuse_cmd = [
                    str(deployment.tools.boltz_path),
                    "predict",
                    str(reuse_in_dir),
                    "--out_dir",
                    str(folded_dir),
                    "--cache",
                    str(deployment.tools.boltz_cache),
                    "--recycling_steps",
                    str(recycling_steps),
                    "--diffusion_samples",
                    str(diffusion_samples),
                    "--output_format",
                    "pdb",
                    "--write_full_pae",
                ]
                try:
                    res_reuse = runner(reuse_cmd, None, _build_boltz_env(deployment, include_msa_creds=False))
                except subprocess.CalledProcessError as exc:
                    raise ExternalMSAError(
                        f"Boltz reuse batch failed (exit code {exc.returncode})",
                        provider_url=deployment.msa_server_url,
                        stage="reuse_prediction",
                        returncode=exc.returncode,
                        stderr_tail=_tail_text(exc.stderr or exc.output),
                    ) from exc
                if res_reuse.returncode != 0:
                    raise ExternalMSAError(
                        f"Boltz reuse batch returned non-zero exit code {res_reuse.returncode}",
                        provider_url=deployment.msa_server_url,
                        stage="reuse_prediction",
                        returncode=res_reuse.returncode,
                        stderr_tail=_tail_text(res_reuse.stderr or res_reuse.stdout),
                    )
                missing_reuse = _verify_candidate_outputs(folded_dir, audit["reuse_candidates"], diffusion_samples)
                if missing_reuse:
                    raise ExternalMSAError(
                        "Boltz reuse batch missed expected outputs: " + "; ".join(missing_reuse[:5]),
                        provider_url=deployment.msa_server_url,
                        stage="reuse_verification",
                        returncode=0,
                    )
        else:
            # Explicit both_chains mode: all candidates sent to external MSA API.
            for cand in candidates:
                audit["external_sequences_sent"].append(
                    {
                        "chain_role": "binder_and_target",
                        "candidate_used_for_query": cand.prediction_name,
                        "binder_length": len(cand.binder_seq),
                        "target_length": len(cand.target_seq),
                        "binder_sha256": _seq_sha256(cand.binder_seq),
                        "target_sha256": _seq_sha256(cand.target_seq),
                    }
                )
                write_boltz_complex_yaml(
                    online_in_dir / f"{cand.prediction_name}.yaml",
                    binder_seq=cand.binder_seq,
                    target_seq=cand.target_seq,
                    target_chains=cand.resolved_target_chains(),
                    binder_msa=None,
                    target_msa=None,
                )
                audit["online_candidates"].append(cand.prediction_name)
            if on_stage:
                on_stage("boltz_external_msa_fetch")
            online_cmd = [
                str(deployment.tools.boltz_path),
                "predict",
                str(online_in_dir),
                "--out_dir",
                str(folded_dir),
                "--cache",
                str(deployment.tools.boltz_cache),
                "--recycling_steps",
                str(recycling_steps),
                "--diffusion_samples",
                str(diffusion_samples),
                "--output_format",
                "pdb",
                "--use_msa_server",
                "--msa_server_url",
                deployment.msa_server_url,
                "--write_full_pae",
            ]
            _run_online_boltz_with_retry(
                online_cmd=online_cmd,
                folded_dir=folded_dir,
                deployment=deployment,
                expected_candidates=audit["online_candidates"],
                diffusion_samples=diffusion_samples,
                require_target_msa_for=(),
                runner=runner,
                audit=audit,
                max_attempts=max_online_attempts,
                retry_backoff_seconds=retry_backoff_seconds,
                cancel_event=cancel_event,
                on_retry=on_retry,
            )

        audit["status"] = "succeeded"
        return {
            "folded_dir": folded_dir,
            "audit_path": audit_path,
            "audit": audit,
        }
    except Exception as exc:
        audit["status"] = "failed"
        audit["error"] = str(exc)
        raise
    finally:
        audit_path.write_text(
            json.dumps(sanitize_for_archive(audit), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
