"""External MSA API integration with data-egress governance and silent-failure detection (Req #6)."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import subprocess
from typing import Any, Callable, Mapping, Sequence

import yaml

from .config import DeploymentConfig, sanitize_for_archive
from .legacy.runtime import CommandResult, CommandRunner, default_command_runner


VALID_EGRESS_POLICIES = ("target_only", "both_chains")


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


def _seq_sha256(seq: str) -> str:
    return hashlib.sha256(seq.encode("utf-8")).hexdigest()


def write_boltz_complex_yaml(
    yaml_path: Path,
    *,
    binder_seq: str,
    target_seq: str,
    binder_msa: str | None = "empty",
    target_msa: str | None = None,
) -> Path:
    """Write a Boltz v1 YAML for a binder (chain A) + target (chain B) complex.

    Note: Boltz 2.2.1 forbids mixing an explicit MSA file path with an omitted
    `msa` field in the same YAML, whereas `msa: empty` paired with an omitted
    `msa` field succeeds and queries the external MSA server only for chain B.
    """
    if binder_msa not in (None, "empty") and target_msa is None:
        raise ValueError("Cannot mix custom file MSA on binder with auto-generated MSA on target in Boltz 2.2.1")
    if target_msa not in (None, "empty") and binder_msa is None:
        raise ValueError("Cannot mix auto-generated MSA on binder with custom file MSA on target in Boltz 2.2.1")

    protein_a: dict[str, Any] = {"id": "A", "sequence": binder_seq}
    if binder_msa is not None:
        protein_a["msa"] = binder_msa

    protein_b: dict[str, Any] = {"id": "B", "sequence": target_seq}
    if target_msa is not None:
        protein_b["msa"] = target_msa

    payload = {
        "version": 1,
        "sequences": [
            {"protein": protein_a},
            {"protein": protein_b},
        ],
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


def _find_generated_target_msa(online_out_dir: Path, prediction_name: str) -> Path | None:
    candidates = sorted(online_out_dir.rglob(f"msa/{prediction_name}_1.csv"))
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


def run_boltz_batch_with_external_msa(
    candidates: Sequence[BoltzCandidate],
    work_dir: Path | str,
    deployment: DeploymentConfig,
    *,
    diffusion_samples: int = 5,
    recycling_steps: int = 10,
    runner: CommandRunner = default_command_runner,
    on_stage: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Run Boltz-2 predictions using external MSA API with target-only egress & MSA reuse."""
    if not candidates:
        raise ValueError("Candidate list cannot be empty.")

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
        # Group by target sequence so we query the external MSA API at most once per unique target.
        by_target: dict[str, list[BoltzCandidate]] = {}
        for cand in candidates:
            by_target.setdefault(cand.target_seq, []).append(cand)

        if policy == "target_only":
            audit["local_only_sequences_count"] = len(candidates)
            for target_seq, group in by_target.items():
                lead = group[0]
                t_hash = _seq_sha256(target_seq)
                audit["external_sequences_sent"].append(
                    {
                        "chain_role": "target",
                        "candidate_used_for_query": lead.prediction_name,
                        "length": len(target_seq),
                        "sha256": t_hash,
                    }
                )
                lead_yaml = online_in_dir / f"{lead.prediction_name}.yaml"
                write_boltz_complex_yaml(
                    lead_yaml,
                    binder_seq=lead.binder_seq,
                    target_seq=lead.target_seq,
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
            try:
                res = runner(online_cmd, None, _build_boltz_env(deployment, include_msa_creds=True))
            except subprocess.CalledProcessError as exc:
                raise ExternalMSAError(
                    f"External MSA Boltz run failed (exit code {exc.returncode})",
                    provider_url=deployment.msa_server_url,
                    stage="online_msa_fetch",
                    returncode=exc.returncode,
                    stderr_tail=(exc.stderr or exc.stdout or "")[-800:],
                ) from exc
            if res.returncode != 0:
                raise ExternalMSAError(
                    f"External MSA Boltz run returned non-zero exit code {res.returncode}",
                    provider_url=deployment.msa_server_url,
                    stage="online_msa_fetch",
                    returncode=res.returncode,
                    stderr_tail=(res.stderr or res.stdout or "")[-800:],
                )

            missing_online = _verify_candidate_outputs(folded_dir, audit["online_candidates"], diffusion_samples)
            if missing_online:
                raise ExternalMSAError(
                    "External MSA Boltz run exited 0 but failed to produce expected outputs: "
                    + "; ".join(missing_online[:5]),
                    provider_url=deployment.msa_server_url,
                    stage="online_msa_verification",
                    returncode=0,
                    stderr_tail=(res.stderr or res.stdout or "")[-800:],
                )

            # Locate cached target MSA CSVs and prepare reuse YAMLs for remaining candidates.
            target_msa_map: dict[str, Path] = {}
            for target_seq, group in by_target.items():
                lead = group[0]
                t_hash = _seq_sha256(target_seq)
                msa_csv = _find_generated_target_msa(folded_dir, lead.prediction_name)
                if msa_csv is None:
                    raise ExternalMSAError(
                        f"External MSA server did not produce target MSA CSV for {lead.prediction_name}",
                        provider_url=deployment.msa_server_url,
                        stage="online_msa_verification",
                        returncode=0,
                    )
                row_count = _count_msa_rows(msa_csv)
                if row_count <= 0:
                    raise ExternalMSAError(
                        f"Generated target MSA CSV for {lead.prediction_name} is empty",
                        provider_url=deployment.msa_server_url,
                        stage="online_msa_verification",
                        returncode=0,
                    )
                target_msa_map[target_seq] = msa_csv
                audit["cached_target_msa_files"][t_hash] = {
                    "path": str(msa_csv),
                    "row_count": row_count,
                }

                for rest in group[1:]:
                    reuse_yaml = reuse_in_dir / f"{rest.prediction_name}.yaml"
                    write_boltz_complex_yaml(
                        reuse_yaml,
                        binder_seq=rest.binder_seq,
                        target_seq=rest.target_seq,
                        binder_msa="empty",
                        target_msa=str(msa_csv),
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
                        stderr_tail=(exc.stderr or exc.stdout or "")[-800:],
                    ) from exc
                if res_reuse.returncode != 0:
                    raise ExternalMSAError(
                        f"Boltz reuse batch returned non-zero exit code {res_reuse.returncode}",
                        provider_url=deployment.msa_server_url,
                        stage="reuse_prediction",
                        returncode=res_reuse.returncode,
                        stderr_tail=(res_reuse.stderr or res_reuse.stdout or "")[-800:],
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
                    binder_msa=None,
                    target_msa=None,
                )
                audit["online_candidates"].append(cand.prediction_name)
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
            res = runner(online_cmd, None, _build_boltz_env(deployment, include_msa_creds=True))
            if res.returncode != 0:
                raise ExternalMSAError(
                    f"External MSA Boltz run failed (exit code {res.returncode})",
                    provider_url=deployment.msa_server_url,
                    stage="online_msa_fetch",
                    returncode=res.returncode,
                    stderr_tail=(res.stderr or res.stdout or "")[-800:],
                )
            missing_all = _verify_candidate_outputs(folded_dir, audit["online_candidates"], diffusion_samples)
            if missing_all:
                raise ExternalMSAError(
                    "External MSA Boltz run missed expected outputs: " + "; ".join(missing_all[:5]),
                    provider_url=deployment.msa_server_url,
                    stage="online_msa_verification",
                    returncode=0,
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
