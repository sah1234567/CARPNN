"""Mandatory Phase 2 AF2 monomer folding orchestration and completeness verification (Reqs #10, #13)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import pandas as pd

from .config import DeploymentConfig
from .legacy.runtime import CommandRunner, default_command_runner


class MonomerAnalysisError(RuntimeError):
    """Raised when mandatory monomer folding fails or returns incomplete outputs."""


def run_mandatory_monomer_analysis(
    sequences: Sequence[tuple[str, str]],
    output_dir: Path | str,
    deployment: DeploymentConfig,
    *,
    model_num: int = 3,
    num_recycles: int = 10,
    runner: CommandRunner = default_command_runner,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run mandatory AF2 single-sequence monomer folding for every candidate binder.

    Args:
        sequences: list of (binder_name, binder_seq) tuples.
    Returns:
        (monomer_df, evidence_dict)
    """
    if not sequences:
        raise MonomerAnalysisError("Cannot run mandatory monomer analysis on an empty sequence list.")

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    fasta_path = out_path / "binder_monomers.fasta"
    # Deduplicate by binder_name while preserving order
    unique_items: list[tuple[str, str]] = []
    seen: set[str] = set()
    for name, seq in sequences:
        if name not in seen:
            seen.add(name)
            unique_items.append((name, seq))

    fasta_path.write_text(
        "\n".join(f">{name}\n{seq}" for name, seq in unique_items) + "\n",
        encoding="utf-8",
    )

    worker_script = deployment.repo_root / "carpnn" / "monomer_af2_worker.py"
    env: dict[str, str] = {
        "XLA_PYTHON_CLIENT_PREALLOCATE": "false",
    }
    if deployment.gpu_id is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(deployment.gpu_id)

    cmd = [
        str(deployment.tools.bindcraft_python),
        str(worker_script),
        "--fasta",
        str(fasta_path),
        "--out_dir",
        str(out_path),
        "--af_params_dir",
        str(deployment.tools.af2_params_dir),
        "--model_num",
        str(model_num),
        "--num_recycles",
        str(num_recycles),
    ]
    res = runner(cmd, None, env)
    if res.returncode != 0:
        raise MonomerAnalysisError(
            f"AF2 monomer worker failed with exit code {res.returncode}: {(res.stderr or res.stdout)[-600:]}"
        )

    score_csv = out_path / "AF2_score.csv"
    if not score_csv.is_file():
        raise MonomerAnalysisError(f"AF2 monomer worker did not produce {score_csv}")

    df = pd.read_csv(score_csv)
    if "monomer_pdb" not in df.columns and "Output_PDB" in df.columns:
        df["monomer_pdb"] = df["Output_PDB"].apply(lambda stem: str((out_path / f"{stem}.pdb").resolve()))

    # Verify 100% coverage of monomer PDBs and finite lDDT
    missing: list[str] = []
    by_name = {str(r["Name"]): r for _, r in df.iterrows()}
    for name, _ in unique_items:
        if name not in by_name:
            missing.append(f"{name}: missing from AF2_score.csv")
            continue
        row = by_name[name]
        pdb_path = Path(str(row["monomer_pdb"]))
        if not pdb_path.is_file() or pdb_path.stat().st_size == 0:
            missing.append(f"{name}: missing or empty monomer PDB {pdb_path}")
        try:
            lddt = float(row["lDDT"])
            if not math.isfinite(lddt):
                missing.append(f"{name}: non-finite monomer lDDT")
        except Exception:
            missing.append(f"{name}: invalid monomer lDDT")

    if missing:
        raise MonomerAnalysisError("Mandatory monomer outputs incomplete: " + "; ".join(missing[:5]))

    evidence = {
        "completed": True,
        "engine": "colabdesign_af2_single_sequence",
        "model": f"model_{model_num + 1}",
        "num_recycles": num_recycles,
        "fasta_path": str(fasta_path),
        "score_csv": str(score_csv),
        "candidates_requested": len(unique_items),
        "candidates_covered": len(unique_items),
    }
    return df, evidence
