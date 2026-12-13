"""Strict batch delivery packaging and completeness verification (Reqs #10, #13, Section 4)."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import shutil
from typing import Any, Mapping, Sequence

import pandas as pd

from .config import sanitize_for_archive, sha256_file


DELIVERY_COMPLETED_WITH_HITS = "completed_with_hits"
DELIVERY_COMPLETED_ZERO_HITS = "completed_zero_hits"
DELIVERY_INCOMPLETE = "incomplete_delivery"
DELIVERY_INTERRUPTED = "interrupted"

REQUIRED_MANDATORY_STAGES = (
    "interface_analysis",
    "mpnn_redesign",
    "sequence_screening",
    "boltz_complex_prediction",
    "complex_scoring",
    "monomer_prediction",
    "rmsd_analysis",
    "metrics_and_filtering",
)


def _json_safe(val: Any) -> Any:
    if val is None or isinstance(val, (bool, int, str)):
        return val
    if isinstance(val, float):
        return None if (math.isnan(val) or math.isinf(val)) else val
    if isinstance(val, Path):
        return str(val)
    if isinstance(val, Mapping):
        return {str(k): _json_safe(v) for k, v in val.items()}
    if isinstance(val, (list, tuple)):
        return [_json_safe(v) for v in val]
    try:
        # Handle numpy scalar types cleanly
        if hasattr(val, "item"):
            return _json_safe(val.item())
    except Exception:
        pass
    return str(val)


def _df_to_records_json_safe(df: pd.DataFrame) -> list[dict[str, Any]]:
    records = []
    for _, row in df.iterrows():
        rec = {}
        for col in df.columns:
            rec[str(col)] = _json_safe(row[col])
        records.append(rec)
    return records


def _copy_verified_structure(src_path: str | Path | None, dest_path: Path) -> tuple[dict[str, Any] | None, str | None]:
    if not src_path:
        return None, "path is empty"
    src = Path(src_path)
    if not src.is_file():
        return None, f"file does not exist: {src}"
    size = src.stat().st_size
    if size <= 0:
        return None, f"file is empty (0 bytes): {src}"
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dest_path)
    return (
        {
            "filename": dest_path.name,
            "relative_path": dest_path.parent.name + "/" + dest_path.name,
            "source_path": str(src),
            "size_bytes": size,
            "sha256": sha256_file(dest_path),
        },
        None,
    )


def build_batch_delivery(
    *,
    job_id: str,
    job_dir: Path | str,
    all_candidates_df: pd.DataFrame,
    selected_df: pd.DataFrame,
    completed_stages: Sequence[str],
    effective_config: Mapping[str, Any],
    msa_audit: Mapping[str, Any] | None = None,
    monomer_evidence: Mapping[str, Any] | None = None,
    sequence_summary: Mapping[str, Any] | None = None,
    extra_missing_items: Sequence[str] = (),
) -> dict[str, Any]:
    """Assemble and strictly verify a complete batch delivery package (Section 4).

    Guarantees:
    - Retains ALL predicted metrics (both filtering and non-filtering) in TSV and JSON.
    - Copies verified monomer PDB and complex PDB for every selected candidate.
    - Explicitly distinguishes `completed_with_hits`, `completed_zero_hits`, and
      `incomplete_delivery`. Missing mandatory analysis, missing required metrics,
      or missing structure attachments ALWAYS produce `incomplete_delivery`.
    """
    root = Path(job_dir)
    delivery_dir = root / "delivery"
    complex_dir = delivery_dir / "complex_structures"
    monomer_dir = delivery_dir / "monomer_structures"
    delivery_dir.mkdir(parents=True, exist_ok=True)
    complex_dir.mkdir(parents=True, exist_ok=True)
    monomer_dir.mkdir(parents=True, exist_ok=True)

    missing_items: list[str] = list(extra_missing_items)
    completed_set = set(completed_stages)
    for req_stage in REQUIRED_MANDATORY_STAGES:
        if req_stage not in completed_set:
            missing_items.append(f"missing_mandatory_stage:{req_stage}")

    if monomer_evidence is None or not monomer_evidence.get("completed"):
        missing_items.append("missing_mandatory_analysis:monomer_prediction_evidence")
    elif monomer_evidence.get("candidates_covered", 0) < len(all_candidates_df):
        missing_items.append(
            f"incomplete_monomer_coverage:{monomer_evidence.get('candidates_covered', 0)}/{len(all_candidates_df)}"
        )

    if all_candidates_df.empty:
        missing_items.append("empty_candidates_table:no_evaluated_candidates")
    else:
        for _, row in all_candidates_df.iterrows():
            pred = str(row.get("prediction_name", "unknown"))
            row_missing = row.get("missing_required_conditions")
            if isinstance(row_missing, (list, tuple)) and len(row_missing) > 0:
                missing_items.append(
                    f"missing_required_metrics:{pred}:{','.join(str(x) for x in row_missing)}"
                )
            elif row.get("missing_required_count", 0):
                missing_items.append(f"missing_required_metrics:{pred}")

    # Always write full metrics tables (even if incomplete, clearly flagged inside report JSON)
    all_tsv = delivery_dir / "all_candidates_metrics.tsv"
    sel_tsv = delivery_dir / "selected_candidates.tsv"
    sel_fasta = delivery_dir / "selected_candidates.fasta"
    all_candidates_df.to_csv(all_tsv, sep="\t", index=False)
    selected_df.to_csv(sel_tsv, sep="\t", index=False)

    fasta_lines: list[str] = []
    selected_entries: list[dict[str, Any]] = []
    for _, row in selected_df.iterrows():
        pred_name = str(row.get("prediction_name", ""))
        binder_name = str(row.get("binder_name") or pred_name.split("__")[0])
        binder_seq = str(row.get("binder_sequence") or row.get("chain_a_seq") or "")
        if binder_seq:
            fasta_lines.append(f">{binder_name}\n{binder_seq}")
        else:
            missing_items.append(f"missing_binder_sequence:{binder_name}")

        complex_src = row.get("representative_complex_pdb") or row.get("pdb_path")
        monomer_src = row.get("monomer_pdb")

        complex_info, complex_err = _copy_verified_structure(
            complex_src, complex_dir / f"{binder_name}_complex.pdb"
        )
        if complex_err:
            missing_items.append(f"missing_complex_structure:{binder_name}:{complex_err}")

        monomer_info, monomer_err = _copy_verified_structure(
            monomer_src, monomer_dir / f"{binder_name}_monomer.pdb"
        )
        if monomer_err:
            missing_items.append(f"missing_monomer_structure:{binder_name}:{monomer_err}")

        metrics_dict = {str(col): _json_safe(row[col]) for col in selected_df.columns}
        selected_entries.append(
            {
                "prediction_name": pred_name,
                "binder_name": binder_name,
                "binder_sequence": binder_seq,
                "metrics": metrics_dict,
                "complex_structure": complex_info,
                "monomer_structure": monomer_info,
                "attachments_complete": (complex_info is not None and monomer_info is not None),
            }
        )

    sel_fasta.write_text(("\n".join(fasta_lines) + "\n") if fasta_lines else "", encoding="utf-8")

    # Determine strict Section 4 delivery status
    selected_count = len(selected_entries)
    if missing_items:
        delivery_status = DELIVERY_INCOMPLETE
        delivery_complete = False
    elif selected_count > 0:
        delivery_status = DELIVERY_COMPLETED_WITH_HITS
        delivery_complete = True
    else:
        delivery_status = DELIVERY_COMPLETED_ZERO_HITS
        delivery_complete = True

    report = sanitize_for_archive(
        {
            "job_id": job_id,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "delivery_status": delivery_status,
            "delivery_complete": delivery_complete,
            "final_report": delivery_complete,
            "missing_items": missing_items,
            "version": effective_config.get("version"),
            "official_filter_source": effective_config.get("official_filter_source"),
            "filter_override_audit": effective_config.get("filter_override_audit"),
            "job_parameters": effective_config.get("job_parameters"),
            "sequence_summary": sequence_summary or {},
            "msa_egress_summary": msa_audit or {},
            "mandatory_analysis_evidence": {
                "required_stages": list(REQUIRED_MANDATORY_STAGES),
                "completed_stages": list(completed_stages),
                "all_mandatory_stages_completed": all(s in completed_set for s in REQUIRED_MANDATORY_STAGES),
                "monomer_analysis": monomer_evidence or {"completed": False},
                "evaluated_candidate_count": int(len(all_candidates_df)),
                "zero_missing_required_metrics": not any(
                    item.startswith("missing_required_metrics:") for item in missing_items
                ),
            },
            "summary": {
                "evaluated_candidates": int(len(all_candidates_df)),
                "selected_count": selected_count,
                "passed_default_or_override_filters_count": int(
                    all_candidates_df["passed_filters"].sum()
                )
                if ("passed_filters" in all_candidates_df.columns and not all_candidates_df.empty)
                else 0,
            },
            "artifacts": {
                "all_candidates_metrics_tsv": "delivery/all_candidates_metrics.tsv",
                "selected_candidates_tsv": "delivery/selected_candidates.tsv",
                "selected_candidates_fasta": "delivery/selected_candidates.fasta",
                "batch_report_json": "delivery/batch_report.json",
                "effective_config_json": "effective_config.json",
            },
            "selected_candidates": selected_entries,
            "all_candidates": _df_to_records_json_safe(all_candidates_df),
        }
    )

    report_path = delivery_dir / "batch_report.json"
    tmp_path = delivery_dir / ".batch_report.json.tmp"
    tmp_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp_path, report_path)
    return report


def build_interrupted_report(
    *,
    job_id: str,
    job_dir: Path | str,
    failed_stage: str,
    reason: str,
    completed_stages: Sequence[str],
    effective_config: Mapping[str, Any] | None = None,
    log_path: str | None = None,
) -> dict[str, Any]:
    """Record an interrupted/failed run without promoting partial outputs as a final delivery."""
    root = Path(job_dir)
    root.mkdir(parents=True, exist_ok=True)
    report = sanitize_for_archive(
        {
            "job_id": job_id,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "delivery_status": DELIVERY_INTERRUPTED,
            "delivery_complete": False,
            "final_report": False,
            "partial_artifacts_status": "partial_non_final",
            "failed_stage": failed_stage,
            "reason": reason,
            "completed_stages": list(completed_stages),
            "missing_stages": [s for s in REQUIRED_MANDATORY_STAGES if s not in set(completed_stages)],
            "log_path": log_path,
            "version": (effective_config or {}).get("version"),
        }
    )
    out_path = root / "interrupted_report.json"
    tmp_path = root / ".interrupted_report.json.tmp"
    tmp_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp_path, out_path)
    return report
