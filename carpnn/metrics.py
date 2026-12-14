"""Phase 2 corrected metrics transformation and strict BindCraft-style filtering.

Fixes upstream defects:
- BUG-01: Supports both uppercase (pae_chain_A/B) and legacy lowercase (pae_chain_a/b).
- BUG-02: Groups wide-table features by exact measurement name so `dG` and `dG/dSASA`
  never merge into a distorted `Average_dG`.
- BUG-03: Imports `ast` so `Average_InterfaceAAs` is computed accurately and
  `InterfaceAAs` thresholds (e.g., K <= 3, M <= 3) are actually enforced.
- BUG-04: Normalizes `binder_complex_monomer_rmsd` / `binder_monomer_RMSD` to
  canonical `monomer_RMSD` matching `Boltz1_default_filters.json`.
- BUG-05: Carries `Binder_pLDDT`, `binder_complex_backbone_target_aligned_rmsd`,
  `target_complex_backbone_rmsd`, `monomer_RMSD`, `monomer_lDDT`, `Binder_pTM`,
  `Binder_pAE`, and `parental_binder_backbone_rmsd` into the wide table.
- BUG-06: Flags missing or NaN/non-finite required metrics explicitly instead of
  silently treating them as passed.
- BUG-10: Identifies parental rows by exact `prediction_name` rather than mismatched `binder_name`.
"""

from __future__ import annotations

import ast
from collections import Counter, defaultdict
import math
import re
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd


BOLTZ_METRIC_COLUMNS = [
    "confidence_score", "ptm", "iptm", "ligand_iptm", "protein_iptm",
    "complex_plddt", "complex_iplddt", "complex_pde", "complex_ipde",
    "chains_ptm_0", "chains_ptm_1",
    "pair_chains_iptm_0_0", "pair_chains_iptm_0_1", "pair_chains_iptm_1_0", "pair_chains_iptm_1_1",
    "Binder_pLDDT",
]

IPSAE_METRIC_COLUMNS = [
    "ipSAE", "ipSAE_d0chn", "ipSAE_d0dom", "ipTM_af", "ipTM_d0chn", "pDockQ", "pDockQ2", "LIS",
]

PAE_METRIC_COLUMNS = [
    "pae_all", "pae_chain_A", "pae_chain_B", "pae_interaction",
]

BINDCRAFT_METRIC_COLUMNS = [
    "i_pLDDT", "ss_pLDDT", "Unrelaxed_Clashes", "Relaxed_Clashes", "Binder_Energy_Score",
    "Surface_Hydrophobicity", "ShapeComplementarity", "PackStat", "dG", "dSASA", "dG/dSASA",
    "Interface_SASA_%", "Interface_Hydrophobicity", "n_InterfaceResidues", "n_InterfaceHbonds",
    "InterfaceHbondsPercentage", "n_InterfaceUnsatHbonds", "InterfaceUnsatHbondsPercentage",
    "InterfaceAAs", "Interface_Helix%", "Interface_BetaSheet%", "Interface_Loop%",
    "Binder_Helix%", "Binder_BetaSheet%", "Binder_Loop%",
]

RMSD_AND_MONOMER_METRIC_COLUMNS = [
    "binder_complex_backbone_target_aligned_rmsd",
    "target_complex_backbone_rmsd",
    "parental_binder_backbone_rmsd",
    "monomer_RMSD",
    "monomer_lDDT",
    "Binder_pTM",
    "Binder_pAE",
]

ALL_METRIC_COLUMNS = (
    BOLTZ_METRIC_COLUMNS
    + IPSAE_METRIC_COLUMNS
    + PAE_METRIC_COLUMNS
    + RMSD_AND_MONOMER_METRIC_COLUMNS
    + BINDCRAFT_METRIC_COLUMNS
)


def net_charge(seq: str, pH: float = 7.4) -> float:
    pKa = {
        "C_term": 3.1, "N_term": 8.0,
        "D": 3.9, "E": 4.1, "C": 8.3, "Y": 10.1,
        "H": 6.0, "K": 10.5, "R": 12.5,
    }
    counts = Counter(seq)
    neg = sum(counts[aa] * (1 / (1 + 10 ** (pKa[aa] - pH))) for aa in ["D", "E", "C", "Y"])
    pos = sum(counts[aa] * (1 / (1 + 10 ** (pH - pKa[aa]))) for aa in ["H", "K", "R"])
    pos += 1 / (1 + 10 ** (pH - pKa["N_term"]))
    neg += 1 / (1 + 10 ** (pKa["C_term"] - pH))
    return float(pos - neg)


def hydrophobic_residue_count(seq: str) -> int:
    hydrophobic = set("ACFILMPVWY")
    return sum(1 for aa in seq if aa in hydrophobic)


def hamming_distance(s1: str, s2: str) -> int:
    if len(s1) != len(s2):
        raise ValueError(f"Sequences must be of equal length ({len(s1)} != {len(s2)})")
    return sum(c1 != c2 for c1, c2 in zip(s1, s2))


def parse_interface_aa_dict(raw: Any) -> dict[str, float] | None:
    if raw is None:
        return None
    if isinstance(raw, float) and math.isnan(raw):
        return None
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return None
        try:
            parsed = ast.literal_eval(text)
            return parsed if isinstance(parsed, dict) else None
        except (SyntaxError, ValueError):
            return None
    return None


def sort_columns_by_feature_group_exact(col_list: Sequence[str]) -> dict[str, list[str]]:
    """Group `<model_idx>_<measurement>` columns by exact measurement name (fixes BUG-02)."""
    grouped: dict[str, list[str]] = defaultdict(list)
    for col in col_list:
        parts = col.split("_", 1)
        base = parts[1] if len(parts) > 1 else parts[0]
        grouped[base].append(col)

    def prefix_sort_key(name: str):
        prefix = name.split("_", 1)[0]
        if prefix.isdigit():
            return (0, int(prefix), name)
        nums = re.findall(r"\d+", name)
        return (1, int(nums[0]) if nums else 999999, name)

    return {base: sorted(grouped[base], key=prefix_sort_key) for base in sorted(grouped.keys())}


def average_dicts_across_columns_exact(df: pd.DataFrame, cols: Sequence[str]) -> pd.Series:
    """Average only keys with a finite value in every contributing model of this row."""
    def average_row(row: pd.Series) -> dict[str, float] | None:
        values: dict[str, list[float]] = defaultdict(list)
        for raw in row:
            parsed = parse_interface_aa_dict(raw)
            if not parsed:
                return None
            for key, value in parsed.items():
                if isinstance(key, str) and _is_finite_number(value):
                    values[key].append(float(value))
        # Omitted keys reach the strict missing-data check. An explicit zero is valid.
        return {
            key: float(np.mean(samples))
            for key, samples in sorted(values.items())
            if len(samples) == len(cols)
        }

    return df[list(cols)].apply(average_row, axis=1)


def normalize_long_metrics_df(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize upstream column aliases before wide pivoting (fixes BUG-01, BUG-04)."""
    work = df.copy()
    if "pae_chain_A" not in work.columns and "pae_chain_a" in work.columns:
        work["pae_chain_A"] = work["pae_chain_a"]
    if "pae_chain_B" not in work.columns and "pae_chain_b" in work.columns:
        work["pae_chain_B"] = work["pae_chain_b"]

    if "monomer_RMSD" not in work.columns:
        if "binder_complex_monomer_rmsd" in work.columns:
            work["monomer_RMSD"] = work["binder_complex_monomer_rmsd"]
        elif "binder_monomer_RMSD" in work.columns:
            work["monomer_RMSD"] = work["binder_monomer_RMSD"]

    return work


def boltz_to_wide_metrics_df(
    df: pd.DataFrame,
    *,
    extra_metric_columns: Sequence[str] = (),
) -> pd.DataFrame:
    """Convert long per-model Boltz table into wide per-candidate BindCraft-style table."""
    work = normalize_long_metrics_df(df)
    if work.empty:
        return pd.DataFrame(columns=["prediction_name"])

    if "pdb_model_name" not in work.columns:
        raise ValueError("Input dataframe must contain 'pdb_model_name'.")

    work["Model"] = work["pdb_model_name"].apply(lambda x: int(str(x).split("_model_")[1].split("_")[0]))
    work["Model_str"] = work["Model"].apply(lambda x: str(x + 1))

    candidate_cols = list(dict.fromkeys(list(ALL_METRIC_COLUMNS) + list(extra_metric_columns)))
    present_cols = [c for c in candidate_cols if c in work.columns]

    df_long = work.melt(
        id_vars=["prediction_name", "Model_str"],
        value_vars=present_cols,
        var_name="measurement",
        value_name="value",
    )
    df_wide = df_long.pivot(index="prediction_name", columns=["Model_str", "measurement"], values="value")
    df_wide.columns = [f"{model_str}_{meas}" for model_str, meas in df_wide.columns]

    sorted_groups = sort_columns_by_feature_group_exact(list(df_wide.columns))
    blocks = []
    for base, cols in sorted_groups.items():
        block = df_wide[cols].copy()
        if base == "InterfaceAAs":
            avg_series = average_dicts_across_columns_exact(block, cols)
            for c in cols:
                block[c] = block[c].apply(lambda v: parse_interface_aa_dict(v) if parse_interface_aa_dict(v) is not None else v)
        else:
            numeric_block = block.apply(pd.to_numeric, errors="coerce")
            avg_series = numeric_block.mean(axis=1)
            block = numeric_block
        block.insert(0, f"Average_{base}", avg_series)
        blocks.append(block)

    result = pd.concat(blocks, axis=1).copy().reset_index()
    return result


def inspect_filter_schema(filter_json: Mapping[str, Any]) -> dict[str, Any]:
    """Dynamically inspect all categories and enabled keys in a filter JSON."""
    all_categories: list[str] = []
    enabled_categories: list[str] = []
    enabled_keys: list[str] = []
    enabled_by_category: dict[str, list[str]] = defaultdict(list)

    for key, spec in filter_json.items():
        _, category = key.split("_", 1)
        if category not in all_categories:
            all_categories.append(category)
        if isinstance(spec, Mapping) and "threshold" in spec:
            if spec["threshold"] is not None:
                enabled_keys.append(key)
                enabled_by_category[category].append(key)
                if category not in enabled_categories:
                    enabled_categories.append(category)
        elif isinstance(spec, Mapping):
            sub_enabled = [aa for aa, aa_spec in spec.items() if isinstance(aa_spec, Mapping) and aa_spec.get("threshold") is not None]
            if sub_enabled:
                enabled_keys.append(key)
                enabled_by_category[category].append(key)
                if category not in enabled_categories:
                    enabled_categories.append(category)

    return {
        "total_top_level_keys": len(filter_json),
        "all_categories": all_categories,
        "enabled_categories": enabled_categories,
        "enabled_top_level_keys": enabled_keys,
        "enabled_by_category": dict(enabled_by_category),
    }


def _is_finite_number(val: Any) -> bool:
    if val is None or isinstance(val, bool):
        return False
    try:
        return math.isfinite(float(val))
    except (TypeError, ValueError, OverflowError):
        return False


def validate_post_filter_thresholds(*, min_ipsae: float | None, max_net_charge: float | None) -> None:
    """Reject invalid bounds before comparisons can silently accept NaN."""
    for name, value in (("min_ipsae", min_ipsae), ("max_net_charge", max_net_charge)):
        if value is not None and (not isinstance(value, (int, float)) or not _is_finite_number(value)):
            raise ValueError(f"{name} must be a finite number or null")


def evaluate_row_filters_strict(
    row: Mapping[str, Any],
    filter_json: Mapping[str, Any],
) -> tuple[list[str], list[str]]:
    """Evaluate all enabled filters strictly; missing/NaN values are flagged, never passed (fixes BUG-06)."""
    unmet: list[str] = []
    missing: list[str] = []

    for label, conditions in filter_json.items():
        if label.startswith("Average_InterfaceAAs") or any(label.startswith(f"{i}_InterfaceAAs") for i in range(1, 6)):
            active_aas = [
                (aa, aa_cond)
                for aa, aa_cond in conditions.items()
                if isinstance(aa_cond, Mapping) and aa_cond.get("threshold") is not None
            ]
            if not active_aas:
                continue
            parsed = parse_interface_aa_dict(row.get(label))
            for aa, aa_cond in active_aas:
                if parsed is None or aa not in parsed or not _is_finite_number(parsed.get(aa)):
                    missing.append(f"{label}_{aa}")
                    continue
                val = float(parsed[aa])
                thresh = float(aa_cond["threshold"])
                if aa_cond["higher"]:
                    if val < thresh:
                        unmet.append(f"{label}_{aa}")
                else:
                    if val > thresh:
                        unmet.append(f"{label}_{aa}")
        else:
            if not isinstance(conditions, Mapping) or conditions.get("threshold") is None:
                continue
            raw_val = row.get(label)
            if not _is_finite_number(raw_val):
                missing.append(label)
                continue
            val = float(raw_val)
            thresh = float(conditions["threshold"])
            if conditions["higher"]:
                if val < thresh:
                    unmet.append(label)
            else:
                if val > thresh:
                    unmet.append(label)

    return unmet, missing


def apply_filters_strict(
    df: pd.DataFrame,
    filter_json: Mapping[str, Any],
    *,
    min_ipsae: float | None = None,
    max_net_charge: float | None = None,
) -> pd.DataFrame:
    """Check required data and distinguish base filters from final selection."""
    validate_post_filter_thresholds(min_ipsae=min_ipsae, max_net_charge=max_net_charge)
    post_filters = {}
    if min_ipsae is not None:
        post_filters["Average_ipSAE"] = {"threshold": min_ipsae, "higher": True}
    if max_net_charge is not None:
        post_filters["binder_seq_net_charge"] = {"threshold": max_net_charge, "higher": False}

    out = df.copy()
    unmet_col: list[list[str]] = []
    missing_col: list[list[str]] = []
    passed_col: list[bool] = []
    selected_col: list[bool] = []
    for _, row in out.iterrows():
        unmet, missing = evaluate_row_filters_strict(row, filter_json)
        post_unmet, post_missing = evaluate_row_filters_strict(row, post_filters)
        missing.extend(label for label in post_missing if label not in missing)
        passed = not unmet and not missing
        unmet_col.append(unmet)
        missing_col.append(missing)
        passed_col.append(passed)
        selected_col.append(passed and not post_unmet)
    out["unmet_conditions"] = unmet_col
    out["missing_required_conditions"] = missing_col
    out["unmet_conditions_length"] = [len(x) for x in unmet_col]
    out["missing_required_count"] = [len(x) for x in missing_col]
    out["passed_filters"] = passed_col
    out["selected_for_delivery"] = pd.Series(selected_col, index=out.index, dtype=bool)
    return out
