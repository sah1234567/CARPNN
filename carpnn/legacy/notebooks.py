"""Phase 1 logic-equivalent Python port of bindcraft_to_boltz.ipynb and lead_optimization.ipynb.

Intentional upstream quirks (missing `ast` import, `pae_chain_a/b` casing,
`dG`/`dG/dSASA` regex grouping, `binder_monomer_RMSD` column name, and optional
monomer handling) are preserved verbatim here so Phase 1 acceptance can verify
strict 1-to-1 logic equivalence against upstream commit 82990b1.
"""

from __future__ import annotations

from collections import Counter, defaultdict
import glob
import json
import os
from pathlib import Path
import re
import shutil
from typing import Mapping, Sequence

import numpy as np
import pandas as pd


def bc_to_colab(bc_df: pd.DataFrame, name: str, seq: str) -> pd.DataFrame:
    """Exact port of bindcraft_to_boltz.ipynb Cell 6 bc_to_colab."""
    new_rows = []
    for _, row in bc_df.iterrows():
        new_rows.append(
            {
                "id": f"{row['Design']}__{name}",
                "sequence": f"{row['Sequence']}:{seq}",
            }
        )
    return pd.DataFrame(new_rows)


def load_aggregated_boltz_tables(agg_dir: Path | str, colab_input_path: Path | str) -> pd.DataFrame:
    """Exact port of bindcraft_to_boltz.ipynb Cells 12-14 & lead_optimization.ipynb Cells 18-19."""
    csv_paths = sorted(glob.glob(os.path.join(str(agg_dir), "*.csv")))
    combined_boltz_df = pd.concat([pd.read_csv(path) for path in csv_paths], ignore_index=True)
    colab_input_df = pd.read_csv(colab_input_path)
    colab_input_df["chain_a_seq"] = colab_input_df["sequence"].apply(lambda x: x.split(":")[0])
    colab_input_df["chain_b_seq"] = colab_input_df["sequence"].apply(lambda x: x.split(":")[1])
    combined_boltz_df = combined_boltz_df.merge(
        colab_input_df[["id", "chain_a_seq", "chain_b_seq"]],
        left_on="prediction_name",
        right_on="id",
        how="left",
    )
    combined_boltz_df["binder_name"] = combined_boltz_df["prediction_name"].apply(lambda x: x.split("__")[0])
    return combined_boltz_df


def dataframe_to_fasta_and_split(
    df: pd.DataFrame,
    output_dir: Path | str,
    id_col: str = "Design",
    seq_col: str = "Sequence",
    num_parts: int = 5,
) -> tuple[Path, Path]:
    """Exact port of notebook dataframe_to_fasta_and_split."""
    out_dir = Path(output_dir)
    full_fasta_path = out_dir / "binder_monomer.fasta"
    chunk_dir = out_dir / "fasta_chunked"
    chunk_dir.mkdir(parents=True, exist_ok=True)

    entries = [(f">{row[id_col]}", row[seq_col]) for _, row in df.iterrows()]
    full_fasta_path.write_text("\n".join(f"{h}\n{s}" for h, s in entries), encoding="utf-8")

    total = len(entries)
    chunk_size = (total + num_parts - 1) // num_parts
    for i in range(num_parts):
        chunk = entries[i * chunk_size : (i + 1) * chunk_size]
        (chunk_dir / f"part_{i + 1}.fasta").write_text(
            "\n".join(f"{h}\n{s}" for h, s in chunk), encoding="utf-8"
        )
    return full_fasta_path, chunk_dir


def load_af2_monomer_df(path: Path | str) -> pd.DataFrame:
    """Exact port of notebook load_af2_monomer_df."""
    af2_monomer_dir = os.path.dirname(str(path))
    af2_monomer_df = pd.read_csv(path)
    af2_monomer_df["monomer_pdb"] = af2_monomer_df["Output_PDB"].apply(
        lambda x: os.path.join(af2_monomer_dir, x) + ".pdb"
    )
    return af2_monomer_df


def load_af2_monomer_dir(af2_monomer_parental_dir: Path | str) -> pd.DataFrame:
    """Exact port of notebook AF2 monomer aggregation across *part*/AF2_score.csv."""
    all_files = sorted(glob.glob(os.path.join(str(af2_monomer_parental_dir), "*part*", "AF2_score.csv")))
    return pd.concat([load_af2_monomer_df(f) for f in all_files], ignore_index=True)


def build_rmsd_input_table(af2_monomer_df: pd.DataFrame, combined_boltz_df: pd.DataFrame) -> pd.DataFrame:
    """Exact port of notebook Step 3b.3.2 / 4b.3.2."""
    boltz_df = combined_boltz_df.copy()
    boltz_df["binder_name"] = boltz_df["prediction_name"].apply(lambda x: x.split("__")[0])
    subset = boltz_df[["binder_name", "pdb_model_name", "pdb_path"]].rename(columns={"pdb_path": "binder_path"})
    merged = af2_monomer_df.merge(subset, left_on="Name", right_on="binder_name", how="left")
    return merged[["binder_name", "pdb_model_name", "binder_path", "monomer_pdb"]]


def merge_monomer_rmsd(
    combined_boltz_df: pd.DataFrame,
    rmsd_monomer_path: Path | str,
    af2_monomer_df: pd.DataFrame,
) -> pd.DataFrame:
    """Exact port of notebook Step 3b.3.4 / 4b.3.4 (preserves upstream column names)."""
    rmsd_monomer = pd.read_csv(rmsd_monomer_path)
    rmsd_monomer = rmsd_monomer.rename(columns={"binder_complex_monomer_rmsd": "binder_monomer_RMSD"})
    rmsd_merged = rmsd_monomer.merge(af2_monomer_df, on="monomer_pdb")
    rmsd_merged_subset = rmsd_merged[["pdb_model_name", "lDDT", "binder_monomer_RMSD"]].rename(
        columns={"lDDT": "monomer_lDDT"}
    )
    return combined_boltz_df.merge(rmsd_merged_subset, on="pdb_model_name", how="left")


def sort_columns_by_feature_group(col_list: Sequence[str]) -> dict[str, list[str]]:
    """Exact port of notebook sort_columns_by_feature_group (preserves upstream regex)."""
    grouped: dict[str, list[str]] = defaultdict(list)
    for col in col_list:
        parts = col.split("_", 1)
        rest = parts[1] if len(parts) > 1 else parts[0]
        match = re.match(r"([a-zA-Z0-9_%]+)", rest)
        base = match.group(1) if match else rest
        grouped[base].append(col)

    def numeric_suffix_sort_key(name: str):
        nums = re.findall(r"\d+", name)
        return [int(n) for n in nums] if nums else [float("inf")]

    sorted_col_groups = {}
    for base in sorted(grouped.keys()):
        sorted_col_groups[base] = sorted(grouped[base], key=numeric_suffix_sort_key)
    return sorted_col_groups


def average_dicts_across_columns(df: pd.DataFrame, cols: Sequence[str]) -> pd.Series:
    """Exact port of notebook average_dicts_across_columns.

    Preserves upstream behavior where `ast` was not imported in either notebook,
    causing string dicts to fall through the bare `except:` and evaluate to `{}`.
    """
    all_keys: set[str] = set()

    def safe_dict(d):
        if isinstance(d, dict):
            return d
        try:
            # Upstream notebooks omitted `import ast`; keep exact NameError fallback in Phase 1.
            return ast.literal_eval(d)  # type: ignore[name-defined]  # noqa: F821
        except Exception:
            return {}

    for col in cols:
        for val in df[col].dropna():
            all_keys.update(safe_dict(val).keys())

    def average_dicts(row):
        agg = {k: [] for k in all_keys}
        for col in cols:
            d = safe_dict(row[col])
            for k, v in d.items():
                agg[k].append(v)
        return {k: float(np.mean(v)) if v else 0.0 for k, v in agg.items()}

    return df[list(cols)].apply(average_dicts, axis=1)


def boltz_to_bindcraft_df(df: pd.DataFrame, *, include_rmsd: bool = True) -> pd.DataFrame:
    """Exact port of notebook boltz_to_bindcraft_df."""
    work_df = df.copy()
    boltz_columns = [
        "confidence_score", "ptm", "iptm", "ligand_iptm", "protein_iptm",
        "complex_plddt", "complex_iplddt", "complex_pde", "complex_ipde",
        "chains_ptm_0", "chains_ptm_1",
        "pair_chains_iptm_0_0", "pair_chains_iptm_0_1", "pair_chains_iptm_1_0", "pair_chains_iptm_1_1",
    ]
    bindcraft_columns = [
        "i_pLDDT", "ss_pLDDT", "Unrelaxed_Clashes", "Relaxed_Clashes", "Binder_Energy_Score",
        "Surface_Hydrophobicity", "ShapeComplementarity", "PackStat", "dG", "dSASA", "dG/dSASA",
        "Interface_SASA_%", "Interface_Hydrophobicity", "n_InterfaceResidues", "n_InterfaceHbonds",
        "InterfaceHbondsPercentage", "n_InterfaceUnsatHbonds", "InterfaceUnsatHbondsPercentage",
        "InterfaceAAs", "Interface_Helix%", "Interface_BetaSheet%", "Interface_Loop%", "Binder_Helix%",
        "Binder_BetaSheet%", "Binder_Loop%",
    ]
    rmsd_columns = ["binder_monomer_RMSD", "monomer_lDDT"] if include_rmsd else []
    ipsae_columns = [
        "ipSAE", "ipSAE_d0chn", "ipSAE_d0dom", "ipTM_af", "ipTM_d0chn", "pDockQ", "pDockQ2", "LIS",
    ]
    pae_columns = ["pae_all", "pae_chain_a", "pae_chain_b", "pae_interaction"]
    columns_to_melt = boltz_columns + ipsae_columns + pae_columns + rmsd_columns + bindcraft_columns

    work_df["Model"] = work_df["pdb_model_name"].apply(lambda x: int(x.split("_model_")[1][0]))
    work_df["Model_str"] = work_df["Model"].apply(lambda x: str(x + 1))

    df_long = work_df.melt(
        id_vars=["prediction_name", "Model_str"],
        value_vars=columns_to_melt,
        var_name="measurement",
        value_name="value",
    )

    df_wide = df_long.pivot(index="prediction_name", columns=["Model_str", "measurement"], values="value")
    df_wide.columns = ["_".join(col).rstrip("_") for col in df_wide.columns]
    sorted_col_groups = sort_columns_by_feature_group(list(df_wide.columns))
    blocks = []
    for base, cols in sorted_col_groups.items():
        block = df_wide[cols].copy()
        if base == "InterfaceAAs":
            avg_series = average_dicts_across_columns(block, cols)
        else:
            avg_series = block.mean(axis=1)
        block.insert(0, f"Average_{base.rstrip('_')}", avg_series)
        blocks.append(block)
    return pd.concat(blocks, axis=1).reset_index()


def net_charge(seq: str, pH: float = 7.4) -> float:
    """Exact port of notebook net_charge."""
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
    return pos - neg


def check_row_pass_filter(row, filter_json: Mapping) -> list[str]:
    """Exact port of notebook check_row_pass_filter."""
    unmet_conditions = []
    for label, conditions in filter_json.items():
        if label.startswith("Average_InterfaceAAs") or any(label.startswith(f"{i}_InterfaceAAs") for i in range(1, 6)):
            for aa, aa_conditions in conditions.items():
                row_label = row.get(label)
                if row_label is None or row_label != row_label:
                    continue
                if isinstance(row_label, str):
                    try:
                        json_value = ast.literal_eval(row_label)  # type: ignore[name-defined]  # noqa: F821
                    except Exception:
                        continue
                elif isinstance(row_label, dict):
                    json_value = row_label
                else:
                    continue
                value = json_value.get(aa)
                if value is None or aa_conditions["threshold"] is None:
                    continue
                if aa_conditions["higher"]:
                    if value < aa_conditions["threshold"]:
                        unmet_conditions.append(f"{label}_{aa}")
                else:
                    if value > aa_conditions["threshold"]:
                        unmet_conditions.append(f"{label}_{aa}")
        else:
            value = row.get(label)
            if value is None or conditions["threshold"] is None:
                continue
            if conditions["higher"]:
                if value < conditions["threshold"]:
                    unmet_conditions.append(label)
            else:
                if value > conditions["threshold"]:
                    unmet_conditions.append(label)
    return unmet_conditions


def apply_bindcraft_filter(
    df: pd.DataFrame,
    json_filters_path: Path | str | None = None,
    json_filters: Mapping | None = None,
) -> pd.DataFrame:
    """Exact port of notebook apply_bindcraft_filter."""
    if json_filters is None:
        if json_filters_path is None:
            raise ValueError("Either json_filters_path or json_filters must be provided.")
        with open(json_filters_path, "r", encoding="utf-8") as f:
            json_filters = json.load(f)
    out = df.copy()
    unmet_conditions = [check_row_pass_filter(row, json_filters) for _, row in out.iterrows()]
    out["unmet_conditions"] = unmet_conditions
    out["unmet_conditions_length"] = out["unmet_conditions"].apply(len)
    return out


def filter_bindcraft_to_boltz_posthoc(
    df: pd.DataFrame,
    *,
    max_net_charge: float = 0.0,
    min_ipsae: float = 0.85,
    deduplicate_backbone: bool = True,
) -> pd.DataFrame:
    """Exact port of bindcraft_to_boltz.ipynb Cell 42."""
    out = df.copy()
    out["binder_seq_net_charge"] = out["chain_a_seq"].apply(net_charge)
    filtered = out[
        (out["unmet_conditions_length"] == 0)
        & (out["binder_seq_net_charge"] < max_net_charge)
        & (out["Average_ipSAE"] >= min_ipsae)
    ].sort_values("Average_ipSAE", ascending=False)
    if deduplicate_backbone:
        filtered["backbone_name"] = filtered["prediction_name"].apply(lambda x: x.split("_mpnn")[0])
        filtered = filtered.drop_duplicates("backbone_name")
    return filtered


def filter_lead_optimization_posthoc(
    df: pd.DataFrame,
    parental_prediction_name: str,
    *,
    max_net_charge: float = 0.0,
    min_ipsae: float = 0.85,
    deduplicate_backbone: bool = True,
) -> pd.DataFrame:
    """Exact port of lead_optimization.ipynb Cell 49."""
    out = df.copy()
    filtered = out[
        (out["unmet_conditions_length"] == 0)
        & (out["binder_seq_net_charge"] < max_net_charge)
        & (out["Average_ipSAE"] > min_ipsae)
        | (out["binder_name"] == parental_prediction_name)
    ].sort_values("Average_ipSAE", ascending=False)
    if deduplicate_backbone:
        filtered["backbone_name"] = filtered["prediction_name"].apply(lambda x: x.split("_mpnn")[0])
        filtered = filtered.drop_duplicates("backbone_name")
    return filtered


def df_to_fasta(data: pd.DataFrame, id_col: str, seq_col: str, out_file: Path | str) -> None:
    """Exact port of notebook df_to_fasta."""
    with open(out_file, "w", encoding="utf-8") as fasta_file:
        for _, row in data.iterrows():
            fasta_file.write(f">{row[id_col]}\n{row[seq_col]}\n")


def write_report(
    data: pd.DataFrame,
    report_dir: Path | str,
    report_name: str = "report",
    pdb_maps: Mapping[str, str] | None = None,
    id_col: str = "barcode",
    seq_col: str = "seq",
) -> dict[str, Path]:
    """Exact port of notebook write_report."""
    out_dir = Path(report_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report_tsv_path = out_dir / f"{report_name}.tsv"
    data.to_csv(report_tsv_path, sep="\t", index=False)

    copied_dirs: dict[str, Path] = {}
    if pdb_maps is not None:
        for dirname, colname in pdb_maps.items():
            dest_dir = out_dir / dirname
            dest_dir.mkdir(parents=True, exist_ok=True)
            copied_dirs[dirname] = dest_dir
            for _, row in data.iterrows():
                pdb_path = row[colname]
                shutil.copy(pdb_path, dest_dir)

    report_fasta_path = out_dir / f"{report_name}.fasta"
    df_to_fasta(data, id_col, seq_col, report_fasta_path)
    return {"tsv": report_tsv_path, "fasta": report_fasta_path, **copied_dirs}


def build_mutation_matrix(sequences: Sequence[str], reference: str) -> pd.DataFrame:
    """Exact port of lead_optimization.ipynb Cell 56 mutation matrix calculation."""
    aa_list = list("ACDEFGHIKLMNPQRSTVWY")
    L = len(reference)
    mut_matrix = pd.DataFrame(0, index=aa_list, columns=[f"{reference[i]}{i + 1}" for i in range(L)])
    for seq in sequences:
        if len(seq) != L:
            continue
        for i, (ref_aa, alt_aa) in enumerate(zip(reference, seq)):
            if alt_aa != ref_aa and alt_aa in aa_list:
                mut_matrix.loc[alt_aa, f"{ref_aa}{i + 1}"] += 1
    return mut_matrix
