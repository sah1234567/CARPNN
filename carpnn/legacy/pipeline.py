"""Phase 1 unified Python orchestrator migrating all wrapper shell scripts and both notebooks."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import pandas as pd

from . import alphafold, boltz, mpnn, notebooks, scoring
from .runtime import CommandRunner, LegacyRuntimeConfig, default_command_runner


def run_boltz_step_02_05(
    input_csv: Path | str,
    master_output_dir: Path | str,
    n_chunks: int,
    *,
    mode: str = "pair",
    config: LegacyRuntimeConfig | None = None,
    runner: CommandRunner = default_command_runner,
) -> dict[str, Path]:
    """Equivalent to boltz_pipeline_wrapper_step_02_05{,_monomer,_multimer}_HC.sh."""
    master = Path(master_output_dir)
    msa_dir = master / "colabsearch_output"
    yaml_dir = master / "boltz_inputs"
    split_yaml_dir = yaml_dir / "input_yamls_chunked"
    pred_dir = master / "boltz_predictions"

    boltz.generate_local_msa(input_csv, msa_dir, config=config, runner=runner)
    if mode == "pair":
        boltz.prep_boltz_yamls(msa_dir, input_csv, yaml_dir, config=config, runner=runner)
    elif mode == "monomer":
        boltz.prep_boltz_yamls_multimer(msa_dir, yaml_dir, input_csv, config=config, runner=runner)
    elif mode == "multimer":
        boltz.prep_boltz_yamls_multimer(msa_dir, yaml_dir, None, config=config, runner=runner)
    else:
        raise ValueError(f"Unknown Boltz 02-05 wrapper mode: {mode!r}")

    boltz.split_boltz_yamls(yaml_dir / "input_yamls", split_yaml_dir, n_chunks, config=config, runner=runner)
    boltz.run_boltz_local_msa_batch(split_yaml_dir, pred_dir, config=config, runner=runner)
    return {
        "msa_dir": msa_dir,
        "yaml_dir": yaml_dir,
        "split_yaml_dir": split_yaml_dir,
        "pred_dir": pred_dir,
    }


def run_boltz_step_06_08(
    prediction_output_dir: Path | str,
    *,
    multimer_only: bool = False,
    binder_chain: str = "A",
    no_relax: bool = True,
    config: LegacyRuntimeConfig | None = None,
    runner: CommandRunner = default_command_runner,
) -> None:
    """Equivalent to boltz_pipeline_wrapper_step_06_08_HC.sh and step_06_07_multimer_HC.sh."""
    scoring.run_ipsae_batch(prediction_output_dir, config=config, runner=runner)
    scoring.run_pae_batch(prediction_output_dir, config=config, runner=runner)
    if not multimer_only:
        scoring.run_rosetta_batch(
            prediction_output_dir,
            binder_chain=binder_chain,
            no_relax=no_relax,
            config=config,
            runner=runner,
        )


def run_bindcraft_to_boltz_pipeline(
    final_design_stats_paths: Sequence[Path | str],
    *,
    target_name: str,
    target_seq: str,
    work_dir: Path | str,
    n_chunks: int = 2,
    run_monomer: bool = False,
    monomer_parts: int = 2,
    filter_json_path: Path | str | None = None,
    report_name: str = "BCMABinders",
    config: LegacyRuntimeConfig | None = None,
    runner: CommandRunner = default_command_runner,
) -> pd.DataFrame:
    """Unified Phase 1 Python orchestration of notebooks/bindcraft_to_boltz.ipynb."""
    cfg = config or LegacyRuntimeConfig.from_env()
    work = Path(work_dir)
    input_tables = work / "input_tables"
    input_tables.mkdir(parents=True, exist_ok=True)
    predictions_root = work / "predictions"
    agg_dir = predictions_root / "boltz_predictions_aggregated"

    bc_df_combined = pd.concat([pd.read_csv(p) for p in final_design_stats_paths], ignore_index=True)
    colab_df = notebooks.bc_to_colab(bc_df_combined, target_name, target_seq)
    colab_csv = input_tables / "colabfold_table.csv"
    colab_df.to_csv(colab_csv, index=False)

    dirs = run_boltz_step_02_05(colab_csv, predictions_root, n_chunks, mode="pair", config=cfg, runner=runner)
    run_boltz_step_06_08(dirs["pred_dir"], multimer_only=False, no_relax=True, config=cfg, runner=runner)
    scoring.aggregate_boltz_outputs(dirs["pred_dir"], agg_dir, config=cfg, runner=runner)

    combined_boltz_df = notebooks.load_aggregated_boltz_tables(agg_dir, colab_csv)
    if run_monomer:
        fasta_dir = input_tables / "monomer_fasta"
        _, chunk_dir = notebooks.dataframe_to_fasta_and_split(
            bc_df_combined, fasta_dir, id_col="Design", seq_col="Sequence", num_parts=monomer_parts
        )
        af2_out = predictions_root / "af2_monomers"
        alphafold.run_alphafold_monomer_batch(chunk_dir, af2_out, config=cfg, runner=runner)
        af2_df = notebooks.load_af2_monomer_dir(af2_out)
        rmsd_in = input_tables / "rmsd_table.csv"
        rmsd_out = input_tables / "rmsd_table_monomer.csv"
        notebooks.build_rmsd_input_table(af2_df, combined_boltz_df).to_csv(rmsd_in, index=False)
        scoring.run_rmsd(rmsd_in, rmsd_out, config=cfg, runner=runner)
        wide_src = notebooks.merge_monomer_rmsd(combined_boltz_df, rmsd_out, af2_df)
    else:
        wide_src = combined_boltz_df

    wide_df = notebooks.boltz_to_bindcraft_df(wide_src, include_rmsd=run_monomer)
    wide_df["binder_name"] = wide_df["prediction_name"].apply(lambda x: x.split("__")[0])
    wide_df = wide_df.merge(
        combined_boltz_df[["binder_name", "chain_a_seq"]].drop_duplicates(), on="binder_name"
    )
    filt_path = Path(filter_json_path) if filter_json_path else cfg.script_path("filters", "Boltz1_default_filters.json")
    wide_df = notebooks.apply_bindcraft_filter(wide_df, json_filters_path=filt_path)
    filtered = notebooks.filter_bindcraft_to_boltz_posthoc(wide_df)
    top_merged = filtered.merge(
        combined_boltz_df[["binder_name", "pdb_path"]].drop_duplicates("binder_name"),
        how="left",
        on="binder_name",
    ).rename(columns={"chain_a_seq": "binder_sequence"})
    notebooks.write_report(
        top_merged,
        report_dir=work / "final_report",
        report_name=report_name,
        id_col="binder_name",
        seq_col="binder_sequence",
        pdb_maps={"boltz1_pdbs": "pdb_path"},
    )
    return top_merged


def run_lead_optimization_pipeline(
    input_pdb: Path | str,
    *,
    work_dir: Path | str,
    name_prefix: str = "BCMA",
    target_name: str = "BCMA",
    swap_input_chains: bool = False,
    renumber_swapped: bool = True,
    interface_cutoff: float = 4.0,
    mpnn_modes: Sequence[str] = ("all", "interface", "noninterface"),
    batch_size: int = 5,
    num_batch: int = 1,
    temperature: float = 0.4,
    n_chunks: int = 3,
    run_monomer: bool = False,
    monomer_parts: int = 2,
    filter_json_path: Path | str | None = None,
    report_name: str = "BCMAEvolvedBinders",
    config: LegacyRuntimeConfig | None = None,
    runner: CommandRunner = default_command_runner,
) -> pd.DataFrame:
    """Unified Phase 1 Python orchestration of notebooks/lead_optimization.ipynb."""
    cfg = config or LegacyRuntimeConfig.from_env()
    work = Path(work_dir)
    struct_dir = work / "input_structure"
    evolved_dir = work / "evolved_sequences"
    input_tables = work / "input_tables"
    predictions_root = work / "predictions"
    agg_dir = predictions_root / "boltz_predictions_aggregated"
    struct_dir.mkdir(parents=True, exist_ok=True)
    input_tables.mkdir(parents=True, exist_ok=True)

    pdb_path = Path(input_pdb)
    if swap_input_chains:
        swapped = struct_dir / f"{pdb_path.stem}_chain_swapped.pdb"
        mpnn.swap_chains(pdb_path, swapped, renumber=renumber_swapped, config=cfg, runner=runner)
        working_pdb = swapped
    else:
        working_pdb = pdb_path

    iface_jsonl = struct_dir / f"{working_pdb.stem}_interface_residues.jsonl"
    mpnn.extract_interface_residues(
        working_pdb,
        binder_chain="A",
        target_chain="B",
        cutoff=interface_cutoff,
        output_json=iface_jsonl,
        config=cfg,
        runner=runner,
    )

    mode_meta = {
        "all": ("_all_redesigned", "all_redesigned", "all"),
        "interface": ("_interface_redesigned", "interface_redesigned", "int"),
        "noninterface": ("_non_interface_redesigned", "noninterface_redesigned", "nonint"),
    }
    fasta_specs: list[tuple[Path, str]] = []
    for mode in mpnn_modes:
        suffix, subdir, tag = mode_meta[mode]
        out_dir = evolved_dir / subdir
        mpnn.run_soluble_mpnn(
            mode,
            working_pdb,
            iface_jsonl,
            suffix,
            out_dir,
            batch_size=batch_size,
            num_batch=num_batch,
            temperature=temperature,
            config=cfg,
            runner=runner,
        )
        fasta_specs.append((out_dir / "seqs" / f"{working_pdb.stem}{suffix}.fa", tag))

    combined_mpnn_df, colab_df = mpnn.prepare_mpnn_colabfold_table(
        fasta_specs, name_prefix=name_prefix, target_name=target_name
    )
    colab_csv = input_tables / "colabfold_table.csv"
    colab_df.to_csv(colab_csv, index=False)

    dirs = run_boltz_step_02_05(colab_csv, predictions_root, n_chunks, mode="pair", config=cfg, runner=runner)
    run_boltz_step_06_08(dirs["pred_dir"], multimer_only=False, no_relax=True, config=cfg, runner=runner)
    scoring.aggregate_boltz_outputs(dirs["pred_dir"], agg_dir, config=cfg, runner=runner)

    combined_boltz_df = notebooks.load_aggregated_boltz_tables(agg_dir, colab_csv)
    if run_monomer:
        fasta_dir = input_tables / "monomer_fasta"
        _, chunk_dir = notebooks.dataframe_to_fasta_and_split(
            combined_mpnn_df, fasta_dir, id_col="mpnn_name_short", seq_col="binder_seq", num_parts=monomer_parts
        )
        af2_out = predictions_root / "af2_monomers"
        alphafold.run_alphafold_monomer_batch(chunk_dir, af2_out, config=cfg, runner=runner)
        af2_df = notebooks.load_af2_monomer_dir(af2_out)
        rmsd_in = input_tables / "rmsd_table.csv"
        rmsd_out = input_tables / "rmsd_table_monomer.csv"
        notebooks.build_rmsd_input_table(af2_df, combined_boltz_df).to_csv(rmsd_in, index=False)
        scoring.run_rmsd(rmsd_in, rmsd_out, config=cfg, runner=runner)
        wide_src = notebooks.merge_monomer_rmsd(combined_boltz_df, rmsd_out, af2_df)
    else:
        wide_src = combined_boltz_df

    wide_df = notebooks.boltz_to_bindcraft_df(wide_src, include_rmsd=run_monomer)
    wide_df["binder_name"] = wide_df["prediction_name"].apply(lambda x: x.split("__")[0])
    wide_df = wide_df.merge(
        combined_boltz_df[["binder_name", "chain_a_seq"]].drop_duplicates(), on="binder_name"
    )
    first_tag = mode_meta[mpnn_modes[0]][2]
    parental_prediction_name = f"{name_prefix}_{first_tag}_wildtype__{target_name}"
    og_seq = wide_df[wide_df["prediction_name"] == parental_prediction_name]["chain_a_seq"].item()
    wide_df["binder_seq_net_charge"] = wide_df["chain_a_seq"].apply(notebooks.net_charge)
    wide_df["hamming_to_wildtype"] = wide_df["chain_a_seq"].apply(lambda x: mpnn.hamming_distance(x, og_seq))

    filt_path = Path(filter_json_path) if filter_json_path else cfg.script_path("filters", "Boltz1_default_filters.json")
    wide_df = notebooks.apply_bindcraft_filter(wide_df, json_filters_path=filt_path)
    wide_df["evo_type"] = wide_df["prediction_name"].apply(lambda x: x.split("_")[1])
    filtered = notebooks.filter_lead_optimization_posthoc(wide_df, parental_prediction_name)
    top_merged = filtered.merge(
        combined_boltz_df[["binder_name", "pdb_path"]].drop_duplicates("binder_name"),
        how="left",
        on="binder_name",
    ).rename(columns={"chain_a_seq": "binder_sequence"})
    top_merged.loc[top_merged["prediction_name"] == parental_prediction_name, "evo_type"] = "parental"
    notebooks.write_report(
        top_merged,
        report_dir=work / "final_selection",
        report_name=report_name,
        id_col="binder_name",
        seq_col="binder_sequence",
        pdb_maps={"boltz1_pdbs": "pdb_path"},
    )
    return top_merged
