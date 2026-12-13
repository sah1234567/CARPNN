"""Phase 1 equivalent migration of workflows/LigandMPNN/*.sh and lead_optimization.ipynb Steps 1-2."""

from __future__ import annotations

from pathlib import Path
import shutil
from typing import Iterable, Sequence

import pandas as pd

from .runtime import CommandResult, CommandRunner, LegacyRuntimeConfig, default_command_runner


VALID_MPNN_MODES = ("all", "interface", "noninterface")


def swap_chains(
    input_pdb: Path | str,
    output_pdb: Path | str,
    *,
    chain_a: str = "B",
    chain_b: str = "A",
    renumber: bool = False,
    config: LegacyRuntimeConfig | None = None,
    runner: CommandRunner = default_command_runner,
) -> CommandResult:
    """Equivalent to workflows/LigandMPNN/swap_chain.py CLI invocation."""
    cfg = config or LegacyRuntimeConfig.from_env()
    script = cfg.script_path("workflows", "LigandMPNN", "swap_chain.py")
    cmd = [
        cfg.carpnn_python,
        str(script),
        str(input_pdb),
        str(output_pdb),
        "--chain-a",
        chain_a,
        "--chain-b",
        chain_b,
    ]
    if renumber:
        cmd.append("--renumber")
    return runner(cmd, None, cfg.child_env())


def extract_interface_residues(
    pdb_file: Path | str,
    *,
    binder_chain: str = "A",
    target_chain: str = "B",
    cutoff: float = 4.0,
    invert: bool = False,
    output_json: Path | str | None = None,
    config: LegacyRuntimeConfig | None = None,
    runner: CommandRunner = default_command_runner,
) -> CommandResult:
    """Equivalent to workflows/LigandMPNN/get_interface_residues.py CLI invocation."""
    cfg = config or LegacyRuntimeConfig.from_env()
    script = cfg.script_path("workflows", "LigandMPNN", "get_interface_residues.py")
    cmd = [
        cfg.carpnn_python,
        str(script),
        str(pdb_file),
        binder_chain,
        target_chain,
        "--cutoff",
        str(cutoff),
    ]
    if invert:
        cmd.append("--invert")
    if output_json is not None:
        cmd.extend(["--output_json", str(output_json)])
    return runner(cmd, None, cfg.child_env())


def run_soluble_mpnn(
    mode: str,
    input_pdb: Path | str,
    interface_residues: Path | str,
    suffix_name: str,
    output_dir: Path | str,
    *,
    binder_chain: str = "A",
    target_chain: str = "B",
    batch_size: int = 5,
    num_batch: int = 1,
    temperature: float = 0.4,
    seed: int = 1,
    omit_aa: str = "C",
    config: LegacyRuntimeConfig | None = None,
    runner: CommandRunner = default_command_runner,
) -> CommandResult:
    """Equivalent to SoluableMPNN_{all,interface,noninterface}_mutagenesis.sh."""
    if mode not in VALID_MPNN_MODES:
        raise ValueError(f"Unsupported MPNN mode {mode!r}; expected one of {VALID_MPNN_MODES}")

    cfg = config or LegacyRuntimeConfig.from_env()
    if cfg.ligandmpnn_dir is None or cfg.ligandmpnn_python is None or cfg.solublempnn_checkpoint is None:
        raise ValueError("LigandMPNN paths and SolubleMPNN checkpoint must be configured.")

    input_pdb_path = Path(input_pdb)
    interface_path = Path(interface_residues)
    out_path = Path(output_dir)
    input_copy_dir = out_path / "input"
    input_copy_dir.mkdir(parents=True, exist_ok=True)

    # Mirror the shell scripts: copy inputs into output_dir/input and write run_arguments.txt.
    if input_pdb_path.exists():
        shutil.copy(input_pdb_path, input_copy_dir / input_pdb_path.name)
    if interface_path.exists():
        shutil.copy(interface_path, input_copy_dir / interface_path.name)

    run_args_text = "\n".join(
        [
            f"INPUT_PDB={input_pdb}",
            f"INTERFACE_RESIDUES={interface_residues}",
            f"OUTPUT_DIR={output_dir}",
            f"BINDER_CHAIN={binder_chain}",
            f"TARGET_CHAIN={target_chain}",
            f"SUFFIX_NAME={suffix_name}",
        ]
    ) + "\n"
    (out_path / "run_arguments.txt").write_text(run_args_text, encoding="utf-8")

    cmd = [
        str(cfg.ligandmpnn_python),
        str(cfg.ligandmpnn_dir / "run.py"),
        "--seed",
        str(seed),
        "--model_type",
        "soluble_mpnn",
        "--checkpoint_soluble_mpnn",
        str(cfg.solublempnn_checkpoint),
        "--pdb_path",
        str(input_pdb),
        "--out_folder",
        str(output_dir),
    ]
    if mode == "interface":
        cmd.extend(["--redesigned_residues_multi", str(interface_residues)])
    elif mode == "noninterface":
        cmd.extend(["--fixed_residues_multi", str(interface_residues)])

    cmd.extend(
        [
            "--temperature",
            str(temperature),
            "--save_stats",
            "1",
            "--omit_AA",
            omit_aa,
            "--chains_to_design",
            binder_chain,
            "--batch_size",
            str(batch_size),
            "--number_of_batches",
            str(num_batch),
            "--file_ending",
            suffix_name,
        ]
    )
    return runner(cmd, None, cfg.child_env())


def parse_ligandmpnn_fasta(fasta_path: Path | str, mpnn_type: str = "all") -> pd.DataFrame:
    """Exact port of lead_optimization.ipynb Cell 7 parse_ligandmpnn_fasta."""
    records = []
    with open(fasta_path, "r", encoding="utf-8") as f:
        current_record = {}
        for line in f:
            line = line.strip()
            if line.startswith(">"):
                if current_record:
                    records.append(current_record)
                    current_record = {}
                header = line[1:]
                fields = header.split(",")
                for field in fields:
                    if "=" in field:
                        key, val = field.strip().split("=", 1)
                        current_record[key.strip()] = val.strip()
                    else:
                        current_record["name"] = field.strip()
            else:
                if ":" in line:
                    binder_seq, target_seq = line.split(":")
                    current_record["binder_seq"] = binder_seq
                    current_record["target_seq"] = target_seq
                else:
                    current_record["sequence"] = line
        if current_record:
            records.append(current_record)

    mpnn_df = pd.DataFrame(records)
    mpnn_df["mpnn_type"] = mpnn_type
    return mpnn_df


def format_id(x) -> str:
    """Exact port of lead_optimization.ipynb Cell 9 format_id."""
    try:
        return f"{int(x):04d}"
    except (ValueError, TypeError):
        return str(x)


def hamming_distance(s1: str, s2: str) -> int:
    """Exact port of lead_optimization.ipynb Cells 9 & 38 hamming_distance."""
    if len(s1) != len(s2):
        raise ValueError("Strings must be of equal length")
    return sum(c1 != c2 for c1, c2 in zip(s1, s2))


def prepare_mpnn_colabfold_table(
    fasta_specs: Sequence[tuple[Path | str, str]],
    *,
    name_prefix: str = "BCMA",
    target_name: str = "BCMA",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Exact port of lead_optimization.ipynb Steps 2.1-2.3."""
    dfs_to_combine = [parse_ligandmpnn_fasta(path, mpnn_type) for path, mpnn_type in fasta_specs]
    combined_mpnn_df = pd.concat(dfs_to_combine, ignore_index=True)
    combined_mpnn_df["id"] = combined_mpnn_df["id"].fillna("wildtype")
    combined_mpnn_df["id_str"] = combined_mpnn_df["id"].apply(format_id)
    combined_mpnn_df["mpnn_name_short"] = combined_mpnn_df.apply(
        lambda row: f"{name_prefix}_{row['mpnn_type']}_{row['id_str']}", axis=1
    )
    combined_mpnn_df = combined_mpnn_df.drop_duplicates("binder_seq").reset_index(drop=True)
    og_binder_sequence = combined_mpnn_df[combined_mpnn_df["id"] == "wildtype"]["binder_seq"].iloc[0]
    combined_mpnn_df["hamming_to_wildtype"] = combined_mpnn_df["binder_seq"].apply(
        lambda x: hamming_distance(x, og_binder_sequence)
    )

    combined_mpnn_df["colabfold_id"] = combined_mpnn_df["mpnn_name_short"] + "__" + target_name
    combined_mpnn_df["colabfold_sequence"] = combined_mpnn_df["binder_seq"] + ":" + combined_mpnn_df["target_seq"]
    colabfold_df = combined_mpnn_df[["colabfold_id", "colabfold_sequence"]].rename(
        columns={"colabfold_id": "id", "colabfold_sequence": "sequence"}
    )
    return combined_mpnn_df, colabfold_df
