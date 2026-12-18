"""Phase 1 equivalent migration of workflows/Boltz/06..10*.sh scripts."""

from __future__ import annotations

from pathlib import Path

from .runtime import CommandResult, CommandRunner, LegacyRuntimeConfig, default_command_runner


def find_predictions_dirs(parent_dir: Path | str) -> list[Path]:
    """Find all nested subdirectories named 'predictions', sorted deterministically."""
    root = Path(parent_dir)
    return sorted(p for p in root.rglob("predictions") if p.is_dir())


def run_ipsae(
    pred_dir: Path | str,
    *,
    pae_cutoff: int = 10,
    dist_cutoff: int = 10,
    model_type: str = "boltz1",
    output_type: str = "pdb",
    config: LegacyRuntimeConfig | None = None,
    runner: CommandRunner = default_command_runner,
) -> list[CommandResult]:
    """Equivalent to workflows/Boltz/06_run_ipsae.sh."""
    cfg = config or LegacyRuntimeConfig.from_env()
    script = cfg.script_path("public", "ipSAE", "ipsae_modified.py")
    pred_root = Path(pred_dir)
    results: list[CommandResult] = []
    for sub_dir in sorted(p for p in pred_root.iterdir() if p.is_dir()):
        for pdb_file in sorted(sub_dir.glob(f"*.{output_type}")):
            npz_file = sub_dir / f"pae_{pdb_file.stem}.npz"
            if not npz_file.is_file():
                continue
            cmd = [
                cfg.carpnn_python,
                str(script),
                str(npz_file),
                str(pdb_file),
                str(pae_cutoff),
                str(dist_cutoff),
                str(model_type),
                str(output_type),
            ]
            results.append(runner(cmd, None, cfg.child_env()))
    return results


def run_ipsae_batch(
    parent_dir: Path | str,
    *,
    pae_cutoff: int = 10,
    dist_cutoff: int = 10,
    model_type: str = "boltz1",
    output_type: str = "pdb",
    config: LegacyRuntimeConfig | None = None,
    runner: CommandRunner = default_command_runner,
) -> list[CommandResult]:
    """Equivalent to workflows/Boltz/06b_run_ipsae_array.sh."""
    all_results: list[CommandResult] = []
    for pred_dir in find_predictions_dirs(parent_dir):
        all_results.extend(
            run_ipsae(
                pred_dir,
                pae_cutoff=pae_cutoff,
                dist_cutoff=dist_cutoff,
                model_type=model_type,
                output_type=output_type,
                config=config,
                runner=runner,
            )
        )
    return all_results


def run_pae(
    pred_dir: Path | str,
    *,
    binder_chain: str = "A",
    target_chain: str = "B",
    config: LegacyRuntimeConfig | None = None,
    runner: CommandRunner = default_command_runner,
) -> list[CommandResult]:
    """Equivalent to workflows/Boltz/07_run_pae.sh."""
    cfg = config or LegacyRuntimeConfig.from_env()
    script = cfg.script_path("workflows", "Boltz", "calculate_pae.py")
    pred_root = Path(pred_dir)
    results: list[CommandResult] = []
    for sub_dir in sorted(p for p in pred_root.iterdir() if p.is_dir()):
        cmd = [
            cfg.carpnn_python,
            str(script),
            "-dir",
            str(sub_dir),
            "--binder_chain",
            binder_chain,
            "--target_chain",
            target_chain,
        ]
        results.append(runner(cmd, None, cfg.child_env()))
    return results


def run_pae_batch(
    parent_dir: Path | str,
    *,
    binder_chain: str = "A",
    target_chain: str = "B",
    config: LegacyRuntimeConfig | None = None,
    runner: CommandRunner = default_command_runner,
) -> list[CommandResult]:
    """Equivalent to workflows/Boltz/07b_run_pae_array.sh."""
    all_results: list[CommandResult] = []
    for pred_dir in find_predictions_dirs(parent_dir):
        all_results.extend(
            run_pae(
                pred_dir,
                binder_chain=binder_chain,
                target_chain=target_chain,
                config=config,
                runner=runner,
            )
        )
    return all_results


def run_rosetta(
    pred_dir: Path | str,
    *,
    binder_chain: str = "A",
    no_relax: bool = False,
    config: LegacyRuntimeConfig | None = None,
    runner: CommandRunner = default_command_runner,
) -> list[CommandResult]:
    """Equivalent to workflows/Boltz/08_run_rosetta.sh."""
    cfg = config or LegacyRuntimeConfig.from_env()
    if not cfg.rosetta_python:
        raise ValueError("CARPNN_ROSETTA_PYTHON must be configured to run Rosetta scoring.")
    script = cfg.script_path("workflows", "Boltz", "bindcraft_utils.py")
    pred_root = Path(pred_dir)
    results: list[CommandResult] = []
    for sub_dir in sorted(p for p in pred_root.iterdir() if p.is_dir()):
        cmd = [
            str(cfg.rosetta_python),
            str(script),
            "-pdbdir",
            str(sub_dir),
            "-binder_chain",
            binder_chain,
            "-out",
            str(sub_dir / "binding_interface.tsv"),
        ]
        if no_relax:
            cmd.append("-no_relax")
        results.append(runner(cmd, None, cfg.child_env()))
    return results


def run_rosetta_batch(
    parent_dir: Path | str,
    *,
    binder_chain: str = "A",
    no_relax: bool = False,
    config: LegacyRuntimeConfig | None = None,
    runner: CommandRunner = default_command_runner,
) -> list[CommandResult]:
    """Equivalent to workflows/Boltz/08b_run_rosetta_array.sh."""
    all_results: list[CommandResult] = []
    for pred_dir in find_predictions_dirs(parent_dir):
        all_results.extend(
            run_rosetta(
                pred_dir,
                binder_chain=binder_chain,
                no_relax=no_relax,
                config=config,
                runner=runner,
            )
        )
    return all_results


def run_rmsd(
    input_csv: Path | str,
    output_csv: Path | str,
    *,
    pred_col: str = "binder_path",
    monomer_col: str = "monomer_pdb",
    backbone_col: str | None = None,
    compute_monomer_rmsd: bool = True,
    compute_target_rmsd: bool = False,
    compute_hotspot_rmsd: bool = False,
    compute_all: bool = False,
    binder_chain: str = "A",
    target_chain: str = "B",
    config: LegacyRuntimeConfig | None = None,
    runner: CommandRunner = default_command_runner,
) -> CommandResult:
    """Equivalent to workflows/Boltz/09_run_rmsd.sh."""
    cfg = config or LegacyRuntimeConfig.from_env()
    script = cfg.script_path("workflows", "Boltz", "calculate_rmsd.py")
    cmd = [
        cfg.carpnn_python,
        str(script),
        "-csv",
        str(input_csv),
        "-pred_col",
        pred_col,
        "-monomer_col",
        monomer_col,
    ]
    if backbone_col:
        cmd.extend(["-backbone_col", backbone_col])
    if compute_all:
        cmd.append("--all")
    else:
        if compute_monomer_rmsd:
            cmd.append("--compute_monomer_rmsd")
        if compute_target_rmsd:
            cmd.append("--compute_target_rmsd")
        if compute_hotspot_rmsd:
            cmd.append("--compute_hotspot_rmsd")
    cmd.extend(
        [
            "--binder_chain",
            binder_chain,
            "--target_chain",
            target_chain,
            "-out",
            str(output_csv),
        ]
    )
    return runner(cmd, None, cfg.child_env())


def aggregate_boltz_outputs(
    pred_dir: Path | str,
    output_dir: Path | str,
    *,
    config: LegacyRuntimeConfig | None = None,
    runner: CommandRunner = default_command_runner,
) -> list[tuple[str, Path, CommandResult]]:
    """Equivalent to workflows/Boltz/10_aggregate_boltz_outputs.sh."""
    cfg = config or LegacyRuntimeConfig.from_env()
    pred_root = Path(pred_dir)
    if not pred_root.is_dir():
        raise FileNotFoundError(f"Prediction directory '{pred_root}' not found.")
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    script = cfg.script_path("workflows", "Boltz", "aggregate_boltz_outputs.py")
    results: list[tuple[str, Path, CommandResult]] = []
    for subdir in sorted(p for p in pred_root.iterdir() if p.is_dir()):
        out_csv = out_root / f"{subdir.name}.csv"
        cmd = [
            cfg.carpnn_python,
            str(script),
            str(subdir),
            "--output_csv",
            str(out_csv),
        ]
        res = runner(cmd, None, cfg.child_env())
        results.append((subdir.name, out_csv, res))
    return results
