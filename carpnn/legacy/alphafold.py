"""Phase 1 equivalent migration of workflows/AlphaFold/run_alphafold_monomer*.sh."""

from __future__ import annotations

from pathlib import Path

from .runtime import CommandResult, CommandRunner, LegacyRuntimeConfig, default_command_runner


def run_alphafold_monomer(
    input_fasta: Path | str,
    output_dir: Path | str,
    *,
    af2_models: str = "4",
    af2_recycles: int = 10,
    config: LegacyRuntimeConfig | None = None,
    runner: CommandRunner = default_command_runner,
) -> CommandResult:
    """Equivalent to workflows/AlphaFold/run_alphafold_monomer.sh."""
    cfg = config or LegacyRuntimeConfig.from_env()
    if not cfg.rfdaa_af2_python or cfg.rfdaa_af2_py is None:
        raise ValueError("RFDAA_AF2_PYTHON and RFDAA_AF2_PY must be configured for legacy AF2 monomer folding.")
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(cfg.rfdaa_af2_python),
        str(cfg.rfdaa_af2_py),
        "--af-nrecycles",
        str(af2_recycles),
        "--af-models",
        str(af2_models),
        "--fasta",
        str(input_fasta),
        "--scorefile",
        str(out_path / "AF2_score.csv"),
    ]
    return runner(cmd, out_path, cfg.child_env())


def run_alphafold_monomer_batch(
    input_dir: Path | str,
    output_dir: Path | str,
    *,
    af2_models: str = "4",
    af2_recycles: int = 10,
    config: LegacyRuntimeConfig | None = None,
    runner: CommandRunner = default_command_runner,
) -> list[tuple[str, CommandResult]]:
    """Equivalent to workflows/AlphaFold/run_alphafold_monomer_array.sh."""
    cfg = config or LegacyRuntimeConfig.from_env()
    in_path = Path(input_dir)
    out_root = Path(output_dir)
    results: list[tuple[str, CommandResult]] = []
    for fasta_file in sorted(in_path.glob("*.fasta")):
        out_subdir = out_root / fasta_file.stem
        out_subdir.mkdir(parents=True, exist_ok=True)
        res = run_alphafold_monomer(
            fasta_file,
            out_subdir,
            af2_models=af2_models,
            af2_recycles=af2_recycles,
            config=cfg,
            runner=runner,
        )
        results.append((fasta_file.stem, res))
    return results
