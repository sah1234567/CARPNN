"""Phase 1 equivalent migration of workflows/Boltz/02..05*.sh scripts."""

from __future__ import annotations

from pathlib import Path

from .runtime import CommandResult, CommandRunner, LegacyRuntimeConfig, default_command_runner


def generate_local_msa(
    input_csv: Path | str,
    outdir: Path | str,
    *,
    config: LegacyRuntimeConfig | None = None,
    runner: CommandRunner = default_command_runner,
) -> CommandResult:
    """Equivalent to workflows/Boltz/02_generate_msa.sh."""
    cfg = config or LegacyRuntimeConfig.from_env()
    input_path = Path(input_csv)
    out_path = Path(outdir)
    out_path.mkdir(parents=True, exist_ok=True)
    cmd = [
        "singularity",
        "run",
        "-B",
        f"{input_path.parent}:/input_dir",
        "-B",
        f"{Path.cwd()}:/work",
        "-B",
        f"{out_path}:/outputs",
        "-B",
        f"{cfg.colabfold_db_folder}:/db_folder",
        cfg.colabfold_sif_path,
        "colabfold_search",
        f"/input_dir/{input_path.name}",
        "/db_folder",
        "/outputs",
    ]
    return runner(cmd, None, cfg.child_env())


def prep_boltz_yamls(
    a3m_dir: Path | str,
    colabsearch_input: Path | str,
    out_dir: Path | str,
    *,
    config: LegacyRuntimeConfig | None = None,
    runner: CommandRunner = default_command_runner,
) -> CommandResult:
    """Equivalent to workflows/Boltz/03_prep_boltz_yamls.sh."""
    cfg = config or LegacyRuntimeConfig.from_env()
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    script = cfg.script_path("workflows", "Boltz", "generate_yaml.py")
    cmd = [
        cfg.carpnn_python,
        str(script),
        "-i",
        str(colabsearch_input),
        "-msa",
        str(a3m_dir),
        "-out",
        str(out_dir),
    ]
    return runner(cmd, None, cfg.child_env())


def prep_boltz_yamls_multimer(
    a3m_dir: Path | str,
    out_dir: Path | str,
    colabfold_csv: Path | str | None = None,
    *,
    config: LegacyRuntimeConfig | None = None,
    runner: CommandRunner = default_command_runner,
) -> CommandResult:
    """Equivalent to workflows/Boltz/03b_prep_boltz_yamls_multimer.sh."""
    cfg = config or LegacyRuntimeConfig.from_env()
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    script = cfg.script_path("workflows", "Boltz", "generate_yaml_multimer.py")
    cmd = [
        cfg.carpnn_python,
        str(script),
        str(a3m_dir),
        "-o",
        str(out_dir),
    ]
    if colabfold_csv:
        cmd.extend(["-colabfold", str(colabfold_csv)])
    return runner(cmd, None, cfg.child_env())


def split_boltz_yamls(
    input_dir: Path | str,
    output_dir: Path | str,
    n_chunks: int,
    *,
    config: LegacyRuntimeConfig | None = None,
    runner: CommandRunner = default_command_runner,
) -> CommandResult:
    """Equivalent to workflows/Boltz/04_split_boltz_yamls.sh."""
    cfg = config or LegacyRuntimeConfig.from_env()
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    script = cfg.script_path("workflows", "Boltz", "split_dir.py")
    cmd = [
        cfg.carpnn_python,
        str(script),
        "-src",
        str(input_dir),
        "-dest",
        str(out_path),
        "-n",
        str(n_chunks),
        "-csv",
        str(out_path / "split.csv"),
    ]
    return runner(cmd, None, cfg.child_env())


def _build_boltz_predict_cmd(
    input_path: Path | str,
    output_dir: Path | str,
    *,
    use_msa_server: bool,
    diffusion_samples: int,
    recycling_steps: int,
    output_format: str,
    config: LegacyRuntimeConfig,
) -> list[str]:
    cmd = [
        str(config.boltz_path),
        "predict",
        str(input_path),
        "--out_dir",
        str(output_dir),
    ]
    if config.boltz_cache is not None:
        cmd.extend(["--cache", str(config.boltz_cache)])
    cmd.extend(
        [
            "--recycling_steps",
            str(recycling_steps),
            "--diffusion_samples",
            str(diffusion_samples),
            "--output_format",
            output_format,
        ]
    )
    if use_msa_server:
        cmd.append("--use_msa_server")
    cmd.append("--write_full_pae")
    return cmd


def run_boltz_local_msa(
    input_path: Path | str,
    output_dir: Path | str,
    *,
    diffusion_samples: int = 5,
    recycling_steps: int = 10,
    output_format: str = "pdb",
    config: LegacyRuntimeConfig | None = None,
    runner: CommandRunner = default_command_runner,
) -> CommandResult:
    """Equivalent to workflows/Boltz/05_run_boltz_with_local_msa.sh."""
    cfg = config or LegacyRuntimeConfig.from_env()
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    cmd = _build_boltz_predict_cmd(
        input_path,
        output_dir,
        use_msa_server=False,
        diffusion_samples=diffusion_samples,
        recycling_steps=recycling_steps,
        output_format=output_format,
        config=cfg,
    )
    return runner(cmd, None, cfg.child_env())


def run_boltz_msa_server(
    input_path: Path | str,
    output_dir: Path | str,
    *,
    diffusion_samples: int = 5,
    recycling_steps: int = 10,
    output_format: str = "pdb",
    config: LegacyRuntimeConfig | None = None,
    runner: CommandRunner = default_command_runner,
) -> CommandResult:
    """Equivalent to workflows/Boltz/05_run_boltz_with_msa_server.sh."""
    cfg = config or LegacyRuntimeConfig.from_env()
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    cmd = _build_boltz_predict_cmd(
        input_path,
        output_dir,
        use_msa_server=True,
        diffusion_samples=diffusion_samples,
        recycling_steps=recycling_steps,
        output_format=output_format,
        config=cfg,
    )
    return runner(cmd, None, cfg.child_env())


def _has_nonempty_predictions_dir(root: Path) -> Path | None:
    if not root.exists():
        return None
    for candidate in root.rglob("predictions"):
        if candidate.is_dir() and any(candidate.iterdir()):
            return candidate
    return None


def run_boltz_local_msa_batch(
    input_parent_dir: Path | str,
    output_parent_dir: Path | str,
    *,
    diffusion_samples: int = 5,
    recycling_steps: int = 10,
    output_format: str = "pdb",
    config: LegacyRuntimeConfig | None = None,
    runner: CommandRunner = default_command_runner,
) -> list[tuple[str, CommandResult | None]]:
    """Equivalent to workflows/Boltz/05b_run_boltz_with_local_msa_array.sh."""
    cfg = config or LegacyRuntimeConfig.from_env()
    in_parent = Path(input_parent_dir)
    out_parent = Path(output_parent_dir)
    results: list[tuple[str, CommandResult | None]] = []
    for subdir in sorted(p for p in in_parent.iterdir() if p.is_dir()):
        out_path = out_parent / subdir.name
        if _has_nonempty_predictions_dir(out_path) is not None:
            results.append((subdir.name, None))
            continue
        res = run_boltz_local_msa(
            subdir,
            out_path,
            diffusion_samples=diffusion_samples,
            recycling_steps=recycling_steps,
            output_format=output_format,
            config=cfg,
            runner=runner,
        )
        results.append((subdir.name, res))
    return results
