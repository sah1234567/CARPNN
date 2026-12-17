"""Runtime path and subprocess resolution mirroring upstream workflow_configs.sh and local_env.sh."""

from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time
from typing import Callable, Mapping, Sequence


REPO_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class CommandResult:
    args: tuple[str, ...]
    returncode: int
    stdout: str = ""
    stderr: str = ""


CommandRunner = Callable[[Sequence[str], Path | None, Mapping[str, str] | None], CommandResult]


class JobCancelledError(RuntimeError):
    """The caller requested cancellation of this job."""


def _stop_command(proc: subprocess.Popen[str]) -> None:
    if os.name == "nt":
        if proc.poll() is None:
            try:
                subprocess.run(
                    ["taskkill.exe", "/PID", str(proc.pid), "/T", "/F"],
                    capture_output=True, timeout=5, check=False,
                )
            except (OSError, subprocess.TimeoutExpired):
                pass
            if proc.poll() is None:
                proc.kill()
        return

    # The group leader can exit before its children. Check the whole private group.
    try:
        # Even SIGKILL is asynchronous. Allow descendants to release their resources.
        for sig, timeout in ((signal.SIGTERM, 3.0), (signal.SIGKILL, 1.0)):
            os.killpg(proc.pid, sig)
            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline:
                proc.poll()
                os.killpg(proc.pid, 0)
                time.sleep(0.05)
    except ProcessLookupError:
        pass


def default_command_runner(
    cmd: Sequence[str],
    cwd: Path | None = None,
    env: Mapping[str, str] | None = None,
    *,
    cancel_event: threading.Event | None = None,
    timeout_seconds: float | None = None,
) -> CommandResult:
    if timeout_seconds is not None and timeout_seconds <= 0:
        raise ValueError(f"timeout_seconds must be positive, got {timeout_seconds!r}")
    merged_env = os.environ.copy()
    if env:
        merged_env.update(env)
    if cancel_event is not None or timeout_seconds is not None:
        if cancel_event is not None and cancel_event.is_set():
            raise JobCancelledError("Job cancelled before starting external command")
        deadline = time.monotonic() + timeout_seconds if timeout_seconds is not None else None
        with subprocess.Popen(
            list(cmd), cwd=cwd, env=merged_env, text=True,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=os.name == "posix",
        ) as proc:
            while True:
                if cancel_event is not None and cancel_event.is_set():
                    _stop_command(proc)
                    raise JobCancelledError("Job cancelled during external command")
                wait_slice = 0.25
                if deadline is not None:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        _stop_command(proc)
                        try:
                            stdout, stderr = proc.communicate(timeout=1.0)
                        except (OSError, subprocess.TimeoutExpired):
                            stdout, stderr = "", ""
                        raise subprocess.TimeoutExpired(
                            cmd=list(cmd), timeout=timeout_seconds, output=stdout, stderr=stderr
                        )
                    wait_slice = min(wait_slice, remaining)
                try:
                    stdout, stderr = proc.communicate(timeout=wait_slice)
                except subprocess.TimeoutExpired:
                    continue
                if proc.returncode:
                    raise subprocess.CalledProcessError(proc.returncode, proc.args, stdout, stderr)
                return CommandResult(tuple(map(str, cmd)), proc.returncode, stdout, stderr)

    completed = subprocess.run(
        list(cmd),
        cwd=str(cwd) if cwd is not None else None,
        env=merged_env,
        text=True,
        capture_output=True,
        check=True,
    )
    return CommandResult(
        args=tuple(str(x) for x in cmd),
        returncode=completed.returncode,
        stdout=completed.stdout,
        stderr=completed.stderr,
    )


@dataclass
class LegacyRuntimeConfig:
    """Resolved executables and script locations for Phase 1 equivalent execution."""

    carpnn_dir: Path = field(default_factory=lambda: REPO_ROOT)
    carpnn_python: str = field(default_factory=lambda: sys.executable)
    ligandmpnn_dir: Path | None = None
    ligandmpnn_python: str | None = None
    solublempnn_checkpoint: Path | None = None
    boltz_path: str = "boltz"
    boltz_cache: Path | None = None
    rosetta_python: str | None = None
    dalphaball_path: Path | None = None
    dssp_path: Path | None = None
    rfdaa_af2_python: str | None = None
    rfdaa_af2_py: Path | None = None
    colabfold_sif_path: str = "/data1/lareauc/shared_resources/colabfold_sif/colabfold_1.5.5-cuda12.2.2.sif"
    colabfold_db_folder: str = "/data1/lareauc/shared_resources/colabfold_db"
    gpu_id: str | None = None

    @classmethod
    def from_env(
        cls,
        env: Mapping[str, str] | None = None,
        carpnn_dir: Path | str | None = None,
    ) -> LegacyRuntimeConfig:
        source = os.environ if env is None else env
        root = Path(carpnn_dir or source.get("CARPNN_DIR") or REPO_ROOT).resolve()
        install_root = root.parent

        def _path_or_default(env_key: str, fallback: Path) -> Path:
            val = source.get(env_key)
            return Path(val) if val else fallback

        ligandmpnn_dir = _path_or_default("LIGANDMPNN_DIR", install_root / "LigandMPNN")
        solublempnn_dir = _path_or_default("SOLUBLEMPNN_DIR", install_root / "SolubleMPNN")
        boltz_dir = _path_or_default("BOLTZ_DIR", install_root / "Boltz-2")
        local = root / ".local"

        default_carpnn_py = root / ".venv" / "bin" / "python"
        carpnn_python = source.get("CARPNN_PYTHON") or (
            str(default_carpnn_py) if default_carpnn_py.exists() else sys.executable
        )
        ligandmpnn_python = source.get("LIGANDMPNN_PYTHON") or str(ligandmpnn_dir / ".venv" / "bin" / "python")
        checkpoint = _path_or_default("CHECKPOINT_PATH", solublempnn_dir / "solublempnn_v_48_020.pt")
        boltz_path = source.get("BOLTZ_PATH") or str(boltz_dir / ".venv" / "bin" / "boltz")
        boltz_cache = _path_or_default("BOLTZ_CACHE", boltz_dir / ".boltz-cache")
        rosetta_python = source.get("CARPNN_ROSETTA_PYTHON") or str(local / "worker-venv" / "bin" / "python")
        rfdaa_af2_python = source.get("RFDAA_AF2_PYTHON")
        rfdaa_af2_py = _path_or_default(
            "RFDAA_AF2_PY",
            root / "public" / "heme_binder_diffusion" / "scripts" / "af2" / "af2.py",
        )

        return cls(
            carpnn_dir=root,
            carpnn_python=carpnn_python,
            ligandmpnn_dir=ligandmpnn_dir,
            ligandmpnn_python=ligandmpnn_python,
            solublempnn_checkpoint=checkpoint,
            boltz_path=boltz_path,
            boltz_cache=boltz_cache,
            rosetta_python=rosetta_python,
            dalphaball_path=_path_or_default("CARPNN_DALPHABALL_PATH", local / "bin" / "DAlphaBall.gcc"),
            dssp_path=_path_or_default("CARPNN_DSSP_PATH", local / "bin" / "dssp"),
            rfdaa_af2_python=rfdaa_af2_python,
            rfdaa_af2_py=rfdaa_af2_py,
            colabfold_sif_path=source.get(
                "SIF_PATH",
                "/data1/lareauc/shared_resources/colabfold_sif/colabfold_1.5.5-cuda12.2.2.sif",
            ),
            colabfold_db_folder=source.get(
                "DB_FOLDER",
                "/data1/lareauc/shared_resources/colabfold_db",
            ),
            gpu_id=source.get("CARPNN_GPU_ID"),
        )

    def script_path(self, *parts: str) -> Path:
        return self.carpnn_dir.joinpath(*parts)

    def child_env(self, extra: Mapping[str, str] | None = None) -> dict[str, str]:
        env: dict[str, str] = {
            "CARPNN_DIR": str(self.carpnn_dir),
            "CARPNN_PYTHON": str(self.carpnn_python),
        }
        if self.dalphaball_path is not None:
            env["CARPNN_DALPHABALL_PATH"] = str(self.dalphaball_path)
        if self.dssp_path is not None:
            env["CARPNN_DSSP_PATH"] = str(self.dssp_path)
        if self.boltz_cache is not None:
            env["BOLTZ_CACHE"] = str(self.boltz_cache)
        if self.gpu_id is not None:
            env["CUDA_VISIBLE_DEVICES"] = str(self.gpu_id)
        if extra:
            env.update(extra)
        return env
