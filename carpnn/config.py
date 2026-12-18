"""Deployment configuration, read-only official default filters, and per-task config isolation.

Satisfies Requirements #4, #5, #12 and the Task Configuration Isolation & Archiving specification.
"""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, field
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
from typing import Any, Mapping

from .metrics import inspect_filter_schema, validate_post_filter_thresholds


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FILTER_RELPATH = Path("filters") / "Boltz1_default_filters.json"
SENSITIVE_KEY_FRAGMENTS = ("key", "secret", "token", "password", "passwd", "credential", "auth")
STANDARD_AMINO_ACIDS = set("ACDEFGHIKLMNPQRSTVWY")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def current_git_version(repo_root: Path = REPO_ROOT) -> dict[str, Any]:
    info: dict[str, Any] = {"commit": None, "branch": None, "dirty": None}
    try:
        info["commit"] = subprocess.check_output(
            ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        info["branch"] = subprocess.check_output(
            ["git", "-C", str(repo_root), "rev-parse", "--abbrev-ref", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        status = subprocess.check_output(
            ["git", "-C", str(repo_root), "status", "--porcelain"],
            stderr=subprocess.DEVNULL,
            text=True,
        )
        info["dirty"] = bool(status.strip())
    except Exception:
        pass
    return info


def sanitize_for_archive(obj: Any) -> Any:
    """Recursively redact sensitive keys before writing any task archive or log."""
    if isinstance(obj, Mapping):
        clean: dict[str, Any] = {}
        for k, v in obj.items():
            k_lower = str(k).lower()
            if any(frag in k_lower for frag in SENSITIVE_KEY_FRAGMENTS):
                if isinstance(v, bool) and (k_lower.endswith("_enabled") or k_lower.endswith("_configured")):
                    clean[str(k)] = v
                else:
                    clean[str(k)] = "<REDACTED>" if v else None
            else:
                clean[str(k)] = sanitize_for_archive(v)
        return clean
    if isinstance(obj, (list, tuple)):
        return [sanitize_for_archive(item) for item in obj]
    if isinstance(obj, Path):
        return str(obj)
    return obj


def _read_secret_from_env_or_file(
    env: Mapping[str, str],
    env_var: str,
    file_env_var: str,
    config_file_path: str | None = None,
) -> str | None:
    direct = env.get(env_var)
    if direct:
        return direct.strip()
    path_str = env.get(file_env_var) or config_file_path
    if path_str:
        p = Path(path_str)
        if p.is_file():
            return p.read_text(encoding="utf-8").strip()
    return None


@dataclass
class ToolPaths:
    carpnn_python: str
    ligandmpnn_dir: str
    ligandmpnn_python: str
    solublempnn_checkpoint: str
    boltz_path: str
    boltz_cache: str
    af2_python: str
    rosetta_python: str
    af2_params_dir: str
    dalphaball_path: str
    dssp_path: str

    @classmethod
    def resolve(
        cls,
        repo_root: Path,
        raw_tools: Mapping[str, Any] | None = None,
        env: Mapping[str, str] | None = None,
    ) -> ToolPaths:
        source = os.environ if env is None else env
        cfg = raw_tools or {}
        install_root = repo_root.parent

        def _pick(cfg_key: str, env_key: str, fallback: Path | str) -> str:
            val = source.get(env_key) or cfg.get(cfg_key)
            if val:
                return str(val)
            return str(fallback)

        venv_py = repo_root / ".venv" / "bin" / "python"
        carpnn_py = _pick("carpnn_python", "CARPNN_PYTHON", venv_py if venv_py.exists() else sys.executable)
        ligandmpnn_dir = _pick("ligandmpnn_dir", "LIGANDMPNN_DIR", install_root / "LigandMPNN")
        ligandmpnn_py = _pick(
            "ligandmpnn_python", "LIGANDMPNN_PYTHON", Path(ligandmpnn_dir) / ".venv" / "bin" / "python"
        )
        solublempnn_dir = source.get("SOLUBLEMPNN_DIR") or str(install_root / "SolubleMPNN")
        checkpoint = _pick(
            "solublempnn_checkpoint", "CHECKPOINT_PATH", Path(solublempnn_dir) / "solublempnn_v_48_020.pt"
        )
        boltz_dir = source.get("BOLTZ_DIR") or str(install_root / "Boltz-2")
        boltz_path = _pick("boltz_path", "BOLTZ_PATH", Path(boltz_dir) / ".venv" / "bin" / "boltz")
        boltz_cache = _pick("boltz_cache", "BOLTZ_CACHE", Path(boltz_dir) / ".boltz-cache")
        local = repo_root / ".local"
        worker_python = local / "worker-venv" / "bin" / "python"
        af2_python = _pick("af2_python", "CARPNN_AF2_PYTHON", worker_python)
        rosetta_python = _pick("rosetta_python", "CARPNN_ROSETTA_PYTHON", worker_python)
        af2_params_dir = _pick("af2_params_dir", "CARPNN_AF2_PARAMS_DIR", local / "params")
        dalphaball_path = _pick(
            "dalphaball_path", "CARPNN_DALPHABALL_PATH", local / "bin" / "DAlphaBall.gcc"
        )
        dssp_path = _pick("dssp_path", "CARPNN_DSSP_PATH", local / "bin" / "dssp")

        return cls(
            carpnn_python=carpnn_py,
            ligandmpnn_dir=ligandmpnn_dir,
            ligandmpnn_python=ligandmpnn_py,
            solublempnn_checkpoint=checkpoint,
            boltz_path=boltz_path,
            boltz_cache=boltz_cache,
            af2_python=af2_python,
            rosetta_python=rosetta_python,
            af2_params_dir=af2_params_dir,
            dalphaball_path=dalphaball_path,
            dssp_path=dssp_path,
        )


@dataclass
class DeploymentConfig:
    repo_root: Path
    config_source: Path | None
    output_dir: Path
    host: str = "127.0.0.1"
    port: int = 8210
    gpu_id: str | None = None
    max_concurrent_jobs: int = 1
    default_filters_path: Path = field(default_factory=lambda: REPO_ROOT / DEFAULT_FILTER_RELPATH)
    msa_server_url: str = "https://api.colabfold.com"
    msa_egress_policy: str = "target_only"
    msa_timeout_seconds: int = 600
    tools: ToolPaths = field(init=False)
    # Secrets loaded from env or external secret file only; never written to archives or Git.
    api_key: str | None = field(default=None, repr=False)
    msa_server_username: str | None = field(default=None, repr=False)
    msa_server_password: str | None = field(default=None, repr=False)
    msa_api_key: str | None = field(default=None, repr=False)
    _raw_tools: Mapping[str, Any] = field(default_factory=dict, repr=False)
    _env: Mapping[str, str] | None = field(default=None, repr=False)

    def __post_init__(self):
        self.tools = ToolPaths.resolve(self.repo_root, self._raw_tools, self._env)

    @classmethod
    def load(
        cls,
        config_path: Path | str | None = None,
        *,
        repo_root: Path | str | None = None,
        env: Mapping[str, str] | None = None,
    ) -> DeploymentConfig:
        source_env = os.environ if env is None else env
        root = Path(repo_root or source_env.get("CARPNN_DIR") or REPO_ROOT).resolve()

        chosen: Path | None = None
        if config_path is not None:
            chosen = Path(config_path)
            if not chosen.is_file():
                raise FileNotFoundError(f"Deployment config not found: {chosen}")
        elif source_env.get("CARPNN_CONFIG_PATH"):
            chosen = Path(source_env["CARPNN_CONFIG_PATH"])
            if not chosen.is_file():
                raise FileNotFoundError(f"CARPNN_CONFIG_PATH does not exist: {chosen}")
        elif (root / "config" / "local.json").is_file():
            chosen = root / "config" / "local.json"
        elif (root / "config" / "local.example.json").is_file():
            chosen = root / "config" / "local.example.json"

        raw: dict[str, Any] = {}
        if chosen is not None:
            raw = json.loads(chosen.read_text(encoding="utf-8"))

        raw_output = source_env.get("CARPNN_OUTPUT_DIR") or raw.get("output_dir") or "./outputs"
        output_path = Path(raw_output)
        if not output_path.is_absolute():
            output_path = (root / output_path).resolve()

        raw_filters = source_env.get("CARPNN_DEFAULT_FILTERS") or raw.get("default_filters_path") or str(DEFAULT_FILTER_RELPATH)
        filters_path = Path(raw_filters)
        if not filters_path.is_absolute():
            filters_path = (root / filters_path).resolve()

        gpu_id = source_env.get("CARPNN_GPU_ID")
        if gpu_id is None and raw.get("gpu_id") is not None:
            gpu_id = str(raw["gpu_id"])

        api_key = _read_secret_from_env_or_file(
            source_env, "CARPNN_API_KEY", "CARPNN_API_KEY_FILE", raw.get("api_key_file")
        )
        msa_user = _read_secret_from_env_or_file(
            source_env, "BOLTZ_MSA_USERNAME", "BOLTZ_MSA_USERNAME_FILE", raw.get("msa_username_file")
        )
        msa_pass = _read_secret_from_env_or_file(
            source_env, "BOLTZ_MSA_PASSWORD", "BOLTZ_MSA_PASSWORD_FILE", raw.get("msa_password_file")
        )
        msa_key = _read_secret_from_env_or_file(
            source_env, "CARPNN_MSA_API_KEY", "CARPNN_MSA_API_KEY_FILE", raw.get("msa_api_key_file")
        )

        return cls(
            repo_root=root,
            config_source=chosen,
            output_dir=output_path,
            host=str(source_env.get("CARPNN_SERVICE_HOST") or raw.get("host") or "127.0.0.1"),
            port=int(source_env.get("CARPNN_SERVICE_PORT") or raw.get("port") or 8210),
            gpu_id=gpu_id,
            max_concurrent_jobs=int(source_env.get("CARPNN_MAX_CONCURRENT") or raw.get("max_concurrent_jobs") or 1),
            default_filters_path=filters_path,
            msa_server_url=str(source_env.get("CARPNN_MSA_SERVER_URL") or raw.get("msa_server_url") or "https://api.colabfold.com"),
            msa_egress_policy=str(source_env.get("CARPNN_MSA_EGRESS_POLICY") or raw.get("msa_egress_policy") or "target_only"),
            msa_timeout_seconds=int(source_env.get("CARPNN_MSA_TIMEOUT_SECONDS") or raw.get("msa_timeout_seconds") or 600),
            api_key=api_key,
            msa_server_username=msa_user,
            msa_server_password=msa_pass,
            msa_api_key=msa_key,
            _raw_tools=raw.get("tools") or {},
            _env=source_env,
        )

    def to_sanitized_dict(self) -> dict[str, Any]:
        return sanitize_for_archive(
            {
                "repo_root": str(self.repo_root),
                "config_source": str(self.config_source) if self.config_source else None,
                "output_dir": str(self.output_dir),
                "host": self.host,
                "port": self.port,
                "gpu_id": self.gpu_id,
                "max_concurrent_jobs": self.max_concurrent_jobs,
                "default_filters_path": str(self.default_filters_path),
                "msa_server_url": self.msa_server_url,
                "msa_egress_policy": self.msa_egress_policy,
                "msa_timeout_seconds": self.msa_timeout_seconds,
                "api_auth_enabled": bool(self.api_key),
                "msa_auth_configured": bool(self.msa_server_username or self.msa_server_password or self.msa_api_key),
                "tools": asdict(self.tools),
            }
        )


def load_official_default_filters(path: Path | str | None = None) -> tuple[dict[str, Any], str, Path]:
    """Read official default filter JSON strictly read-only and return (data, sha256, resolved_path)."""
    resolved = Path(path) if path is not None else (REPO_ROOT / DEFAULT_FILTER_RELPATH)
    resolved = resolved.resolve()
    digest = sha256_file(resolved)
    data = json.loads(resolved.read_text(encoding="utf-8"))
    return data, digest, resolved


def parse_target_chains(target_chain: str) -> list[str]:
    """Parse single or comma-separated target chain IDs (e.g. 'B' or 'B,C') without duplicates."""
    if not isinstance(target_chain, str):
        raise ValueError(f"Invalid target_chain: {target_chain!r}")
    parts = [part.strip() for part in target_chain.split(",") if part.strip()]
    if not parts:
        raise ValueError(f"Invalid target_chain: {target_chain!r}")
    seen: set[str] = set()
    ordered: list[str] = []
    for cid in parts:
        if len(cid) > 2 or not cid.isalnum():
            raise ValueError(f"Invalid target_chain: {target_chain!r}")
        if cid not in seen:
            seen.add(cid)
            ordered.append(cid)
    return ordered


@dataclass
class JobParameters:
    """Task-level parameters opened in Phase 2 (Requirements #4 and #5)."""

    parental_name: str = "parental"
    target_name: str = "target"
    design_chain: str = "A"
    target_chain: str = "B"
    target_sequence: str | None = None
    binder_sequence: str | None = None
    interface_designs: int = 5
    non_interface_designs: int = 5
    all_designs: int = 0
    interface_cutoff: float = 4.0
    temperature: float = 0.4
    seed: int = 1
    min_hamming_distance: int = 0
    keep_parental: bool = True
    threshold_overrides: dict[str, Any] = field(default_factory=dict)
    boltz_diffusion_samples: int = 5
    boltz_recycling_steps: int = 10
    rosetta_relax: bool = False
    max_net_charge: float | None = None
    min_ipsae: float | None = None

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> JobParameters:
        allowed_fields = set(cls.__dataclass_fields__.keys())
        unknown = set(raw.keys()) - allowed_fields
        if unknown:
            raise ValueError(f"Unknown job parameter(s): {sorted(unknown)}")
        copied = {k: copy.deepcopy(v) for k, v in raw.items()}
        if copied.get("min_hamming_distance") is None:
            copied["min_hamming_distance"] = 0
        params = cls(**copied)
        params.validate()
        return params

    def validate(self) -> None:
        if not self.parental_name or not isinstance(self.parental_name, str):
            raise ValueError("parental_name must be a non-empty string")
        if not self.target_name or not isinstance(self.target_name, str):
            raise ValueError("target_name must be a non-empty string")
        if not self.design_chain or len(self.design_chain) > 2 or not self.design_chain.isalnum():
            raise ValueError(f"Invalid design_chain: {self.design_chain!r}")
        target_chains = parse_target_chains(self.target_chain)
        self.target_chain = ",".join(target_chains)
        if self.design_chain in target_chains:
            raise ValueError("design_chain and target_chain must differ")
        if self.target_sequence is not None:
            if not isinstance(self.target_sequence, str):
                raise ValueError("target_sequence must be a string or null")
            cleaned_seq = re.sub(r"\s+", "", self.target_sequence).upper()
            if not cleaned_seq:
                raise ValueError("target_sequence must not be empty")
            invalid_chars = sorted(set(cleaned_seq) - STANDARD_AMINO_ACIDS)
            if invalid_chars:
                raise ValueError(f"target_sequence contains non-standard amino acid(s): {''.join(invalid_chars)}")
            self.target_sequence = cleaned_seq
        if self.binder_sequence is not None:
            if not isinstance(self.binder_sequence, str):
                raise ValueError("binder_sequence must be a string or null")
            cleaned_binder = re.sub(r"\s+", "", self.binder_sequence).upper()
            if not cleaned_binder:
                raise ValueError("binder_sequence must not be empty")
            invalid_chars = sorted(set(cleaned_binder) - STANDARD_AMINO_ACIDS)
            if invalid_chars:
                raise ValueError(f"binder_sequence contains non-standard amino acid(s): {''.join(invalid_chars)}")
            self.binder_sequence = cleaned_binder
        for field_name in ("interface_designs", "non_interface_designs", "all_designs"):
            val = getattr(self, field_name)
            if isinstance(val, bool) or not isinstance(val, int) or val < 0:
                raise ValueError(f"{field_name} must be a non-negative integer, got {val!r}")
        if (self.interface_designs + self.non_interface_designs + self.all_designs) <= 0:
            raise ValueError("At least one of interface_designs, non_interface_designs, or all_designs must be > 0")
        if self.interface_cutoff <= 0:
            raise ValueError("interface_cutoff must be > 0")
        if self.temperature <= 0:
            raise ValueError("temperature must be > 0")
        if self.min_hamming_distance is None:
            self.min_hamming_distance = 0
        if isinstance(self.min_hamming_distance, bool) or not isinstance(self.min_hamming_distance, int) or self.min_hamming_distance < 0:
            raise ValueError("min_hamming_distance must be a non-negative integer")
        samples = self.boltz_diffusion_samples
        if isinstance(samples, bool) or not isinstance(samples, int) or not 1 <= samples <= 5:
            raise ValueError("boltz_diffusion_samples must be an integer between 1 and 5")
        if self.boltz_recycling_steps < 1:
            raise ValueError("boltz_recycling_steps must be >= 1")
        validate_post_filter_thresholds(min_ipsae=self.min_ipsae, max_net_charge=self.max_net_charge)
        if not isinstance(self.threshold_overrides, Mapping):
            raise ValueError("threshold_overrides must be an object/mapping")


def build_effective_filters(
    official_defaults: Mapping[str, Any],
    threshold_overrides: Mapping[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build an isolated per-task filter dict from official defaults + user overrides (Req #4, #5).

    Rules:
    - Official default JSON is never modified; we deep-copy in memory.
    - Missing override fields never shrink the official default enabled scope.
    - Only official default-enabled metric categories can be overridden.
    - When a user explicitly supplies a threshold for metric M, that threshold is
      applied uniformly to all 5 Boltz2 outputs (1_M..5_M) AND Average_M.
    """
    schema = inspect_filter_schema(official_defaults)
    allowed_categories = set(schema["enabled_categories"])
    effective = copy.deepcopy(dict(official_defaults))
    overrides = threshold_overrides or {}

    applied_overrides: dict[str, Any] = {}
    for metric, raw_val in overrides.items():
        if metric not in allowed_categories:
            raise ValueError(
                f"Threshold override {metric!r} is not in the official default-enabled metrics: "
                f"{sorted(allowed_categories)}"
            )
        if metric == "InterfaceAAs":
            if not isinstance(raw_val, Mapping) or not raw_val:
                raise ValueError("InterfaceAAs override must be a non-empty mapping of {AA: threshold}")
            applied_aa: dict[str, float] = {}
            for aa, aa_thresh in raw_val.items():
                if aa not in STANDARD_AMINO_ACIDS:
                    raise ValueError(f"Unknown amino acid {aa!r} in InterfaceAAs override")
                if aa_thresh is None or isinstance(aa_thresh, bool) or not math.isfinite(float(aa_thresh)):
                    raise ValueError(f"InterfaceAAs threshold for {aa!r} must be a finite number (cannot be null)")
                num = float(aa_thresh)
                for prefix in ("Average", "1", "2", "3", "4", "5"):
                    key = f"{prefix}_InterfaceAAs"
                    if key in effective and aa in effective[key]:
                        effective[key][aa]["threshold"] = num
                applied_aa[aa] = num
            applied_overrides["InterfaceAAs"] = applied_aa
        else:
            if raw_val is None or isinstance(raw_val, bool) or not math.isfinite(float(raw_val)):
                raise ValueError(
                    f"Threshold override for {metric!r} must be a finite number; omitting a metric keeps official defaults."
                )
            num = float(raw_val)
            for prefix in ("Average", "1", "2", "3", "4", "5"):
                key = f"{prefix}_{metric}"
                if key in effective:
                    effective[key]["threshold"] = num
            applied_overrides[metric] = num

    effective_schema = inspect_filter_schema(effective)
    audit = {
        "official_enabled_categories": schema["enabled_categories"],
        "official_enabled_top_level_count": len(schema["enabled_top_level_keys"]),
        "applied_overrides": applied_overrides,
        "effective_enabled_categories": effective_schema["enabled_categories"],
        "effective_enabled_top_level_count": len(effective_schema["enabled_top_level_keys"]),
        "override_semantics": "explicit_user_threshold_applied_to_all_5_boltz_outputs_and_average",
    }
    return effective, audit


def create_effective_task_config(
    params: JobParameters,
    deployment: DeploymentConfig,
    *,
    job_id: str,
) -> dict[str, Any]:
    """Produce a fully isolated, version-stamped, credential-free effective config for a task."""
    params.validate()
    official_defaults, filter_sha256, filter_path = load_official_default_filters(deployment.default_filters_path)
    effective_filters, override_audit = build_effective_filters(official_defaults, params.threshold_overrides)
    enabled_keys = inspect_filter_schema(effective_filters)["enabled_top_level_keys"]
    prefixes = (key.partition("_")[0] for key in enabled_keys)
    required_samples = max((int(p) for p in prefixes if p.isdecimal()), default=1)
    if params.boltz_diffusion_samples < required_samples:
        raise ValueError(
            f"boltz_diffusion_samples={params.boltz_diffusion_samples} is incompatible with "
            f"the active filters, which require at least {required_samples} diffusion samples"
        )
    git_info = current_git_version(deployment.repo_root)

    return sanitize_for_archive(
        {
            "job_id": job_id,
            "version": git_info,
            "official_filter_source": {
                "path": str(filter_path),
                "sha256": filter_sha256,
                "read_only": True,
            },
            "job_parameters": asdict(params),
            "filter_override_audit": override_audit,
            "effective_filters": effective_filters,
            "deployment": deployment.to_sanitized_dict(),
        }
    )


def archive_task_config(job_dir: Path | str, effective_config: Mapping[str, Any]) -> Path:
    """Persist sanitized per-task effective config atomically inside the job directory."""
    target_dir = Path(job_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    archive_path = target_dir / "effective_config.json"
    tmp_path = target_dir / ".effective_config.json.tmp"
    clean = sanitize_for_archive(effective_config)
    tmp_path.write_text(json.dumps(clean, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp_path, archive_path)
    return archive_path
