# Local deployment configuration and version control

`config/local.example.json` contains placeholder settings with relative paths only.
At runtime, `carpnn.config.DeploymentConfig.load()` looks for:

1. `CARPNN_CONFIG_PATH` environment variable (if set)
2. `config/local.json` at the repository root (gitignored)
3. `config/local.example.json` as fallback defaults

Keep machine-specific paths (such as `/mnt/data5t/...` output directories and local tool paths)
in `config/local.json`. Never commit `config/local.json`, credentials, `.env`, logs, or job
outputs. Provide API keys or external MSA credentials exclusively via environment variables
(`CARPNN_API_KEY`, `BOLTZ_MSA_USERNAME`, `BOLTZ_MSA_PASSWORD`, `CARPNN_MSA_API_KEY`) or
external secret files outside Git (`CARPNN_API_KEY_FILE`, etc.).

Official filter JSON files under `filters/` remain strictly read-only. Each task archives its
own sanitized `effective_config.json` inside `<output_dir>/<job_id>/` without credentials.

## Private worker resources

CARPNN owns its worker environment, weights and helper binaries under the ignored
`.local/` directory. The service and worker environments are separate. Both workers
use the same CARPNN-owned interpreter by default and can be overridden independently.

| `tools` field | Environment override | Default relative to the CARPNN root |
| --- | --- | --- |
| `af2_python` | `CARPNN_AF2_PYTHON` | `.local/worker-venv/bin/python` |
| `rosetta_python` | `CARPNN_ROSETTA_PYTHON` | `.local/worker-venv/bin/python` |
| `af2_params_dir` | `CARPNN_AF2_PARAMS_DIR` | `.local/params` |
| `dalphaball_path` | `CARPNN_DALPHABALL_PATH` | `.local/bin/DAlphaBall.gcc` |
| `dssp_path` | `CARPNN_DSSP_PATH` | `.local/bin/dssp` |

Environment overrides take precedence over `tools` in the deployment JSON.
The old `bindcraft_dir` and `bindcraft_python` settings and unprefixed binary
environment variables are ignored. Check existing explicit overrides for shared
paths before switching deployments. Private resources are provisioned separately
and there is no fallback to a sibling installation.
