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
