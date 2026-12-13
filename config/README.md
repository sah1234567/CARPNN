# Local files and version control

`local.example.json` shows a placeholder output directory. This branch only
defines the repository layout. No application reads this file automatically.

Keep machine-specific settings in `config/local.json` and private files in
`.local/`, `outputs/`, `runs/`, `logs/`, or `artifacts/` at the repository root.
Only this README and the example are tracked in `config/`. Never put credentials
or real deployment paths in the example.

Git ignore rules cover untracked files. They cannot protect edits to files
already tracked by Git, including the sample logs under `examples/`. Review
the staged file list before committing. Ignore rules do not restrict who can
read files on disk.
