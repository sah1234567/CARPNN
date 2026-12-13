#!/usr/bin/env python3
"""AlphaFold2 single-sequence monomer folding worker powered by ColabDesign + local AF2 weights.

Invoked by `carpnn.monomer` using the BindCraft Python environment (which already
contains JAX, ColabDesign, and AlphaFold2 weights) without modifying BindCraft.
Produces one monomer PDB per FASTA record (chain A) and an upstream-compatible
`AF2_score.csv` with `lDDT` on the 0-100 scale matching `Boltz1_default_filters.json`.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import re
import time


def parse_fasta(path: Path) -> list[tuple[str, str]]:
    records: list[tuple[str, str]] = []
    name: str | None = None
    seq_parts: list[str] = []
    with open(path, "r", encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line:
                continue
            if line.startswith(">"):
                if name is not None:
                    records.append((name, "".join(seq_parts)))
                name = line[1:].split()[0]
                seq_parts = []
            else:
                seq_parts.append(line)
        if name is not None:
            records.append((name, "".join(seq_parts)))
    return records


def main() -> int:
    parser = argparse.ArgumentParser(description="Fold binder monomer sequences with AF2 single-sequence mode.")
    parser.add_argument("--fasta", required=True, help="Input FASTA file containing monomer sequences.")
    parser.add_argument("--out_dir", required=True, help="Output directory for monomer PDBs and AF2_score.csv.")
    parser.add_argument("--af_params_dir", required=True, help="Directory containing AlphaFold2 params_*.npz files.")
    parser.add_argument("--model_num", type=int, default=3, help="0-based AF2 model index (3 = model_4, default: 3).")
    parser.add_argument("--num_recycles", type=int, default=10, help="Number of AF2 recycles (default: 10).")
    args = parser.parse_args()

    from colabdesign import clear_mem, mk_afdesign_model

    fasta_path = Path(args.fasta)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    records = parse_fasta(fasta_path)
    if not records:
        raise ValueError(f"No sequences found in FASTA: {fasta_path}")

    # Group by sequence length so JAX compiles only once per distinct binder length.
    by_length: dict[int, list[tuple[int, str, str]]] = {}
    for idx, (name, seq) in enumerate(records):
        clean_seq = re.sub(r"[^A-Z]", "", seq.upper())
        by_length.setdefault(len(clean_seq), []).append((idx, name, clean_seq))

    rows: list[dict[str, object]] = []
    model_tag = f"model_{args.model_num + 1}"

    for length, items in sorted(by_length.items()):
        clear_mem()
        af_model = mk_afdesign_model(
            protocol="hallucination",
            use_templates=False,
            initial_guess=False,
            use_initial_atom_pos=False,
            num_recycles=args.num_recycles,
            data_dir=args.af_params_dir,
            use_multimer=False,
        )
        af_model.prep_inputs(length=length)

        for orig_idx, name, seq in items:
            t0 = time.time()
            af_model.set_seq(seq)
            af_model.predict(models=[args.model_num], num_recycles=args.num_recycles, verbose=False)
            pdb_stem = f"{name}_{model_tag}.0_r{args.num_recycles}_af2"
            pdb_path = out_dir / f"{pdb_stem}.pdb"
            af_model.save_pdb(str(pdb_path))
            elapsed = round(time.time() - t0, 3)

            log = af_model.aux["log"]
            raw_plddt = float(log["plddt"])
            # ColabDesign reports pLDDT in [0, 1]; convert to [0, 100] matching Boltz1_default_filters.json (>= 80).
            lddt_100 = round(raw_plddt * 100.0 if raw_plddt <= 1.0 else raw_plddt, 3)
            ptm = round(float(log.get("ptm", 0.0)), 4)
            pae = round(float(log.get("pae", 0.0)), 4)

            rows.append(
                {
                    "ID": orig_idx,
                    "Name": name,
                    "Sequence": seq,
                    "Model/Tag": model_tag,
                    "Output_PDB": pdb_stem,
                    "lDDT": lddt_100,
                    "Time": elapsed,
                    "Binder_pTM": ptm,
                    "Binder_pAE": pae,
                    "monomer_pdb": str(pdb_path.resolve()),
                }
            )

    rows.sort(key=lambda r: int(r["ID"]))
    score_csv = out_dir / "AF2_score.csv"
    fieldnames = [
        "ID", "Name", "Sequence", "Model/Tag", "Output_PDB",
        "lDDT", "Time", "Binder_pTM", "Binder_pAE", "monomer_pdb",
    ]
    with open(score_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Completed AF2 monomer prediction for {len(rows)} sequence(s) -> {score_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
