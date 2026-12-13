"""Unified CLI entrypoint for CARPNN Python-migrated workflows."""

from __future__ import annotations

import argparse
from pathlib import Path

from .legacy import alphafold, boltz, mpnn, pipeline, scoring
from .legacy.runtime import LegacyRuntimeConfig


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="carpnn", description="CARPNN unified Python workflow CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_swap = sub.add_parser("swap-chains", help="Swap chains A/B in a PDB file")
    p_swap.add_argument("input_pdb")
    p_swap.add_argument("output_pdb")
    p_swap.add_argument("--chain-a", default="B")
    p_swap.add_argument("--chain-b", default="A")
    p_swap.add_argument("--renumber", action="store_true")

    p_iface = sub.add_parser("interface-residues", help="Identify binder interface residues")
    p_iface.add_argument("pdb_file")
    p_iface.add_argument("--binder-chain", default="A")
    p_iface.add_argument("--target-chain", default="B")
    p_iface.add_argument("--cutoff", type=float, default=4.0)
    p_iface.add_argument("--invert", action="store_true")
    p_iface.add_argument("--output-json", default=None)

    p_mpnn = sub.add_parser("soluble-mpnn", help="Run SolubleMPNN mutagenesis")
    p_mpnn.add_argument("mode", choices=mpnn.VALID_MPNN_MODES)
    p_mpnn.add_argument("input_pdb")
    p_mpnn.add_argument("interface_residues")
    p_mpnn.add_argument("suffix_name")
    p_mpnn.add_argument("output_dir")
    p_mpnn.add_argument("--binder-chain", default="A")
    p_mpnn.add_argument("--target-chain", default="B")
    p_mpnn.add_argument("--batch-size", type=int, default=5)
    p_mpnn.add_argument("--num-batch", type=int, default=1)
    p_mpnn.add_argument("--temperature", type=float, default=0.4)

    p_0205 = sub.add_parser("boltz-02-05", help="Run Boltz steps 02-05")
    p_0205.add_argument("input_csv")
    p_0205.add_argument("master_output_dir")
    p_0205.add_argument("n_chunks", type=int)
    p_0205.add_argument("--mode", choices=("pair", "monomer", "multimer"), default="pair")

    p_0608 = sub.add_parser("boltz-06-08", help="Run Boltz scoring steps 06-08")
    p_0608.add_argument("prediction_dir")
    p_0608.add_argument("--multimer-only", action="store_true")
    p_0608.add_argument("--binder-chain", default="A")
    p_0608.add_argument("--relax", action="store_true")

    p_agg = sub.add_parser("aggregate", help="Run step 10 Boltz output aggregation")
    p_agg.add_argument("prediction_dir")
    p_agg.add_argument("output_dir")

    p_rmsd = sub.add_parser("rmsd", help="Run step 09 RMSD calculation")
    p_rmsd.add_argument("input_csv")
    p_rmsd.add_argument("output_csv")
    p_rmsd.add_argument("--binder-chain", default="A")
    p_rmsd.add_argument("--target-chain", default="B")

    p_af2 = sub.add_parser("af2-monomer-batch", help="Run legacy AF2 monomer folding batch")
    p_af2.add_argument("input_fasta_dir")
    p_af2.add_argument("output_dir")

    p_lead = sub.add_parser("lead-optimization-legacy", help="Run Phase 1 legacy lead_optimization pipeline")
    p_lead.add_argument("input_pdb")
    p_lead.add_argument("work_dir")
    p_lead.add_argument("--name-prefix", default="BCMA")
    p_lead.add_argument("--target-name", default="BCMA")
    p_lead.add_argument("--swap-chains", action="store_true")
    p_lead.add_argument("--run-monomer", action="store_true")
    p_lead.add_argument("--n-chunks", type=int, default=3)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    cfg = LegacyRuntimeConfig.from_env()

    if args.command == "swap-chains":
        mpnn.swap_chains(
            args.input_pdb,
            args.output_pdb,
            chain_a=args.chain_a,
            chain_b=args.chain_b,
            renumber=args.renumber,
            config=cfg,
        )
    elif args.command == "interface-residues":
        mpnn.extract_interface_residues(
            args.pdb_file,
            binder_chain=args.binder_chain,
            target_chain=args.target_chain,
            cutoff=args.cutoff,
            invert=args.invert,
            output_json=args.output_json,
            config=cfg,
        )
    elif args.command == "soluble-mpnn":
        mpnn.run_soluble_mpnn(
            args.mode,
            args.input_pdb,
            args.interface_residues,
            args.suffix_name,
            args.output_dir,
            binder_chain=args.binder_chain,
            target_chain=args.target_chain,
            batch_size=args.batch_size,
            num_batch=args.num_batch,
            temperature=args.temperature,
            config=cfg,
        )
    elif args.command == "boltz-02-05":
        pipeline.run_boltz_step_02_05(
            args.input_csv,
            args.master_output_dir,
            args.n_chunks,
            mode=args.mode,
            config=cfg,
        )
    elif args.command == "boltz-06-08":
        pipeline.run_boltz_step_06_08(
            args.prediction_dir,
            multimer_only=args.multimer_only,
            binder_chain=args.binder_chain,
            no_relax=not args.relax,
            config=cfg,
        )
    elif args.command == "aggregate":
        scoring.aggregate_boltz_outputs(args.prediction_dir, args.output_dir, config=cfg)
    elif args.command == "rmsd":
        scoring.run_rmsd(
            args.input_csv,
            args.output_csv,
            binder_chain=args.binder_chain,
            target_chain=args.target_chain,
            config=cfg,
        )
    elif args.command == "af2-monomer-batch":
        alphafold.run_alphafold_monomer_batch(args.input_fasta_dir, args.output_dir, config=cfg)
    elif args.command == "lead-optimization-legacy":
        pipeline.run_lead_optimization_pipeline(
            args.input_pdb,
            work_dir=Path(args.work_dir),
            name_prefix=args.name_prefix,
            target_name=args.target_name,
            swap_input_chains=args.swap_chains,
            run_monomer=args.run_monomer,
            n_chunks=args.n_chunks,
            config=cfg,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
