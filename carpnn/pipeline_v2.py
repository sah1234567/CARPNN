"""Phase 2 end-to-end CARPNN service pipeline (Reqs #4, #5, #6, #10, #12, #13)."""

from __future__ import annotations

from functools import partial
import io
import json
import math
from pathlib import Path
import re
import shutil
import threading
from typing import Any, Callable, Mapping

from Bio.PDB import PDBParser, PDBIO
from Bio.PDB.Chain import Chain
from Bio.PDB.Model import Model
from Bio.PDB.Polypeptide import is_aa
from Bio.PDB.Residue import Residue
from Bio.PDB.Structure import Structure
import pandas as pd

from . import config, delivery, metrics, monomer, msa
from .legacy import mpnn as legacy_mpnn
from .legacy import scoring as legacy_scoring
from .legacy.runtime import CommandRunner, JobCancelledError, LegacyRuntimeConfig, default_command_runner


ProgressCallback = Callable[[str, int, str], None]

AA_3TO1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLU": "E", "GLN": "Q", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}

MIN_SUBSTRING_MATCH_LEN = 10


def extract_pdb_chain_sequences(pdb_source: Path | str | io.TextIOBase) -> dict[str, str]:
    """Extract standard amino acid sequences per protein chain from model 0 of a PDB file or stream."""
    parser = PDBParser(QUIET=True)
    source = str(pdb_source) if isinstance(pdb_source, (str, Path)) else pdb_source
    structure = parser.get_structure("complex", source)
    models = list(structure.get_models())
    if not models:
        return {}
    chains: dict[str, str] = {}
    for chain in models[0]:
        seq_chars = [
            AA_3TO1[res.get_resname().strip()]
            for res in chain
            if is_aa(res, standard=True) and res.get_resname().strip() in AA_3TO1
        ]
        if seq_chars:
            chains[chain.id] = "".join(seq_chars)
    return chains


def _match_sequence_to_chains(
    chain_seqs: Mapping[str, str],
    cleaned_seq: str,
    *,
    role_label: str,
) -> tuple[list[str], str]:
    exact_matches = [cid for cid, seq in chain_seqs.items() if seq == cleaned_seq]
    if exact_matches:
        return exact_matches, "exact"

    pdb_in_query = [
        cid for cid, seq in chain_seqs.items() if len(seq) >= MIN_SUBSTRING_MATCH_LEN and seq in cleaned_seq
    ]
    query_in_pdb = [
        cid for cid, seq in chain_seqs.items() if len(cleaned_seq) >= MIN_SUBSTRING_MATCH_LEN and cleaned_seq in seq
    ]
    if pdb_in_query and not query_in_pdb:
        return pdb_in_query, f"pdb_subsequence_of_{role_label}"
    if query_in_pdb and not pdb_in_query:
        return query_in_pdb, f"{role_label}_subsequence_of_pdb"
    if pdb_in_query or query_in_pdb:
        return sorted(set(pdb_in_query) | set(query_in_pdb)), "substring_ambiguous"
    return [], "none"


def resolve_chains_for_complex(
    pdb_source: Path | str | io.TextIOBase,
    *,
    design_chain: str | None = None,
    target_chain: str | None = None,
    target_sequence: str | None = None,
    binder_sequence: str | None = None,
) -> tuple[str, str, dict[str, Any]]:
    """Resolve and validate (design_chain, target_chain[,target_chain2...]) for a complex PDB."""
    chain_seqs = extract_pdb_chain_sequences(pdb_source)
    if not chain_seqs:
        raise ValueError("No standard protein chains found in input PDB.")
    chain_lengths = {cid: len(seq) for cid, seq in chain_seqs.items()}

    if binder_sequence is not None:
        if not isinstance(binder_sequence, str):
            raise ValueError("binder_sequence must be a string.")
        cleaned_binder = re.sub(r"\s+", "", binder_sequence).upper()
        if not cleaned_binder:
            raise ValueError("binder_sequence must not be empty.")
        invalid_chars = sorted(set(cleaned_binder) - config.STANDARD_AMINO_ACIDS)
        if invalid_chars:
            raise ValueError(f"binder_sequence contains non-standard amino acid(s): {''.join(invalid_chars)}")

        matched, match_type = _match_sequence_to_chains(chain_seqs, cleaned_binder, role_label="binder")
        if not matched:
            raise ValueError(
                f"binder_sequence (len={len(cleaned_binder)}) did not match any protein chain in PDB "
                f"(available chains: {chain_lengths})."
            )
        if design_chain is not None:
            if design_chain not in chain_seqs:
                raise ValueError(f"Explicit design_chain {design_chain!r} not found in PDB chains {list(chain_seqs)}.")
            if design_chain not in matched:
                raise ValueError(
                    f"Chain swap detected: binder_sequence matched chain(s) {matched}, "
                    f"which conflicts with explicit design_chain {design_chain!r}."
                )
            resolved_design = design_chain
            mode = "verified_with_binder_sequence"
        else:
            if len(matched) > 1:
                raise ValueError(
                    f"binder_sequence ambiguously matched multiple PDB chains {matched}; "
                    "specify design_chain explicitly."
                )
            resolved_design = matched[0]
            mode = "inferred_from_binder_sequence"

        if target_chain is not None:
            resolved_targets = config.parse_target_chains(target_chain)
            missing = [cid for cid in resolved_targets if cid not in chain_seqs]
            if missing:
                raise ValueError(f"Explicit target_chain(s) {missing} not found in PDB chains {list(chain_seqs)}.")
            if resolved_design in resolved_targets:
                raise ValueError(
                    f"Chain swap detected: binder_sequence matched chain {resolved_design!r}, "
                    f"which is included in target_chain {target_chain!r}."
                )
        else:
            resolved_targets = [cid for cid in chain_seqs if cid != resolved_design]
            if not resolved_targets:
                raise ValueError(
                    f"binder_sequence matched the only protein chain {resolved_design!r} in PDB; "
                    "a complex must also contain at least one target chain."
                )

        target_chain_str = ",".join(resolved_targets)
        return resolved_design, target_chain_str, {
            "mode": mode,
            "match_type": match_type,
            "matched_binder_chain": resolved_design,
            "resolved_design_chain": resolved_design,
            "resolved_target_chain": target_chain_str,
            "resolved_target_chains": resolved_targets,
            "pdb_chain_lengths": chain_lengths,
        }

    if target_sequence is None:
        resolved_design = design_chain or "A"
        resolved_targets = config.parse_target_chains(target_chain or "B")
        if resolved_design not in chain_seqs:
            raise ValueError(f"design_chain {resolved_design!r} not found in PDB chains {list(chain_seqs)}")
        missing_targets = [cid for cid in resolved_targets if cid not in chain_seqs]
        if missing_targets:
            raise ValueError(f"target_chain {target_chain!r} not found in PDB chains {list(chain_seqs)}")
        if resolved_design in resolved_targets:
            raise ValueError("design_chain and target_chain must differ.")
        target_chain_str = ",".join(resolved_targets)
        return resolved_design, target_chain_str, {
            "mode": "explicit",
            "match_type": None,
            "resolved_design_chain": resolved_design,
            "resolved_target_chain": target_chain_str,
            "resolved_target_chains": resolved_targets,
            "pdb_chain_lengths": chain_lengths,
        }

    if not isinstance(target_sequence, str):
        raise ValueError("target_sequence must be a string.")
    cleaned_target = re.sub(r"\s+", "", target_sequence).upper()
    if not cleaned_target:
        raise ValueError("target_sequence must not be empty.")
    invalid_chars = sorted(set(cleaned_target) - config.STANDARD_AMINO_ACIDS)
    if invalid_chars:
        raise ValueError(f"target_sequence contains non-standard amino acid(s): {''.join(invalid_chars)}")

    matched, match_type = _match_sequence_to_chains(chain_seqs, cleaned_target, role_label="target")

    if not matched:
        raise ValueError(
            f"target_sequence (len={len(cleaned_target)}) did not match any protein chain in PDB "
            f"(available chains: {chain_lengths})."
        )
    if len(matched) > 1:
        raise ValueError(
            f"target_sequence ambiguously matched multiple PDB chains {matched}; "
            "specify design_chain and target_chain explicitly."
        )

    matched_target = matched[0]
    other_chains = [cid for cid in chain_seqs if cid != matched_target]

    if design_chain is None and target_chain is None:
        if len(other_chains) != 1:
            raise ValueError(
                f"target_sequence matched chain {matched_target!r}, but PDB has {len(other_chains)} other chain(s) "
                f"{other_chains}; specify design_chain explicitly for non-dimer complexes."
            )
        resolved_design, resolved_target = other_chains[0], matched_target
        mode = "inferred_from_target_sequence"
    elif design_chain is None and target_chain is not None:
        if target_chain != matched_target:
            raise ValueError(
                f"Explicit target_chain {target_chain!r} conflicts with target_sequence match {matched_target!r}."
            )
        if len(other_chains) != 1:
            raise ValueError(
                f"target_chain {matched_target!r} verified, but PDB has {len(other_chains)} other chain(s) "
                f"{other_chains}; specify design_chain explicitly."
            )
        resolved_design, resolved_target = other_chains[0], matched_target
        mode = "inferred_design_from_target_sequence"
    elif design_chain is not None and target_chain is None:
        if design_chain not in chain_seqs:
            raise ValueError(f"Explicit design_chain {design_chain!r} not found in PDB chains {list(chain_seqs)}.")
        if design_chain == matched_target:
            raise ValueError(
                f"Chain swap detected: target_sequence matched chain {matched_target!r}, "
                "which was passed as design_chain."
            )
        resolved_design, resolved_target = design_chain, matched_target
        mode = "inferred_target_from_target_sequence"
    else:
        if design_chain not in chain_seqs:
            raise ValueError(f"Explicit design_chain {design_chain!r} not found in PDB chains {list(chain_seqs)}.")
        if design_chain == matched_target:
            raise ValueError(
                f"Chain swap detected: target_sequence matched chain {matched_target!r}, "
                f"which was passed as design_chain (target_chain was {target_chain!r})."
            )
        if target_chain != matched_target:
            raise ValueError(
                f"Explicit target_chain {target_chain!r} does not match target_sequence "
                f"(matched chain {matched_target!r})."
            )
        resolved_design, resolved_target = design_chain, matched_target
        mode = "verified_with_target_sequence"

    return resolved_design, resolved_target, {
        "mode": mode,
        "match_type": match_type,
        "matched_target_chain": matched_target,
        "resolved_design_chain": resolved_design,
        "resolved_target_chain": resolved_target,
        "resolved_target_chains": [resolved_target],
        "pdb_chain_lengths": chain_lengths,
    }


_TARGET_CHAIN_POOL = "BCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"


def prepare_working_complex_pdb(
    input_pdb: Path,
    output_pdb: Path,
    *,
    design_chain: str,
    target_chain: str,
) -> dict[str, Any]:
    """Validate and normalize input complex PDB so binder=chain A and target=chains B[,C,...]."""
    parser = PDBParser(QUIET=True)
    structure = parser.get_structure("parent", str(input_pdb))
    model = structure[0]
    available = [c.id for c in model]
    target_chains = config.parse_target_chains(target_chain)
    if design_chain not in available:
        raise ValueError(f"design_chain {design_chain!r} not found in PDB chains {available}")
    missing_targets = [cid for cid in target_chains if cid not in available]
    if missing_targets:
        raise ValueError(f"target_chain {target_chain!r} not found in PDB chains {available}")
    if len(target_chains) > len(_TARGET_CHAIN_POOL):
        raise ValueError("Too many target chains for PDB chain naming.")

    def _copy_standard_chain(src_chain, new_id: str) -> tuple[Chain, str]:
        dst = Chain(new_id)
        seq_chars: list[str] = []
        resid = 1
        for res in src_chain:
            if not is_aa(res, standard=True):
                continue
            code = AA_3TO1.get(res.get_resname().strip())
            if code is None:
                continue
            new_res = Residue((" ", resid, " "), res.resname, res.segid)
            for atom in res:
                new_res.add(atom.copy())
            dst.add(new_res)
            seq_chars.append(code)
            resid += 1
        return dst, "".join(seq_chars)

    chain_a, binder_seq = _copy_standard_chain(model[design_chain], "A")
    if not binder_seq:
        raise ValueError(f"No standard amino acid residues found in design_chain {design_chain!r}")

    new_model = Model(0)
    new_model.add(chain_a)

    working_target_chains: list[str] = []
    target_chain_sequences: dict[str, str] = {}
    for idx, orig_tid in enumerate(target_chains):
        new_tid = _TARGET_CHAIN_POOL[idx]
        t_chain, t_seq = _copy_standard_chain(model[orig_tid], new_tid)
        if not t_seq:
            raise ValueError(f"No standard amino acid residues found in target_chain {orig_tid!r}")
        new_model.add(t_chain)
        working_target_chains.append(new_tid)
        target_chain_sequences[new_tid] = t_seq

    new_struct = Structure("carpnn_working")
    new_struct.add(new_model)

    output_pdb.parent.mkdir(parents=True, exist_ok=True)
    io = PDBIO()
    io.set_structure(new_struct)
    io.save(str(output_pdb))

    working_target_str = ",".join(working_target_chains)
    combined_target_seq = ":".join(target_chain_sequences[cid] for cid in working_target_chains)
    return {
        "original_design_chain": design_chain,
        "original_target_chain": ",".join(target_chains),
        "original_target_chains": target_chains,
        "working_binder_chain": "A",
        "working_target_chain": working_target_str,
        "working_target_chains": working_target_chains,
        "target_chain_sequences": target_chain_sequences,
        "binder_length": len(binder_seq),
        "target_length": sum(len(s) for s in target_chain_sequences.values()),
        "parental_binder_sequence": binder_seq,
        "target_sequence": combined_target_seq,
        "working_pdb": str(output_pdb),
    }


def _batch_split(total: int, max_batch: int = 50) -> tuple[int, int]:
    if total <= 0:
        return 0, 0
    if total <= max_batch:
        return total, 1
    num_batches = math.ceil(total / max_batch)
    batch_size = math.ceil(total / num_batches)
    return batch_size, num_batches


def _legacy_cfg_from_deployment(deployment: config.DeploymentConfig) -> LegacyRuntimeConfig:
    return LegacyRuntimeConfig(
        carpnn_dir=deployment.repo_root,
        carpnn_python=deployment.tools.carpnn_python,
        ligandmpnn_dir=Path(deployment.tools.ligandmpnn_dir),
        ligandmpnn_python=deployment.tools.ligandmpnn_python,
        solublempnn_checkpoint=Path(deployment.tools.solublempnn_checkpoint),
        boltz_path=deployment.tools.boltz_path,
        boltz_cache=Path(deployment.tools.boltz_cache),
        rosetta_python=deployment.tools.rosetta_python,
        dalphaball_path=Path(deployment.tools.dalphaball_path),
        dssp_path=Path(deployment.tools.dssp_path),
        gpu_id=deployment.gpu_id,
    )


def _select_representative_complex_pdbs(long_df: pd.DataFrame) -> pd.DataFrame:
    """Pick the top-ranked complex PDB (by ipSAE then confidence_score) per prediction_name."""
    rows = []
    for pred_name, grp in long_df.groupby("prediction_name", sort=False):
        sort_cols = [c for c in ("ipSAE", "confidence_score", "complex_plddt") if c in grp.columns]
        if sort_cols:
            best = grp.sort_values(sort_cols, ascending=False, na_position="last").iloc[0]
        else:
            best = grp.iloc[0]
        rows.append(
            {
                "prediction_name": pred_name,
                "representative_complex_pdb": str(best["pdb_path"]),
                "representative_model_name": str(best["pdb_model_name"]),
                "all_complex_model_pdbs": [str(p) for p in sorted(grp["pdb_path"].tolist())],
            }
        )
    return pd.DataFrame(rows)


def run_service_job(
    *,
    job_id: str,
    input_pdb: Path | str,
    params: config.JobParameters,
    deployment: config.DeploymentConfig,
    job_dir: Path | str | None = None,
    runner: CommandRunner = default_command_runner,
    on_progress: ProgressCallback | None = None,
    cancel_event: threading.Event | None = None,
) -> dict[str, Any]:
    """Run a full Phase 2 CARPNN batch job and return the verified batch delivery report."""
    if cancel_event is not None and runner is default_command_runner:
        runner = partial(default_command_runner, cancel_event=cancel_event)
    params.validate()
    work_dir = Path(job_dir) if job_dir is not None else (deployment.output_dir / job_id)
    work_dir.mkdir(parents=True, exist_ok=True)
    log_path = work_dir / "job.log"

    def _log(msg: str) -> None:
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(msg + "\n")

    def _check_cancel(stage: str) -> None:
        if cancel_event is not None and cancel_event.is_set():
            raise JobCancelledError(f"Job cancelled during stage {stage}")

    def _progress(stage: str, pct: int, detail: str) -> None:
        _log(f"[{pct:3d}%] {stage}: {detail}")
        if on_progress:
            on_progress(stage, pct, detail)

    effective_cfg = config.create_effective_task_config(params, deployment, job_id=job_id)
    config.archive_task_config(work_dir, effective_cfg)
    legacy_cfg = _legacy_cfg_from_deployment(deployment)

    completed_stages: list[str] = []
    current_stage = "initialization"
    msa_audit: dict[str, Any] | None = None
    monomer_evidence: dict[str, Any] | None = None

    try:
        # Stage 1: Prepare input complex & interface analysis
        current_stage = "interface_analysis"
        _check_cancel(current_stage)
        _progress(current_stage, 5, f"Normalizing chains ({params.design_chain}->{params.target_chain}) and finding interface")

        input_dir = work_dir / "input_structure"
        input_dir.mkdir(parents=True, exist_ok=True)
        src_pdb = Path(input_pdb)
        copied_input = input_dir / src_pdb.name
        if src_pdb.resolve() != copied_input.resolve():
            shutil.copy2(src_pdb, copied_input)
        working_pdb = input_dir / f"{params.parental_name}_working_AB.pdb"
        resolved_design, resolved_target, chain_resolution = resolve_chains_for_complex(
            copied_input,
            design_chain=params.design_chain,
            target_chain=params.target_chain,
            target_sequence=params.target_sequence,
            binder_sequence=params.binder_sequence,
        )
        chain_meta = prepare_working_complex_pdb(
            copied_input,
            working_pdb,
            design_chain=resolved_design,
            target_chain=resolved_target,
        )
        working_target_chain = chain_meta["working_target_chain"]
        working_target_pairs = tuple(
            (cid, chain_meta["target_chain_sequences"][cid])
            for cid in chain_meta["working_target_chains"]
        )
        chain_meta["chain_resolution"] = chain_resolution
        effective_cfg["chain_resolution"] = chain_resolution
        config.archive_task_config(work_dir, effective_cfg)

        iface_jsonl = input_dir / f"{params.parental_name}_interface_residues.jsonl"
        legacy_mpnn.extract_interface_residues(
            working_pdb,
            binder_chain="A",
            target_chain=working_target_chain,
            cutoff=params.interface_cutoff,
            output_json=iface_jsonl,
            config=legacy_cfg,
            runner=runner,
        )
        iface_map = json.loads(iface_jsonl.read_text(encoding="utf-8"))
        iface_res_list = next(iter(iface_map.values()), "").split()
        _log(f"Identified {len(iface_res_list)} interface residues (cutoff={params.interface_cutoff}A)")
        completed_stages.append("interface_analysis")

        # Stage 2: SolubleMPNN redesign (interface + noninterface, optional all)
        current_stage = "mpnn_redesign"
        _check_cancel(current_stage)
        _progress(
            current_stage,
            15,
            f"Running SolubleMPNN (interface={params.interface_designs}, non_interface={params.non_interface_designs})",
        )
        evolved_dir = work_dir / "evolved_sequences"
        branch_specs = [
            ("interface", params.interface_designs, "_interface_redesigned", "interface_redesigned", "int"),
            ("noninterface", params.non_interface_designs, "_non_interface_redesigned", "noninterface_redesigned", "nonint"),
            ("all", params.all_designs, "_all_redesigned", "all_redesigned", "all"),
        ]
        branch_dfs: list[pd.DataFrame] = []
        raw_generated_counts: dict[str, int] = {}

        for mode, count, suffix, subdir, tag in branch_specs:
            if count <= 0:
                continue
            _check_cancel(current_stage)
            batch_size, num_batch = _batch_split(count)
            out_dir = evolved_dir / subdir
            legacy_mpnn.run_soluble_mpnn(
                mode,
                working_pdb,
                iface_jsonl,
                suffix,
                out_dir,
                binder_chain="A",
                target_chain=working_target_chain,
                batch_size=batch_size,
                num_batch=num_batch,
                temperature=params.temperature,
                seed=params.seed,
                config=legacy_cfg,
                runner=runner,
            )
            fa_path = out_dir / "seqs" / f"{working_pdb.stem}{suffix}.fa"
            if not fa_path.is_file():
                raise FileNotFoundError(f"SolubleMPNN did not generate expected FASTA: {fa_path}")
            df_branch = legacy_mpnn.parse_ligandmpnn_fasta(fa_path, mpnn_type=tag)
            df_branch["id"] = df_branch["id"].fillna("wildtype")
            # Keep parental row + exact requested count of redesigned sequences for this branch
            wt_rows = df_branch[df_branch["id"] == "wildtype"]
            var_rows = df_branch[df_branch["id"] != "wildtype"].head(count)
            raw_generated_counts[tag] = int(len(var_rows))
            branch_dfs.append(pd.concat([wt_rows, var_rows], ignore_index=True))

        completed_stages.append("mpnn_redesign")

        # Stage 3: Sequence screening (deduplication + min_hamming_distance)
        current_stage = "sequence_screening"
        _check_cancel(current_stage)
        _progress(current_stage, 25, "Deduplicating variants and applying sequence-level screening")
        combined_mpnn = pd.concat(branch_dfs, ignore_index=True)
        combined_mpnn["id_str"] = combined_mpnn["id"].apply(legacy_mpnn.format_id)
        combined_mpnn["is_parental"] = combined_mpnn["id"] == "wildtype"
        combined_mpnn["binder_name"] = combined_mpnn.apply(
            lambda r: f"{params.parental_name}_parental"
            if r["is_parental"]
            else f"{params.parental_name}_{r['mpnn_type']}_{r['id_str']}",
            axis=1,
        )
        # Ensure parental appears first before deduplication so parental keeps canonical name
        combined_mpnn = combined_mpnn.sort_values("is_parental", ascending=False).drop_duplicates(
            "binder_seq", keep="first"
        ).reset_index(drop=True)

        parental_seq = chain_meta["parental_binder_sequence"]
        combined_mpnn["hamming_to_wildtype"] = combined_mpnn["binder_seq"].apply(
            lambda s: metrics.hamming_distance(str(s), parental_seq)
        )
        combined_mpnn["binder_seq_net_charge"] = combined_mpnn["binder_seq"].apply(metrics.net_charge)
        combined_mpnn["hydrophobic_residue_count"] = combined_mpnn["binder_seq"].apply(
            metrics.hydrophobic_residue_count
        )

        total_unique_before_hamming = int(len(combined_mpnn))
        filtered_out_by_hamming = 0
        min_hamming = 0 if params.min_hamming_distance is None else params.min_hamming_distance
        if not params.keep_parental:
            combined_mpnn = combined_mpnn[~combined_mpnn["is_parental"]].reset_index(drop=True)
        if min_hamming > 0:
            keep_mask = (combined_mpnn["hamming_to_wildtype"] >= min_hamming) | combined_mpnn["is_parental"]
            filtered_out_by_hamming = int((~keep_mask).sum())
            combined_mpnn = combined_mpnn[keep_mask].reset_index(drop=True)

        if combined_mpnn.empty:
            raise ValueError(
                f"No sequences remained after min_hamming_distance={params.min_hamming_distance} screening."
            )

        combined_mpnn["prediction_name"] = combined_mpnn["binder_name"] + "__" + params.target_name
        seq_table_path = work_dir / "input_tables" / "screened_sequences.csv"
        seq_table_path.parent.mkdir(parents=True, exist_ok=True)
        combined_mpnn.to_csv(seq_table_path, index=False)

        sequence_summary = {
            "chain_normalization": chain_meta,
            "interface_residue_count": len(iface_res_list),
            "interface_residues": iface_res_list,
            "raw_generated_by_branch": raw_generated_counts,
            "unique_sequences_before_hamming": total_unique_before_hamming,
            "min_hamming_distance": params.min_hamming_distance,
            "filtered_out_by_hamming": filtered_out_by_hamming,
            "candidates_submitted_to_folding": int(len(combined_mpnn)),
        }
        completed_stages.append("sequence_screening")

        # Stage 4: External MSA API + Boltz-2 complex prediction
        current_stage = "boltz_complex_prediction"
        _check_cancel(current_stage)
        _progress(
            current_stage,
            35,
            f"Running Boltz-2 complex prediction for {len(combined_mpnn)} candidate(s) via external MSA API",
        )
        boltz_candidates = [
            msa.BoltzCandidate(
                prediction_name=str(r["prediction_name"]),
                binder_seq=str(r["binder_seq"]),
                target_seq=str(r["target_seq"]),
                target_chains=working_target_pairs,
            )
            for _, r in combined_mpnn.iterrows()
        ]
        boltz_work = work_dir / "boltz"
        msa_result = msa.run_boltz_batch_with_external_msa(
            boltz_candidates,
            boltz_work,
            deployment,
            diffusion_samples=params.boltz_diffusion_samples,
            recycling_steps=params.boltz_recycling_steps,
            runner=runner,
            on_stage=lambda s: _progress(s, 45, f"Executing {s}"),
            on_retry=lambda attempt, total, delay, reason: _progress(
                "boltz_external_msa_fetch",
                45,
                f"External MSA attempt {attempt}/{total} failed ({reason}); retrying in {int(round(delay))}s",
            ),
            cancel_event=cancel_event,
        )
        msa_audit = msa_result["audit"]
        folded_dir = msa_result["folded_dir"]
        completed_stages.append("boltz_complex_prediction")

        # Stage 5: Complex scoring (ipSAE + PAE + Rosetta + Aggregation with Binder_pLDDT)
        current_stage = "complex_scoring"
        _check_cancel(current_stage)
        _progress(current_stage, 60, "Computing ipSAE, PAE, Rosetta interface metrics, and Binder_pLDDT")
        legacy_scoring.run_ipsae_batch(folded_dir, config=legacy_cfg, runner=runner)
        _check_cancel(current_stage)
        legacy_scoring.run_pae_batch(
            folded_dir,
            binder_chain="A",
            target_chain=working_target_chain,
            config=legacy_cfg,
            runner=runner,
        )
        _check_cancel(current_stage)
        legacy_scoring.run_rosetta_batch(
            folded_dir,
            binder_chain="A",
            no_relax=not params.rosetta_relax,
            config=legacy_cfg,
            runner=runner,
        )
        _check_cancel(current_stage)

        agg_dir = work_dir / "aggregated"
        agg_dir.mkdir(parents=True, exist_ok=True)
        agg_script = deployment.repo_root / "workflows" / "Boltz" / "aggregate_boltz_outputs.py"
        agg_csv = agg_dir / "complex_metrics.csv"
        runner(
            [
                deployment.tools.carpnn_python,
                str(agg_script),
                str(folded_dir),
                "--output_csv",
                str(agg_csv),
                "--binder_chain",
                "A",
            ],
            None,
            legacy_cfg.child_env(),
        )
        long_df = pd.read_csv(agg_csv)
        if long_df.empty:
            raise RuntimeError("Aggregated Boltz metrics table is empty.")
        completed_stages.append("complex_scoring")

        # Stage 6: Mandatory AF2 monomer folding (Requirement #13)
        current_stage = "monomer_prediction"
        _check_cancel(current_stage)
        _progress(current_stage, 75, f"Running mandatory AF2 monomer folding for {len(combined_mpnn)} binder(s)")
        monomer_dir = work_dir / "monomer_predictions"
        seq_pairs = [
            (str(r["binder_name"]), str(r["binder_seq"])) for _, r in combined_mpnn.iterrows()
        ]
        monomer_df, monomer_evidence = monomer.run_mandatory_monomer_analysis(
            seq_pairs,
            monomer_dir,
            deployment,
            runner=runner,
        )
        completed_stages.append("monomer_prediction")

        # Stage 7: Full RMSD calculation (monomer_RMSD + target_aligned hotspot RMSD + target RMSD + parental RMSD)
        current_stage = "rmsd_analysis"
        _check_cancel(current_stage)
        _progress(current_stage, 85, "Calculating monomer, target-aligned, and parental backbone RMSDs")
        long_df["binder_name"] = long_df["prediction_name"].apply(lambda x: str(x).split("__")[0])
        rmsd_in_df = long_df[["binder_name", "pdb_model_name", "pdb_path"]].rename(
            columns={"pdb_path": "binder_path"}
        ).merge(
            monomer_df[["Name", "monomer_pdb", "lDDT", "Binder_pTM", "Binder_pAE"]],
            left_on="binder_name",
            right_on="Name",
            how="left",
        )
        rmsd_in_df["parental_pdb"] = str(working_pdb)
        rmsd_in_csv = work_dir / "input_tables" / "rmsd_inputs.csv"
        rmsd_out_csv = work_dir / "input_tables" / "rmsd_outputs.csv"
        rmsd_in_df.to_csv(rmsd_in_csv, index=False)

        rmsd_script = deployment.repo_root / "workflows" / "Boltz" / "calculate_rmsd.py"
        runner(
            [
                deployment.tools.carpnn_python,
                str(rmsd_script),
                "-csv",
                str(rmsd_in_csv),
                "-pred_col",
                "binder_path",
                "-monomer_col",
                "monomer_pdb",
                "-backbone_col",
                "parental_pdb",
                "--binder_chain",
                "A",
                "--target_chain",
                working_target_chain,
                "--monomer_chain",
                "A",
                "--all",
                "--compute_parental_binder_rmsd",
                "-out",
                str(rmsd_out_csv),
            ],
            None,
            legacy_cfg.child_env(),
        )
        rmsd_out_df = pd.read_csv(rmsd_out_csv)
        rmsd_cols_to_merge = [
            "pdb_model_name",
            "monomer_pdb",
            "lDDT",
            "Binder_pTM",
            "Binder_pAE",
            "binder_complex_monomer_rmsd",
            "target_complex_backbone_rmsd",
            "binder_complex_backbone_target_aligned_rmsd",
            "parental_binder_backbone_rmsd",
        ]
        rmsd_subset = rmsd_out_df[[c for c in rmsd_cols_to_merge if c in rmsd_out_df.columns]].rename(
            columns={
                "lDDT": "monomer_lDDT",
                "binder_complex_monomer_rmsd": "monomer_RMSD",
            }
        )
        long_merged = long_df.merge(rmsd_subset, on="pdb_model_name", how="left")
        completed_stages.append("rmsd_analysis")

        # Stage 8: Wide metrics & strict filtering (all 18 official default categories / 61 keys + overrides)
        current_stage = "metrics_and_filtering"
        _check_cancel(current_stage)
        _progress(current_stage, 92, "Computing wide metrics table and applying strict default/overridden filters")
        wide_df = metrics.boltz_to_wide_metrics_df(long_merged)
        seq_meta_cols = [
            "prediction_name",
            "binder_name",
            "mpnn_type",
            "is_parental",
            "binder_seq",
            "target_seq",
            "hamming_to_wildtype",
            "binder_seq_net_charge",
            "hydrophobic_residue_count",
        ]
        wide_df = wide_df.merge(
            combined_mpnn[seq_meta_cols].rename(columns={"binder_seq": "binder_sequence"}),
            on="prediction_name",
            how="left",
        )
        rep_df = _select_representative_complex_pdbs(long_merged)
        wide_df = wide_df.merge(rep_df, on="prediction_name", how="left")
        wide_df = wide_df.merge(
            monomer_df[["Name", "monomer_pdb"]].rename(columns={"Name": "binder_name"}),
            on="binder_name",
            how="left",
        )

        effective_filters = effective_cfg["effective_filters"]
        evaluated_df = metrics.apply_filters_strict(
            wide_df,
            effective_filters,
            min_ipsae=params.min_ipsae,
            max_net_charge=params.max_net_charge,
        )

        sort_by = [c for c in ("Average_ipSAE", "Average_confidence_score") if c in evaluated_df.columns]
        if sort_by:
            evaluated_df = evaluated_df.sort_values(sort_by, ascending=False, na_position="last").reset_index(drop=True)
        selected_df = evaluated_df[evaluated_df["selected_for_delivery"]].reset_index(drop=True)
        completed_stages.append("metrics_and_filtering")

        # Stage 9: Strict batch delivery packaging & completeness verification
        current_stage = "batch_delivery"
        _check_cancel(current_stage)
        _progress(current_stage, 98, "Packaging batch report and verifying monomer/complex structure attachments")
        report = delivery.build_batch_delivery(
            job_id=job_id,
            job_dir=work_dir,
            all_candidates_df=evaluated_df,
            selected_df=selected_df,
            completed_stages=completed_stages,
            effective_config=effective_cfg,
            msa_audit=msa_audit,
            monomer_evidence=monomer_evidence,
            sequence_summary=sequence_summary,
        )
        _check_cancel(current_stage)
        _progress(
            "completed",
            100,
            f"Finished with delivery_status={report['delivery_status']} (selected={report['summary']['selected_count']})",
        )
        return report

    except Exception as exc:
        _log(f"[INTERRUPTED] stage={current_stage}: {type(exc).__name__}: {exc}")
        delivery.build_interrupted_report(
            job_id=job_id,
            job_dir=work_dir,
            failed_stage=current_stage,
            reason=f"{type(exc).__name__}: {exc}",
            completed_stages=completed_stages,
            effective_config=effective_cfg,
            log_path=str(log_path),
        )
        raise
