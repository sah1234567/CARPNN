"""Unit and HTTP API tests for binder_sequence chain inference and multi-chain antigen support."""

from __future__ import annotations

import base64
import json
from pathlib import Path
import sys
import tempfile
import threading
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen

try:
    import Bio  # noqa: F401
    import numpy as np
    import pandas as pd
    import yaml
    HAS_DEPS = True
except ImportError:  # pragma: no cover
    np = None
    pd = None
    yaml = None
    HAS_DEPS = False


ROOT = Path(__file__).resolve().parents[1]

AA_1TO3 = {
    "A": "ALA", "R": "ARG", "N": "ASN", "D": "ASP", "C": "CYS",
    "E": "GLU", "Q": "GLN", "G": "GLY", "H": "HIS", "I": "ILE",
    "L": "LEU", "K": "LYS", "M": "MET", "F": "PHE", "P": "PRO",
    "S": "SER", "T": "THR", "W": "TRP", "Y": "TYR", "V": "VAL",
}

TARGET_H = "CSQNEYFDSLLHACIPCQLR"
TARGET_L = "GDEEQLRSVMRHAPGTLDVY"
BINDER_SEQ = "MSAEELERKRLFEEAYDTLL"


def _make_pdb(chains: list[tuple[str, str, tuple[float, float, float]]]) -> str:
    lines: list[str] = []
    atom_id = 1
    for cid, seq, (ox, oy, oz) in chains:
        for r_idx, aa in enumerate(seq, start=1):
            res3 = AA_1TO3[aa]
            x = ox + r_idx * 1.5
            lines.append(
                f"ATOM  {atom_id:5d}  CA  {res3:>3s} {cid:1s}{r_idx:4d}    {x:8.3f}{oy:8.3f}{oz:8.3f}  1.00 90.00           C  "
            )
            atom_id += 1
        lines.append("TER")
    lines.append("END")
    return "\n".join(lines) + "\n"


def _http_json(url: str, *, method: str = "GET", body: dict | None = None):
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = Request(url, data=data, headers=headers, method=method)
    try:
        with urlopen(req, timeout=10) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except HTTPError as err:
        return err.code, json.loads(err.read().decode("utf-8"))


@unittest.skipIf(not HAS_DEPS, "biopython/numpy/pandas/pyyaml not installed")
class BinderSequenceMultiChainTest(unittest.TestCase):
    def setUp(self) -> None:
        from carpnn import config, delivery, msa, pipeline_v2
        from carpnn.legacy import mpnn as legacy_mpnn
        from carpnn.legacy.runtime import CommandResult
        from carpnn.service import create_server

        self.config = config
        self.delivery = delivery
        self.msa = msa
        self.pipeline_v2 = pipeline_v2
        self.legacy_mpnn = legacy_mpnn
        self.CommandResult = CommandResult
        self.create_server = create_server
        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self.tmp.cleanup)
        self.tmp_path = Path(self.tmp.name)

    def test_binder_sequence_resolves_single_and_multichain_targets(self) -> None:
        # 1) Multi-chain heterodimer antigen (H, L) + binder (C)
        trimer = self.tmp_path / "heterodimer_complex.pdb"
        trimer.write_text(
            _make_pdb([
                ("H", TARGET_H, (0.0, 0.0, 0.0)),
                ("L", TARGET_L, (0.0, 10.0, 0.0)),
                ("C", BINDER_SEQ, (0.0, 3.0, 0.0)),
            ]),
            encoding="utf-8",
        )
        design_c, target_c, meta = self.pipeline_v2.resolve_chains_for_complex(
            trimer,
            binder_sequence=f"  {BINDER_SEQ.lower()}\n",
        )
        self.assertEqual(design_c, "C")
        self.assertEqual(target_c, "H,L")
        self.assertEqual(meta["mode"], "inferred_from_binder_sequence")
        self.assertEqual(meta["resolved_target_chains"], ["H", "L"])

        # Normalize working PDB: binder -> A, targets -> B, C
        working_pdb = self.tmp_path / "working_ABC.pdb"
        work_meta = self.pipeline_v2.prepare_working_complex_pdb(
            trimer,
            working_pdb,
            design_chain=design_c,
            target_chain=target_c,
        )
        self.assertEqual(work_meta["working_binder_chain"], "A")
        self.assertEqual(work_meta["working_target_chain"], "B,C")
        self.assertEqual(work_meta["working_target_chains"], ["B", "C"])
        self.assertEqual(work_meta["target_chain_sequences"], {"B": TARGET_H, "C": TARGET_L})
        self.assertEqual(work_meta["parental_binder_sequence"], BINDER_SEQ)

        # 2) Homodimer antigen (A, B identical) + binder (C)
        homodimer = self.tmp_path / "homodimer_complex.pdb"
        homodimer.write_text(
            _make_pdb([
                ("A", TARGET_H, (0.0, 0.0, 0.0)),
                ("B", TARGET_H, (0.0, 10.0, 0.0)),
                ("C", BINDER_SEQ, (0.0, 3.0, 0.0)),
            ]),
            encoding="utf-8",
        )
        d2, t2, m2 = self.pipeline_v2.resolve_chains_for_complex(homodimer, binder_sequence=BINDER_SEQ)
        self.assertEqual((d2, t2), ("C", "A,B"))
        self.assertEqual(m2["resolved_target_chains"], ["A", "B"])

        # 3) Monomer PDB only containing binder must be rejected
        mono = self.tmp_path / "mono.pdb"
        mono.write_text(_make_pdb([("A", BINDER_SEQ, (0.0, 0.0, 0.0))]), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "at least one target chain"):
            self.pipeline_v2.resolve_chains_for_complex(mono, binder_sequence=BINDER_SEQ)

    def test_interface_residues_and_fasta_parsing_multichain(self) -> None:
        sys.path.insert(0, str(ROOT / "workflows" / "LigandMPNN"))
        import get_interface_residues as gir

        # Binder A touches chain B at residue 1 (dist=3.0) and chain C at residue 20 (dist=3.0)
        pdb_path = self.tmp_path / "iface_ABC.pdb"
        lines = []
        aid = 1
        # Binder A: 20 residues along x=1.5..30 at y=0
        for i, aa in enumerate(BINDER_SEQ, start=1):
            lines.append(f"ATOM  {aid:5d}  CA  {AA_1TO3[aa]:>3s} A{i:4d}    {i * 1.5:8.3f}{0.0:8.3f}{0.0:8.3f}  1.00 90.00           C  ")
            aid += 1
        lines.append("TER")
        # Target B near A1 (x=1.5, y=3.0)
        lines.append(f"ATOM  {aid:5d}  CA  ALA B   1    {1.5:8.3f}{3.0:8.3f}{0.0:8.3f}  1.00 90.00           C  ")
        aid += 1
        lines.append("TER")
        # Target C near A20 (x=30.0, y=3.0)
        lines.append(f"ATOM  {aid:5d}  CA  GLY C   1    {30.0:8.3f}{3.0:8.3f}{0.0:8.3f}  1.00 90.00           C  ")
        lines.append("TER\nEND\n")
        pdb_path.write_text("\n".join(lines), encoding="utf-8")

        iface = gir.get_interface_residues(str(pdb_path), "A", "B,C", 4.0, False)
        self.assertIn("A1", iface)
        self.assertIn("A20", iface)

        # Multi-chain LigandMPNN FASTA (A:B:C)
        fa_path = self.tmp_path / "mpnn_multichain.fa"
        fa_path.write_text(
            f">parent, T=0.4\n{BINDER_SEQ}:{TARGET_H}:{TARGET_L}\n"
            f">parent, id=1, T=0.4\n{BINDER_SEQ}:{TARGET_H}:{TARGET_L}\n",
            encoding="utf-8",
        )
        df = self.legacy_mpnn.parse_ligandmpnn_fasta(fa_path, mpnn_type="int")
        self.assertEqual(len(df), 2)
        self.assertEqual(df.iloc[0]["binder_seq"], BINDER_SEQ)
        self.assertEqual(df.iloc[0]["target_seq"], f"{TARGET_H}:{TARGET_L}")

    def test_boltz_multichain_yaml_and_external_msa_reuse(self) -> None:
        # Heterodimer: 2 target entities -> msa/<lead>_1.csv and msa/<lead>_2.csv
        yaml_path = self.tmp_path / "hetero.yaml"
        self.msa.write_boltz_complex_yaml(
            yaml_path,
            binder_seq=BINDER_SEQ,
            target_chains=[("B", TARGET_H), ("C", TARGET_L)],
            binder_msa="empty",
        )
        doc = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
        self.assertEqual(len(doc["sequences"]), 3)
        self.assertEqual(doc["sequences"][0]["protein"]["msa"], "empty")
        self.assertEqual(doc["sequences"][1]["protein"]["id"], "B")
        self.assertEqual(doc["sequences"][2]["protein"]["id"], "C")

        # Homodimer: grouped id: [B, C] -> 1 target entity
        homo_yaml = self.tmp_path / "homo.yaml"
        self.msa.write_boltz_complex_yaml(
            homo_yaml,
            binder_seq=BINDER_SEQ,
            target_chains=[("B", TARGET_H), ("C", TARGET_H)],
            binder_msa="empty",
        )
        homo_doc = yaml.safe_load(homo_yaml.read_text(encoding="utf-8"))
        self.assertEqual(len(homo_doc["sequences"]), 2)
        self.assertEqual(homo_doc["sequences"][1]["protein"]["id"], ["B", "C"])

        # End-to-end mocked Boltz batch reuse for heterodimer
        dep = self.config.DeploymentConfig.load(
            repo_root=ROOT,
            env={"CARPNN_OUTPUT_DIR": str(self.tmp_path / "runs")},
        )
        cands = [
            self.msa.BoltzCandidate(
                prediction_name="c1__t",
                binder_seq=BINDER_SEQ,
                target_seq=f"{TARGET_H}:{TARGET_L}",
                target_chains=(("B", TARGET_H), ("C", TARGET_L)),
            ),
            self.msa.BoltzCandidate(
                prediction_name="c2__t",
                binder_seq="ASAEELERKRLFEEAYDTLL",
                target_seq=f"{TARGET_H}:{TARGET_L}",
                target_chains=(("B", TARGET_H), ("C", TARGET_L)),
            ),
        ]

        def fake_runner(cmd, cwd, env, timeout_seconds=None):
            in_dir = Path(cmd[2])
            out_dir = Path(cmd[cmd.index("--out_dir") + 1])
            for yml in sorted(in_dir.glob("*.yaml")):
                name = yml.stem
                pred_dir = out_dir / "boltz_results_in" / "predictions" / name
                pred_dir.mkdir(parents=True, exist_ok=True)
                (pred_dir / f"{name}_model_0.pdb").write_text("ATOM\nEND\n", encoding="utf-8")
                (pred_dir / f"confidence_{name}_model_0.json").write_text("{}", encoding="utf-8")
                (pred_dir / f"pae_{name}_model_0.npz").write_bytes(b"npz")
                (pred_dir / f"plddt_{name}_model_0.npz").write_bytes(b"npz")
                if "--use_msa_server" in cmd:
                    msa_dir = out_dir / "boltz_results_in" / "msa"
                    msa_dir.mkdir(parents=True, exist_ok=True)
                    (msa_dir / f"{name}_1.csv").write_text("key,sequence\n0," + TARGET_H + "\n", encoding="utf-8")
                    (msa_dir / f"{name}_2.csv").write_text("key,sequence\n0," + TARGET_L + "\n", encoding="utf-8")
            return self.CommandResult(args=tuple(cmd), returncode=0, stdout="", stderr="")

        res = self.msa.run_boltz_batch_with_external_msa(
            cands,
            self.tmp_path / "boltz_work",
            dep,
            diffusion_samples=1,
            runner=fake_runner,
        )
        self.assertEqual(res["audit"]["status"], "succeeded")
        self.assertEqual(len(res["audit"]["cached_target_msa_files"]), 2)
        reuse_doc = yaml.safe_load((self.tmp_path / "boltz_work" / "reuse_input" / "c2__t.yaml").read_text(encoding="utf-8"))
        self.assertTrue(reuse_doc["sequences"][1]["protein"]["msa"].endswith("c1__t_1.csv"))
        self.assertTrue(reuse_doc["sequences"][2]["protein"]["msa"].endswith("c1__t_2.csv"))

    def test_multichain_pae_ipsae_and_rmsd(self) -> None:
        sys.path.insert(0, str(ROOT / "workflows" / "Boltz"))
        import aggregate_boltz_outputs as agg
        import calculate_pae as cpae
        import calculate_rmsd as crmsd

        pdb_path = self.tmp_path / "pred_ABC.pdb"
        pdb_path.write_text(
            _make_pdb([
                ("A", "ACDE", (0.0, 0.0, 0.0)),
                ("B", "FGHI", (0.0, 10.0, 0.0)),
                ("C", "KLMN", (0.0, 20.0, 0.0)),
            ]),
            encoding="utf-8",
        )
        # 12x12 PAE matrix: A(0..3), B(4..7), C(8..11)
        pae = np.full((12, 12), 10.0, dtype=float)
        pae[0:4, 4:8] = 2.0
        pae[4:8, 0:4] = 4.0
        pae[0:4, 8:12] = 6.0
        pae[8:12, 0:4] = 8.0
        pae_npz = self.tmp_path / "pae_pred_ABC.npz"
        np.savez(pae_npz, pae=pae)

        pae_res = cpae.extract_boltz_pae(str(pdb_path), str(pae_npz), binder_chain="A", target_chain="B,C")
        # Mean across A<->(B+C) = mean([2, 6, 4, 8]) = 5.0
        self.assertAlmostEqual(pae_res["pae_interaction"], 5.0, places=4)

        # ipSAE multi-chain: B-C has higher ipSAE (0.95) than A-B (0.72) and A-C (0.81) -> must pick A-C (0.81)!
        (self.tmp_path / "pred_ABC_10_10_byres.txt").write_text("dummy\n", encoding="utf-8")
        (self.tmp_path / "pred_ABC_10_10.txt").write_text(
            "Chn1 Chn2 PAE Dist Type ipSAE Model\n"
            "B C 10 10 asym 0.95 pred_ABC\n"
            "B C 10 10 max 0.95 pred_ABC\n"
            "A B 10 10 asym 0.72 pred_ABC\n"
            "A B 10 10 max 0.72 pred_ABC\n"
            "A C 10 10 asym 0.81 pred_ABC\n"
            "A C 10 10 max 0.81 pred_ABC\n",
            encoding="utf-8",
        )
        ipsae_df = agg.load_pdb_ipsae(str(pdb_path), max_only=True, binder_chain="A")
        self.assertAlmostEqual(float(ipsae_df.iloc[0]["ipSAE"]), 0.81, places=4)

        # Multi-chain target RMSD alignment ("B,C")
        rmsd = crmsd.aligned_chain_rmsd_over_other_chain(
            reference_pdb=str(pdb_path),
            align_pdb=str(pdb_path),
            reference_align_chain_id="B,C",
            align_align_chain_id="B,C",
            reference_rmsd_chain_id="A",
            align_rmsd_chain_id="A",
            seq_align_first=True,
            seq_align_second=False,
        )
        self.assertAlmostEqual(rmsd, 0.0, places=3)

    def test_http_api_validate_and_submit_with_binder_sequence_multichain(self) -> None:
        dep = self.config.DeploymentConfig.load(
            repo_root=ROOT,
            env={"CARPNN_OUTPUT_DIR": str(self.tmp_path / "runs")},
        )

        def fake_executor(*, job_id, input_pdb, params, deployment, job_dir, on_progress=None, cancel_event=None):
            eff = self.config.create_effective_task_config(params, deployment, job_id=job_id)
            return self.delivery.build_batch_delivery(
                job_id=job_id,
                job_dir=job_dir,
                all_candidates_df=pd.DataFrame([{"prediction_name": "p__t", "passed_filters": False}]),
                selected_df=pd.DataFrame(),
                completed_stages=list(self.delivery.REQUIRED_MANDATORY_STAGES),
                effective_config=eff,
                msa_audit={"status": "succeeded"},
                monomer_evidence={"completed": True, "candidates_requested": 1, "candidates_covered": 1},
            )

        server, manager = self.create_server(dep, host="127.0.0.1", port=0, executor=fake_executor)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(lambda: (server.shutdown(), server.server_close(), manager.shutdown()))

        base_url = f"http://127.0.0.1:{server.server_address[1]}"
        pdb_b64 = base64.b64encode(
            _make_pdb([
                ("H", TARGET_H, (0.0, 0.0, 0.0)),
                ("L", TARGET_L, (0.0, 10.0, 0.0)),
                ("B", BINDER_SEQ, (0.0, 3.0, 0.0)),
            ]).encode("utf-8")
        ).decode("ascii")

        code_val, val_body = _http_json(
            f"{base_url}/api/v1/jobs/validate",
            method="POST",
            body={
                "parental_pdb_base64": pdb_b64,
                "binder_sequence": BINDER_SEQ,
            },
        )
        self.assertEqual(code_val, 200, val_body)
        self.assertTrue(val_body["valid"])
        self.assertEqual(val_body["params"]["design_chain"], "B")
        self.assertEqual(val_body["params"]["target_chain"], "H,L")
        self.assertEqual(val_body["chain_resolution"]["resolved_target_chains"], ["H", "L"])


if __name__ == "__main__":
    unittest.main()
