"""Unit and HTTP API tests for optional target_sequence chain inference and validation."""

import base64
import json
from pathlib import Path
import tempfile
import threading
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen

try:
    import Bio  # noqa: F401
    import pandas as pd
    import yaml  # noqa: F401
    HAS_DEPS = True
except ImportError:  # pragma: no cover
    pd = None
    HAS_DEPS = False


ROOT = Path(__file__).resolve().parents[1]

AA_1TO3 = {
    "A": "ALA", "R": "ARG", "N": "ASN", "D": "ASP", "C": "CYS",
    "E": "GLU", "Q": "GLN", "G": "GLY", "H": "HIS", "I": "ILE",
    "L": "LEU", "K": "LYS", "M": "MET", "PHE": "PHE", "F": "PHE",
    "P": "PRO", "S": "SER", "T": "THR", "W": "TRP", "Y": "TYR", "V": "VAL",
}

BCMA_36 = "CSQNEYFDSLLHACIPCQLRCSSNTPPLTCQRYCNA"
BINDER_20 = "MSAEELERKRLFEEAYDTLL"
OTHER_20 = "GDEEQLRSVMRHAPGTLDVY"


def _make_pdb(chains: list[tuple[str, str]]) -> str:
    lines: list[str] = []
    atom_id = 1
    for c_idx, (cid, seq) in enumerate(chains):
        for r_idx, aa in enumerate(seq, start=1):
            res3 = AA_1TO3[aa]
            x = float(c_idx * 20.0 + r_idx * 1.5)
            lines.append(
                f"ATOM  {atom_id:5d}  CA  {res3:>3s} {cid:1s}{r_idx:4d}    {x:8.3f}{0.0:8.3f}{0.0:8.3f}  1.00 90.00           C  "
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


@unittest.skipIf(not HAS_DEPS, "biopython/pandas not installed in this interpreter")
class TargetSequenceChainResolutionTest(unittest.TestCase):
    def setUp(self):
        from carpnn import config, delivery, pipeline_v2
        from carpnn.service import create_server

        self.config = config
        self.delivery = delivery
        self.pipeline_v2 = pipeline_v2
        self.create_server = create_server
        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self.tmp.cleanup)
        self.tmp_path = Path(self.tmp.name)

    def test_infer_bindcraft_order_target_A_binder_B(self):
        pdb = self.tmp_path / "bindcraft_bcma.pdb"
        pdb.write_text(_make_pdb([("A", BCMA_36), ("B", BINDER_20)]), encoding="utf-8")

        design_c, target_c, meta = self.pipeline_v2.resolve_chains_for_complex(
            pdb,
            target_sequence=f"  {BCMA_36.lower()} \n",
        )
        self.assertEqual(design_c, "B")
        self.assertEqual(target_c, "A")
        self.assertEqual(meta["mode"], "inferred_from_target_sequence")
        self.assertEqual(meta["match_type"], "exact")

    def test_infer_substring_full_length_target_vs_truncated_pdb(self):
        pdb = self.tmp_path / "truncated_bcma.pdb"
        pdb.write_text(_make_pdb([("A", BCMA_36), ("B", BINDER_20)]), encoding="utf-8")
        full_length_target = "MLQMAGQ" + BCMA_36 + "SVTNSVKGTNAILWTCLGLSLIISLAVFVLMFLLR"

        design_c, target_c, meta = self.pipeline_v2.resolve_chains_for_complex(
            pdb,
            target_sequence=full_length_target,
        )
        self.assertEqual(design_c, "B")
        self.assertEqual(target_c, "A")
        self.assertEqual(meta["match_type"], "pdb_subsequence_of_target")

    def test_cross_verify_and_detect_chain_swap(self):
        pdb = self.tmp_path / "bindcraft_bcma.pdb"
        pdb.write_text(_make_pdb([("A", BCMA_36), ("B", BINDER_20)]), encoding="utf-8")

        design_c, target_c, meta = self.pipeline_v2.resolve_chains_for_complex(
            pdb,
            design_chain="B",
            target_chain="A",
            target_sequence=BCMA_36,
        )
        self.assertEqual((design_c, target_c), ("B", "A"))
        self.assertEqual(meta["mode"], "verified_with_target_sequence")

        with self.assertRaisesRegex(ValueError, "Chain swap detected"):
            self.pipeline_v2.resolve_chains_for_complex(
                pdb,
                design_chain="A",
                target_chain="B",
                target_sequence=BCMA_36,
            )

    def test_reject_unmatched_homodimer_and_ambiguous_trimer(self):
        homodimer = self.tmp_path / "homodimer.pdb"
        homodimer.write_text(_make_pdb([("A", BCMA_36), ("B", BCMA_36)]), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "ambiguously matched"):
            self.pipeline_v2.resolve_chains_for_complex(homodimer, target_sequence=BCMA_36)

        trimer = self.tmp_path / "trimer.pdb"
        trimer.write_text(_make_pdb([("A", BCMA_36), ("B", BINDER_20), ("C", OTHER_20)]), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "non-dimer"):
            self.pipeline_v2.resolve_chains_for_complex(trimer, target_sequence=BCMA_36)

        # Specifying design_chain disambiguates a 3-chain complex cleanly
        design_c, target_c, meta = self.pipeline_v2.resolve_chains_for_complex(
            trimer,
            design_chain="C",
            target_sequence=BCMA_36,
        )
        self.assertEqual((design_c, target_c), ("C", "A"))
        self.assertEqual(meta["mode"], "inferred_target_from_target_sequence")

        with self.assertRaisesRegex(ValueError, "did not match any protein chain"):
            self.pipeline_v2.resolve_chains_for_complex(trimer, target_sequence="AAAAAAAAAAAAAAAAAAAA")

    def test_http_api_auto_infer_and_fail_fast_422(self):
        dep = self.config.DeploymentConfig.load(
            repo_root=ROOT,
            env={"CARPNN_OUTPUT_DIR": str(self.tmp_path / "runs")},
        )
        captured: dict[str, object] = {}

        def fake_executor(*, job_id, input_pdb, params, deployment, job_dir, on_progress=None, cancel_event=None):
            captured["design_chain"] = params.design_chain
            captured["target_chain"] = params.target_chain
            captured["target_sequence"] = params.target_sequence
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

        def _stop():
            server.shutdown()
            server.server_close()
            manager.shutdown()

        self.addCleanup(_stop)

        port = server.server_address[1]
        base_url = f"http://127.0.0.1:{port}"
        pdb_b64 = base64.b64encode(_make_pdb([("A", BCMA_36), ("B", BINDER_20)]).encode("utf-8")).decode("ascii")

        # 1) Omit design_chain/target_chain and pass target_sequence -> auto-infers B/A
        code, body = _http_json(
            f"{base_url}/api/v1/jobs",
            method="POST",
            body={
                "job_id": "infer-auto-01",
                "parental_pdb_base64": pdb_b64,
                "target_sequence": BCMA_36,
            },
        )
        self.assertEqual(code, 202, body)
        self.assertEqual(body["params"]["design_chain"], "B")
        self.assertEqual(body["params"]["target_chain"], "A")
        self.assertEqual(body["chain_resolution"]["mode"], "inferred_from_target_sequence")

        # 2) Explicit null design_chain/target_chain with target_sequence -> also auto-infers B/A
        code_null, body_null = _http_json(
            f"{base_url}/api/v1/jobs",
            method="POST",
            body={
                "job_id": "infer-null-02",
                "parental_pdb_base64": pdb_b64,
                "design_chain": None,
                "target_chain": None,
                "target_sequence": BCMA_36,
            },
        )
        self.assertEqual(code_null, 202, body_null)
        self.assertEqual(body_null["params"]["design_chain"], "B")
        self.assertEqual(body_null["params"]["target_chain"], "A")

        # 3) Swapped explicit chains with target_sequence -> 422 fail-fast & no orphan job dir
        code_swap, body_swap = _http_json(
            f"{base_url}/api/v1/jobs",
            method="POST",
            body={
                "job_id": "swap-rejected-03",
                "parental_pdb_base64": pdb_b64,
                "design_chain": "A",
                "target_chain": "B",
                "target_sequence": BCMA_36,
            },
        )
        self.assertEqual(code_swap, 422, body_swap)
        self.assertEqual(body_swap["error"]["code"], "INVALID_CHAIN_RESOLUTION")
        self.assertIn("Chain swap detected", body_swap["error"]["message"])
        self.assertFalse((dep.output_dir / "swap-rejected-03").exists())


if __name__ == "__main__":
    unittest.main()
