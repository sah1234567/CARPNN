"""Unit tests for Phase 2 fixes to calculate_pae.py, aggregate_boltz_outputs.py, and calculate_rmsd.py."""

import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

try:
    import numpy as np
    import pandas as pd
    from Bio.PDB import PDBParser  # noqa: F401
    HAS_BIO = True
except ImportError:  # pragma: no cover
    HAS_BIO = False


ROOT = Path(__file__).resolve().parents[1]


def _load_module(name: str, rel_path: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel_path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def _write_minimal_pdb(path: Path, chains: dict[str, int]) -> None:
    lines = []
    atom_id = 1
    for chain_idx, (chain_id, n_res) in enumerate(chains.items()):
        for r in range(1, n_res + 1):
            x = float(r * 3.8)
            y = float(chain_idx * 10.0)
            z = 0.0
            lines.append(
                f"ATOM  {atom_id:5d}  CA  ALA {chain_id}{r:4d}    {x:8.3f}{y:8.3f}{z:8.3f}  1.00 90.00           C  "
            )
            atom_id += 1
        lines.append("TER")
    lines.append("END")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


@unittest.skipIf(not HAS_BIO, "biopython/numpy/pandas not installed in this interpreter")
class UpstreamScriptFixesTest(unittest.TestCase):
    def test_calculate_pae_handles_monomer_and_custom_chains(self):
        mod = _load_module("calculate_pae", "workflows/Boltz/calculate_pae.py")
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            mono_pdb = tmp_path / "mono.pdb"
            _write_minimal_pdb(mono_pdb, {"A": 4})
            pae_npz = tmp_path / "pae_mono.npz"
            np.savez(pae_npz, pae=np.full((4, 4), 2.5, dtype=np.float32))

            res = mod.extract_boltz_pae(str(mono_pdb), str(pae_npz))
            self.assertAlmostEqual(res["pae_all"], 2.5, places=4)
            self.assertAlmostEqual(res["pae_chain_A"], 2.5, places=4)
            self.assertNotIn("pae_interaction", res)

            # Custom chains C (binder) and D (target)
            cd_pdb = tmp_path / "cd.pdb"
            _write_minimal_pdb(cd_pdb, {"C": 3, "D": 2})
            pae_cd = np.ones((5, 5), dtype=np.float32)
            pae_cd[:3, 3:] = 6.0
            pae_cd[3:, :3] = 8.0
            pae_cd_npz = tmp_path / "pae_cd.npz"
            np.savez(pae_cd_npz, pae=pae_cd)
            res_cd = mod.extract_boltz_pae(str(cd_pdb), str(pae_cd_npz), binder_chain="C", target_chain="D")
            self.assertAlmostEqual(res_cd["pae_interaction"], 7.0, places=4)

    def test_aggregate_extracts_binder_plddt_and_handles_missing_pae_json(self):
        mod = _load_module("aggregate_boltz_outputs", "workflows/Boltz/aggregate_boltz_outputs.py")
        with tempfile.TemporaryDirectory() as tmp:
            pred_dir = Path(tmp) / "predictions"
            sample_dir = pred_dir / "d1__T"
            sample_dir.mkdir(parents=True)
            pdb = sample_dir / "d1__T_model_0.pdb"
            _write_minimal_pdb(pdb, {"A": 3, "B": 2})
            (sample_dir / "confidence_d1__T_model_0.json").write_text(
                json.dumps({"confidence_score": 0.9, "ptm": 0.8, "iptm": 0.85, "complex_plddt": 0.88}),
                encoding="utf-8",
            )
            pae = np.full((5, 5), 3.0, dtype=np.float32)
            np.savez(sample_dir / "pae_d1__T_model_0.npz", pae=pae)
            plddt = np.array([0.90, 0.92, 0.94, 0.60, 0.60], dtype=np.float32)
            np.savez(sample_dir / "plddt_d1__T_model_0.npz", plddt=plddt)

            # Note: NO pae_*.json and NO ipsae files exist — previously crashed in pd.concat!
            df = mod.load_boltz(str(pred_dir), binder_chain="A")
            self.assertEqual(len(df), 1)
            self.assertAlmostEqual(float(df.loc[0, "Binder_pLDDT"]), 0.92, places=4)
            self.assertAlmostEqual(float(df.loc[0, "pae_interaction"]), 3.0, places=4)

    def test_calculate_rmsd_error_fallback_keys_and_monomer_chain(self):
        mod = _load_module("calculate_rmsd", "workflows/Boltz/calculate_rmsd.py")
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            complex_pdb = tmp_path / "complex.pdb"
            monomer_pdb = tmp_path / "monomer.pdb"
            _write_minimal_pdb(complex_pdb, {"A": 5, "B": 4})
            _write_minimal_pdb(monomer_pdb, {"A": 5})

            df = pd.DataFrame(
                [
                    {"binder_path": str(complex_pdb), "monomer_pdb": str(monomer_pdb), "parental_pdb": str(complex_pdb)},
                    {"binder_path": str(tmp_path / "missing.pdb"), "monomer_pdb": str(monomer_pdb), "parental_pdb": str(complex_pdb)},
                ]
            )
            out = mod.compute_rmsd_table(
                df,
                pred_col="binder_path",
                monomer_col="monomer_pdb",
                backbone_col="parental_pdb",
                compute_monomer_rmsd=True,
                compute_target_rmsd=True,
                compute_hotspot_rmsd=True,
                compute_parental_binder_rmsd=True,
            )
            self.assertIn("binder_complex_monomer_rmsd", out.columns)
            self.assertIn("binder_complex_backbone_target_aligned_rmsd", out.columns)
            self.assertIn("target_complex_backbone_rmsd", out.columns)
            self.assertIn("parental_binder_backbone_rmsd", out.columns)
            self.assertNotIn("monomer_rmsd", out.columns)
            self.assertNotIn("hotspot_rmsd", out.columns)
            self.assertAlmostEqual(float(out.loc[0, "binder_complex_monomer_rmsd"]), 0.0, places=3)
            self.assertTrue(pd.isna(out.loc[1, "binder_complex_monomer_rmsd"]))


if __name__ == "__main__":
    unittest.main()
