"""Unit tests for Phase 1 Boltz, AlphaFold, and scoring shell migrations."""

from pathlib import Path
import tempfile
import unittest

from carpnn.legacy import alphafold, boltz, scoring
from carpnn.legacy.runtime import CommandResult, LegacyRuntimeConfig


ROOT = Path(__file__).resolve().parents[1]


class LegacyWorkflowsTest(unittest.TestCase):
    def setUp(self):
        self.recorded = []

        def fake_runner(cmd, cwd=None, env=None):
            self.recorded.append((list(cmd), cwd, dict(env or {})))
            return CommandResult(args=tuple(cmd), returncode=0)

        self.runner = fake_runner
        self.cfg = LegacyRuntimeConfig(
            carpnn_dir=ROOT,
            carpnn_python="/env/carpnn/bin/python",
            boltz_path="/env/Boltz-2/.venv/bin/boltz",
            boltz_cache=Path("/env/Boltz-2/.boltz-cache"),
            rosetta_python="/env/carpnn/worker-venv/bin/python",
            dalphaball_path=Path("/env/carpnn/bin/DAlphaBall.gcc"),
            dssp_path=Path("/env/carpnn/bin/dssp"),
            rfdaa_af2_python="/env/mlfold/bin/python",
            rfdaa_af2_py=ROOT / "public" / "heme_binder_diffusion" / "scripts" / "af2" / "af2.py",
        )

    def test_boltz_02_through_05b_commands_and_skip_logic(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            csv_file = tmp_path / "colabfold_table.csv"
            csv_file.write_text("id,sequence\nx__t,AAA:BBB\n", encoding="utf-8")
            msa_dir = tmp_path / "msa"
            yaml_dir = tmp_path / "yamls"
            chunk_dir = tmp_path / "chunks"
            (chunk_dir / "chunk_1").mkdir(parents=True)
            (chunk_dir / "chunk_2").mkdir(parents=True)
            pred_dir = tmp_path / "preds"
            existing_pred = pred_dir / "chunk_1" / "boltz_results_chunk_1" / "predictions" / "design1"
            existing_pred.mkdir(parents=True)
            (existing_pred / "design1_model_0.pdb").write_text("END\n", encoding="utf-8")

            boltz.generate_local_msa(csv_file, msa_dir, config=self.cfg, runner=self.runner)
            boltz.prep_boltz_yamls(msa_dir, csv_file, yaml_dir, config=self.cfg, runner=self.runner)
            boltz.prep_boltz_yamls_multimer(msa_dir, yaml_dir, csv_file, config=self.cfg, runner=self.runner)
            boltz.split_boltz_yamls(yaml_dir / "input_yamls", chunk_dir, 2, config=self.cfg, runner=self.runner)
            batch_res = boltz.run_boltz_local_msa_batch(chunk_dir, pred_dir, config=self.cfg, runner=self.runner)
            boltz.run_boltz_msa_server(chunk_dir / "chunk_2", pred_dir / "online", config=self.cfg, runner=self.runner)

            self.assertEqual(self.recorded[0][0][0], "singularity")
            self.assertIn("colabfold_search", self.recorded[0][0])
            self.assertIn("generate_yaml.py", self.recorded[1][0][1])
            self.assertIn("generate_yaml_multimer.py", self.recorded[2][0][1])
            self.assertIn("-colabfold", self.recorded[2][0])
            self.assertIn("split_dir.py", self.recorded[3][0][1])
            # chunk_1 skipped due to existing non-empty predictions dir; chunk_2 executed.
            self.assertEqual(batch_res[0][0], "chunk_1")
            self.assertIsNone(batch_res[0][1])
            self.assertEqual(batch_res[1][0], "chunk_2")
            self.assertIsNotNone(batch_res[1][1])
            boltz_cmd = self.recorded[4][0]
            self.assertEqual(boltz_cmd[boltz_cmd.index("--recycling_steps") + 1], "10")
            self.assertEqual(boltz_cmd[boltz_cmd.index("--diffusion_samples") + 1], "5")
            self.assertIn("--write_full_pae", boltz_cmd)
            self.assertNotIn("--use_msa_server", boltz_cmd)
            self.assertIn("--use_msa_server", self.recorded[5][0])

    def test_scoring_06_through_10_and_alphafold_batch(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            pred_sub = tmp_path / "boltz_predictions" / "chunk_1" / "boltz_results_chunk_1" / "predictions" / "d1"
            pred_sub.mkdir(parents=True)
            (pred_sub / "d1_model_0.pdb").write_text("END\n", encoding="utf-8")
            (pred_sub / "pae_d1_model_0.npz").write_bytes(b"npz")
            (pred_sub / "d1_model_missing_pae.pdb").write_text("END\n", encoding="utf-8")

            scoring.run_ipsae_batch(tmp_path / "boltz_predictions", config=self.cfg, runner=self.runner)
            scoring.run_pae_batch(tmp_path / "boltz_predictions", config=self.cfg, runner=self.runner)
            scoring.run_rosetta_batch(
                tmp_path / "boltz_predictions", binder_chain="A", no_relax=True, config=self.cfg, runner=self.runner
            )
            scoring.run_rmsd(tmp_path / "rmsd_in.csv", tmp_path / "rmsd_out.csv", config=self.cfg, runner=self.runner)
            agg_res = scoring.aggregate_boltz_outputs(
                tmp_path / "boltz_predictions", tmp_path / "agg", config=self.cfg, runner=self.runner
            )

            # ipSAE only invoked for PDB with matching pae_*.npz
            self.assertEqual(len(self.recorded), 5)
            self.assertIn("ipsae_modified.py", self.recorded[0][0][1])
            self.assertIn("calculate_pae.py", self.recorded[1][0][1])
            self.assertIn("bindcraft_utils.py", self.recorded[2][0][1])
            self.assertEqual(self.recorded[2][0][0], self.cfg.rosetta_python)
            self.assertEqual(self.recorded[2][2]["CARPNN_DALPHABALL_PATH"], str(self.cfg.dalphaball_path))
            self.assertEqual(self.recorded[2][2]["CARPNN_DSSP_PATH"], str(self.cfg.dssp_path))
            self.assertIn("-no_relax", self.recorded[2][0])
            self.assertIn("--compute_monomer_rmsd", self.recorded[3][0])
            self.assertEqual(agg_res[0][0], "chunk_1")
            self.assertIn("aggregate_boltz_outputs.py", self.recorded[4][0][1])

            fasta_dir = tmp_path / "fastas"
            fasta_dir.mkdir()
            (fasta_dir / "part_1.fasta").write_text(">a\nAAA\n", encoding="utf-8")
            (fasta_dir / "part_2.fasta").write_text(">b\nBBB\n", encoding="utf-8")
            af_res = alphafold.run_alphafold_monomer_batch(fasta_dir, tmp_path / "af_out", config=self.cfg, runner=self.runner)
            self.assertEqual([name for name, _ in af_res], ["part_1", "part_2"])
            self.assertEqual(self.recorded[-1][1], tmp_path / "af_out" / "part_2")
            self.assertIn("--af-nrecycles", self.recorded[-1][0])


if __name__ == "__main__":
    unittest.main()
