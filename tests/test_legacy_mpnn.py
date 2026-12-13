"""Unit tests for Phase 1 LigandMPNN/SolubleMPNN migration."""

from pathlib import Path
import tempfile
import unittest

try:
    import pandas as pd
except ImportError:  # pragma: no cover
    pd = None

from carpnn.legacy.runtime import CommandResult, LegacyRuntimeConfig


ROOT = Path(__file__).resolve().parents[1]


@unittest.skipIf(pd is None, "pandas not installed in this interpreter")
class LegacyMPNNTest(unittest.TestCase):
    def setUp(self):
        from carpnn.legacy import mpnn

        self.mpnn = mpnn
        self.recorded = []

        def fake_runner(cmd, cwd=None, env=None):
            self.recorded.append((list(cmd), cwd, dict(env or {})))
            return CommandResult(args=tuple(cmd), returncode=0)

        self.runner = fake_runner
        self.cfg = LegacyRuntimeConfig(
            carpnn_dir=ROOT,
            carpnn_python="/env/carpnn/bin/python",
            ligandmpnn_dir=Path("/env/LigandMPNN"),
            ligandmpnn_python="/env/LigandMPNN/.venv/bin/python",
            solublempnn_checkpoint=Path("/env/SolubleMPNN/solublempnn_v_48_020.pt"),
        )

    def test_soluble_mpnn_modes_match_upstream_shell_flags(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            pdb = tmp_path / "parent.pdb"
            iface = tmp_path / "iface.jsonl"
            pdb.write_text("END\n", encoding="utf-8")
            iface.write_text('{"parent.pdb": "A1 A2"}\n', encoding="utf-8")

            for mode, expected_flag in [
                ("all", None),
                ("interface", "--redesigned_residues_multi"),
                ("noninterface", "--fixed_residues_multi"),
            ]:
                self.recorded.clear()
                out_dir = tmp_path / f"out_{mode}"
                self.mpnn.run_soluble_mpnn(
                    mode,
                    pdb,
                    iface,
                    f"_{mode}_redesigned",
                    out_dir,
                    config=self.cfg,
                    runner=self.runner,
                )
                self.assertTrue((out_dir / "input" / "parent.pdb").exists())
                self.assertTrue((out_dir / "input" / "iface.jsonl").exists())
                self.assertTrue((out_dir / "run_arguments.txt").exists())
                cmd = self.recorded[0][0]
                self.assertEqual(cmd[:2], ["/env/LigandMPNN/.venv/bin/python", str(Path("/env/LigandMPNN/run.py"))])
                self.assertIn("--seed", cmd)
                self.assertEqual(cmd[cmd.index("--seed") + 1], "1")
                self.assertEqual(cmd[cmd.index("--temperature") + 1], "0.4")
                self.assertEqual(cmd[cmd.index("--omit_AA") + 1], "C")
                self.assertEqual(cmd[cmd.index("--batch_size") + 1], "5")
                self.assertEqual(cmd[cmd.index("--number_of_batches") + 1], "1")
                if expected_flag is None:
                    self.assertNotIn("--redesigned_residues_multi", cmd)
                    self.assertNotIn("--fixed_residues_multi", cmd)
                else:
                    self.assertIn(expected_flag, cmd)

    def test_prepare_mpnn_colabfold_table_matches_official_example_exact(self):
        base = ROOT / "examples" / "02_lead_candidate_mutagenized" / "evolved_sequences"
        specs = [
            (
                base / "all_redesigned" / "seqs" / "BCMA_l54_s662851_mpnn3_model2_chain_swapped_all_redesigned.fa",
                "all",
            ),
            (
                base / "interface_redesigned" / "seqs" / "BCMA_l54_s662851_mpnn3_model2_chain_swapped_interface_redesigned.fa",
                "int",
            ),
            (
                base / "noninterface_redesigned" / "seqs" / "BCMA_l54_s662851_mpnn3_model2_chain_swapped_non_interface_redesigned.fa",
                "nonint",
            ),
        ]
        combined_df, colab_df = self.mpnn.prepare_mpnn_colabfold_table(
            specs, name_prefix="BCMA", target_name="BCMA"
        )
        expected = pd.read_csv(
            ROOT / "examples" / "03_lead_mutagenesis_boltz_refolded" / "input_tables" / "colabfold_table.csv"
        )
        self.assertEqual(len(combined_df), 16)
        self.assertEqual(colab_df.to_dict("records"), expected.to_dict("records"))


if __name__ == "__main__":
    unittest.main()
