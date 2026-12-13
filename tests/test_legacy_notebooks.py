"""Unit & golden equivalence tests for Phase 1 notebook and pipeline migration."""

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
class LegacyNotebooksEquivalenceTest(unittest.TestCase):
    def setUp(self):
        from carpnn.legacy import mpnn, notebooks, pipeline

        self.mpnn = mpnn
        self.notebooks = notebooks
        self.pipeline = pipeline

    def test_bindcraft_to_boltz_matches_official_example_exact(self):
        ex01 = ROOT / "examples" / "01_bindcraft_boltz_refolded"
        agg_dir = ex01 / "predictions" / "boltz_predictions_aggregated"
        colab_csv = ex01 / "input_tables" / "colabfold_table.csv"
        af2_dir = ex01 / "predictions" / "af2_monomers"
        rmsd_csv = ex01 / "input_tables" / "rmsd_table_monomer.csv"

        combined = self.notebooks.load_aggregated_boltz_tables(agg_dir, colab_csv)
        af2_df = self.notebooks.load_af2_monomer_dir(af2_dir)
        # Example rmsd_table_monomer.csv stores HPC monomer_pdb paths; align via filename stem as in notebook.
        rmsd_monomer = pd.read_csv(rmsd_csv)
        rmsd_monomer["monomer_key"] = rmsd_monomer["monomer_pdb"].apply(lambda p: Path(p).name)
        af2_df["monomer_key"] = af2_df["monomer_pdb"].apply(lambda p: Path(p).name)
        rmsd_monomer = rmsd_monomer.rename(columns={"binder_complex_monomer_rmsd": "binder_monomer_RMSD"})
        rmsd_merged = rmsd_monomer.merge(af2_df, on="monomer_key")
        rmsd_sub = rmsd_merged[["pdb_model_name", "lDDT", "binder_monomer_RMSD"]].rename(
            columns={"lDDT": "monomer_lDDT"}
        )
        merged = combined.merge(rmsd_sub, on="pdb_model_name", how="left")

        wide = self.notebooks.boltz_to_bindcraft_df(merged, include_rmsd=True)
        wide["binder_name"] = wide["prediction_name"].apply(lambda x: x.split("__")[0])
        wide = wide.merge(combined[["binder_name", "chain_a_seq"]].drop_duplicates(), on="binder_name")
        wide = self.notebooks.apply_bindcraft_filter(
            wide, json_filters_path=ROOT / "filters" / "Boltz1_default_filters.json"
        )
        filtered = self.notebooks.filter_bindcraft_to_boltz_posthoc(wide)

        expected = pd.read_csv(ex01 / "final_report" / "BCMABinders.tsv", sep="\t")
        self.assertEqual(filtered["prediction_name"].tolist(), expected["prediction_name"].tolist())
        # Verify exact preservation of upstream Average_dG and Average_InterfaceAAs in Phase 1.
        for pred_name in expected["prediction_name"]:
            got_row = filtered[filtered["prediction_name"] == pred_name].iloc[0]
            exp_row = expected[expected["prediction_name"] == pred_name].iloc[0]
            self.assertAlmostEqual(float(got_row["Average_dG"]), float(exp_row["Average_dG"]), places=6)
            self.assertAlmostEqual(float(got_row["Average_ipSAE"]), float(exp_row["Average_ipSAE"]), places=6)
            self.assertEqual(str(got_row["Average_InterfaceAAs"]), str(exp_row["Average_InterfaceAAs"]))

    def test_lead_optimization_matches_official_example_exact(self):
        ex03 = ROOT / "examples" / "03_lead_mutagenesis_boltz_refolded"
        ex04 = ROOT / "examples" / "04_final_selection"
        agg_dir = ex03 / "predictions" / "boltz_predictions_aggregated"
        colab_csv = ex03 / "input_tables" / "colabfold_table.csv"
        af2_dir = ex03 / "predictions" / "af2_monomers"
        rmsd_csv = ex03 / "input_tables" / "rmsd_table_monomer.csv"

        combined = self.notebooks.load_aggregated_boltz_tables(agg_dir, colab_csv)
        af2_df = self.notebooks.load_af2_monomer_dir(af2_dir)
        rmsd_monomer = pd.read_csv(rmsd_csv)
        rmsd_monomer["monomer_key"] = rmsd_monomer["monomer_pdb"].apply(lambda p: Path(p).name)
        af2_df["monomer_key"] = af2_df["monomer_pdb"].apply(lambda p: Path(p).name)
        rmsd_monomer = rmsd_monomer.rename(columns={"binder_complex_monomer_rmsd": "binder_monomer_RMSD"})
        rmsd_merged = rmsd_monomer.merge(af2_df, on="monomer_key")
        rmsd_sub = rmsd_merged[["pdb_model_name", "lDDT", "binder_monomer_RMSD"]].rename(
            columns={"lDDT": "monomer_lDDT"}
        )
        merged = combined.merge(rmsd_sub, on="pdb_model_name", how="left")

        wide = self.notebooks.boltz_to_bindcraft_df(merged, include_rmsd=True)
        wide["binder_name"] = wide["prediction_name"].apply(lambda x: x.split("__")[0])
        wide = wide.merge(combined[["binder_name", "chain_a_seq"]].drop_duplicates(), on="binder_name")
        parental = "BCMA_all_wildtype__BCMA"
        og_seq = wide[wide["prediction_name"] == parental]["chain_a_seq"].item()
        wide["binder_seq_net_charge"] = wide["chain_a_seq"].apply(self.notebooks.net_charge)
        wide["hamming_to_wildtype"] = wide["chain_a_seq"].apply(lambda x: self.mpnn.hamming_distance(x, og_seq))
        wide = self.notebooks.apply_bindcraft_filter(
            wide, json_filters_path=ROOT / "filters" / "Boltz1_default_filters.json"
        )
        filtered = self.notebooks.filter_lead_optimization_posthoc(wide, parental)

        expected = pd.read_csv(ex04 / "BCMAEvolvedBinders.tsv", sep="\t")
        # Upstream Cell 49 did not include parental via OR bug; parental was included because it passed filters itself.
        self.assertEqual(filtered["prediction_name"].tolist(), expected["prediction_name"].tolist())
        for pred_name in expected["prediction_name"]:
            got_row = filtered[filtered["prediction_name"] == pred_name].iloc[0]
            exp_row = expected[expected["prediction_name"] == pred_name].iloc[0]
            self.assertAlmostEqual(float(got_row["Average_dG"]), float(exp_row["Average_dG"]), places=6)
            self.assertEqual(int(got_row["hamming_to_wildtype"]), int(exp_row["hamming_to_wildtype"]))
            self.assertEqual(str(got_row["Average_InterfaceAAs"]), str(exp_row["Average_InterfaceAAs"]))

    def test_uppercase_pae_columns_reproduce_upstream_keyerror(self):
        # Upstream calculate_pae.py emits pae_chain_A/pae_chain_B; Phase 1 preserves KeyError.
        df = pd.DataFrame(
            [
                {
                    "prediction_name": "d1__BCMA",
                    "pdb_model_name": "d1__BCMA_model_0",
                    "pae_all": 2.0,
                    "pae_chain_A": 1.0,
                    "pae_chain_B": 1.5,
                    "pae_interaction": 3.0,
                }
            ]
        )
        with self.assertRaises(KeyError) as ctx:
            self.notebooks.boltz_to_bindcraft_df(df, include_rmsd=False)
        self.assertIn("pae_chain_a", str(ctx.exception))

    def test_wrapper_step_ordering_and_optional_monomer_flag(self):
        recorded = []

        def fake_runner(cmd, cwd=None, env=None):
            recorded.append(list(cmd))
            return CommandResult(args=tuple(cmd), returncode=0)

        cfg = LegacyRuntimeConfig(
            carpnn_dir=ROOT,
            carpnn_python="/env/python",
            boltz_path="/env/boltz",
            bindcraft_python="/env/bc_python",
        )
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            csv_file = tmp_path / "in.csv"
            csv_file.write_text("id,sequence\na__b,AAA:BBB\n", encoding="utf-8")
            (tmp_path / "out" / "boltz_inputs" / "input_yamls_chunked" / "chunk_1").mkdir(parents=True)
            self.pipeline.run_boltz_step_02_05(csv_file, tmp_path / "out", 1, mode="pair", config=cfg, runner=fake_runner)
            self.assertEqual(recorded[0][0], "singularity")
            self.assertIn("generate_yaml.py", recorded[1][1])
            self.assertIn("split_dir.py", recorded[2][1])
            self.assertEqual(recorded[3][0], "/env/boltz")


if __name__ == "__main__":
    unittest.main()
