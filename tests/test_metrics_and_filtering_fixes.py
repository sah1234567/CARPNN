"""Unit tests verifying Phase 2 fixes for BUG-01, BUG-02, BUG-03, BUG-04, BUG-05, BUG-06."""

import json
from pathlib import Path
import unittest

try:
    import numpy as np
    import pandas as pd
except ImportError:  # pragma: no cover
    pd = None


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FILTERS_PATH = ROOT / "filters" / "Boltz1_default_filters.json"


def _make_complete_long_df(
    *,
    prediction_name: str = "d1__BCMA",
    dg_vals=( -40.0, -38.0, -36.0, -39.0, -37.0 ),
    dg_dsasa_vals=( -2.0, -2.0, -2.0, -2.0, -2.0 ),
    k_count: int = 1,
    monomer_rmsd: float = 1.5,
    binder_plddt: float = 0.92,
    monomer_lddt: float = 91.0,
    hotspot_rmsd: float = 2.0,
    uppercase_pae: bool = True,
):
    rows = []
    aa_dict = {aa: 0 for aa in "ACDEFGHIKLMNPQRSTVWY"}
    aa_dict["K"] = k_count
    aa_dict["M"] = 1
    for m in range(5):
        row = {
            "prediction_name": prediction_name,
            "pdb_model_name": f"{prediction_name}_model_{m}",
            "confidence_score": 0.92,
            "ptm": 0.85,
            "iptm": 0.82,
            "ligand_iptm": 0.0,
            "protein_iptm": 0.82,
            "complex_plddt": 0.90,
            "complex_iplddt": 0.88,
            "complex_pde": 0.5,
            "complex_ipde": 0.7,
            "chains_ptm_0": 0.91,
            "chains_ptm_1": 0.86,
            "pair_chains_iptm_0_0": 0.91,
            "pair_chains_iptm_0_1": 0.82,
            "pair_chains_iptm_1_0": 0.81,
            "pair_chains_iptm_1_1": 0.86,
            "Binder_pLDDT": binder_plddt,
            "ipSAE": 0.89,
            "ipSAE_d0chn": 0.91,
            "ipSAE_d0dom": 0.91,
            "ipTM_af": 0.88,
            "ipTM_d0chn": 0.90,
            "pDockQ": 0.45,
            "pDockQ2": 0.82,
            "LIS": 0.78,
            "pae_all": 2.5,
            "pae_interaction": 4.0,
            "i_pLDDT": 0.90,
            "ss_pLDDT": 0.91,
            "Unrelaxed_Clashes": 0,
            "Relaxed_Clashes": 0,
            "Binder_Energy_Score": -120.0,
            "Surface_Hydrophobicity": 0.25,
            "ShapeComplementarity": 0.70,
            "PackStat": 0.65,
            "dG": dg_vals[m],
            "dSASA": 1500.0,
            "dG/dSASA": dg_dsasa_vals[m],
            "Interface_SASA_%": 35.0,
            "Interface_Hydrophobicity": 55.0,
            "n_InterfaceResidues": 16,
            "n_InterfaceHbonds": 6,
            "InterfaceHbondsPercentage": 37.5,
            "n_InterfaceUnsatHbonds": 2,
            "InterfaceUnsatHbondsPercentage": 12.5,
            "InterfaceAAs": str(aa_dict),
            "Interface_Helix%": 80.0,
            "Interface_BetaSheet%": 0.0,
            "Interface_Loop%": 20.0,
            "Binder_Helix%": 80.0,
            "Binder_BetaSheet%": 0.0,
            "Binder_Loop%": 20.0,
            "binder_complex_monomer_rmsd": monomer_rmsd,
            "monomer_lDDT": monomer_lddt,
            "binder_complex_backbone_target_aligned_rmsd": hotspot_rmsd,
            "target_complex_backbone_rmsd": 0.8,
            "parental_binder_backbone_rmsd": 0.6,
            "Binder_pTM": 0.84,
            "Binder_pAE": 3.2,
        }
        if uppercase_pae:
            row["pae_chain_A"] = 1.8
            row["pae_chain_B"] = 2.1
        else:
            row["pae_chain_a"] = 1.8
            row["pae_chain_b"] = 2.1
        rows.append(row)
    return pd.DataFrame(rows)


@unittest.skipIf(pd is None, "pandas not installed in this interpreter")
class MetricsAndFilteringFixesTest(unittest.TestCase):
    def setUp(self):
        from carpnn import metrics

        self.metrics = metrics
        self.default_filters = json.loads(DEFAULT_FILTERS_PATH.read_text(encoding="utf-8"))

    def test_bug01_bug02_bug03_bug04_bug05_all_61_enabled_keys_evaluated(self):
        # BUG-01: Uppercase pae_chain_A/B works cleanly without KeyError
        long_df = _make_complete_long_df(uppercase_pae=True)
        wide = self.metrics.boltz_to_wide_metrics_df(long_df)

        # BUG-02: Average_dG must be exact mean of dG (-38.0), NOT mixed with dG/dSASA (-20.0)!
        self.assertAlmostEqual(float(wide.loc[0, "Average_dG"]), -38.0, places=6)
        self.assertIn("Average_dG/dSASA", wide.columns)
        self.assertAlmostEqual(float(wide.loc[0, "Average_dG/dSASA"]), -2.0, places=6)

        # BUG-03: Average_InterfaceAAs must be parsed dict (not `{}`), with exact AA averages!
        avg_aas = wide.loc[0, "Average_InterfaceAAs"]
        self.assertIsInstance(avg_aas, dict)
        self.assertAlmostEqual(avg_aas["K"], 1.0, places=6)
        self.assertAlmostEqual(avg_aas["M"], 1.0, places=6)

        # BUG-04 & BUG-05: All 61 enabled top-level keys present & passing
        filtered = self.metrics.apply_filters_strict(wide, self.default_filters)
        self.assertEqual(filtered.loc[0, "missing_required_count"], 0)
        self.assertEqual(filtered.loc[0, "unmet_conditions_length"], 0)
        self.assertTrue(bool(filtered.loc[0, "passed_filters"]))

        # Verify BUG-03 enforcement: K=5 > 3 MUST fail Average_InterfaceAAs_K!
        bad_k = self.metrics.boltz_to_wide_metrics_df(_make_complete_long_df(k_count=5))
        bad_k_f = self.metrics.apply_filters_strict(bad_k, self.default_filters)
        self.assertIn("Average_InterfaceAAs_K", bad_k_f.loc[0, "unmet_conditions"])
        self.assertFalse(bool(bad_k_f.loc[0, "passed_filters"]))

        # Verify BUG-04 enforcement: monomer_RMSD=5.0 > 3.5 MUST fail all 6 monomer_RMSD keys!
        bad_rmsd = self.metrics.boltz_to_wide_metrics_df(_make_complete_long_df(monomer_rmsd=5.0))
        bad_rmsd_f = self.metrics.apply_filters_strict(bad_rmsd, self.default_filters)
        for prefix in ["Average", "1", "2", "3", "4", "5"]:
            self.assertIn(f"{prefix}_monomer_RMSD", bad_rmsd_f.loc[0, "unmet_conditions"])

    def test_bug06_missing_or_nan_required_metrics_never_silently_pass(self):
        long_df = _make_complete_long_df()
        long_df = long_df.drop(columns=["Binder_pLDDT"])
        long_df.loc[0, "dG"] = np.nan
        wide = self.metrics.boltz_to_wide_metrics_df(long_df)
        filtered = self.metrics.apply_filters_strict(wide, self.default_filters)
        missing = set(filtered.loc[0, "missing_required_conditions"])
        self.assertIn("Average_Binder_pLDDT", missing)
        self.assertIn("1_Binder_pLDDT", missing)
        self.assertIn("1_dG", missing)
        self.assertFalse(bool(filtered.loc[0, "passed_filters"]))

    def test_legacy_lowercase_pae_columns_still_supported(self):
        long_df = _make_complete_long_df(uppercase_pae=False)
        wide = self.metrics.boltz_to_wide_metrics_df(long_df)
        self.assertAlmostEqual(float(wide.loc[0, "Average_pae_chain_A"]), 1.8, places=6)
        self.assertAlmostEqual(float(wide.loc[0, "Average_pae_chain_B"]), 2.1, places=6)

    def test_missing_dict_key_is_independent_of_other_rows_and_distinct_from_zero(self):
        rows = pd.DataFrame({
            "prediction_name": ["partial", "zero"],
            "pdb_model_name": ["partial_model_0", "zero_model_0"],
            "InterfaceAAs": ["{'M': 1}", "{'M': 1, 'K': 0}"],
        })
        key = "Average_InterfaceAAs"
        rules = {key: self.default_filters[key]}
        for frame in (rows.iloc[:1], rows, rows.iloc[::-1]):
            wide = self.metrics.boltz_to_wide_metrics_df(frame)
            checked = self.metrics.apply_filters_strict(wide, rules).set_index("prediction_name")
            self.assertEqual(checked.at["partial", key], {"M": 1.0})
            self.assertEqual(checked.at["partial", "missing_required_conditions"], [key + "_K"])
            self.assertFalse(checked.at["partial", "passed_filters"])
            if "zero" in checked.index:
                self.assertEqual(checked.at["zero", key]["K"], 0)
                self.assertTrue(checked.at["zero", "passed_filters"])

    def test_dict_average_requires_valid_values_from_every_model(self):
        for bad in ({}, {"M": 1}, {"K": None}, {"K": np.nan}, {"K": "bad"}, "invalid", None):
            with self.subTest(bad=bad):
                frame = pd.DataFrame({"a": [{"K": 2, "M": 1}], "b": [bad]})
                avg = self.metrics.average_dicts_across_columns_exact(frame, ["a", "b"]).iloc[0]
                self.assertNotIn("K", avg or {})
        frame = pd.DataFrame({"a": [{"K": 2, "M": 1}], "b": [{"K": 0}]})
        avg = self.metrics.average_dicts_across_columns_exact(frame, ["a", "b"]).iloc[0]
        self.assertEqual(avg, {"K": 1.0})

    def test_optional_conditions_distinguish_missing_and_below_threshold(self):
        frame = pd.DataFrame({
            "Average_ipSAE": [0.5, 0.4, np.nan, np.inf, -np.inf, 0.6],
            "binder_seq_net_charge": [0, 0, 0, 0, 0, 1],
        })
        checked = self.metrics.apply_filters_strict(frame, {}, min_ipsae=0.5, max_net_charge=0)
        self.assertEqual(checked["selected_for_delivery"].tolist(), [True, False, False, False, False, False])
        self.assertEqual(checked["missing_required_count"].tolist(), [0, 0, 1, 1, 1, 0])
        self.assertTrue(checked.at[1, "passed_filters"])
        self.assertTrue(checked.at[5, "passed_filters"])
        for idx in (2, 3, 4):
            self.assertEqual(checked.at[idx, "missing_required_conditions"], ["Average_ipSAE"])


if __name__ == "__main__":
    unittest.main()
