"""Verify BUG-09 fix in workflows/Boltz/bindcraft_utils.py."""

from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "workflows" / "Boltz" / "bindcraft_utils.py"


class BindCraftUtilsCompatTest(unittest.TestCase):
    def test_no_hardcoded_hpc_paths_and_docking_partners_compat(self):
        src = SCRIPT.read_text(encoding="utf-8")
        self.assertNotIn("/data1/lareauc/users/chuh/softwares/BindCraft", src)
        self.assertIn("DockingPartners", src)
        self.assertNotIn("BINDCRAFT_DIR", src)
        self.assertIn("CARPNN_DALPHABALL_PATH", src)
        self.assertIn("CARPNN_DSSP_PATH", src)
        self.assertIn("-dalphaball", src)
        self.assertIn("-dssp", src)


if __name__ == "__main__":
    unittest.main()
