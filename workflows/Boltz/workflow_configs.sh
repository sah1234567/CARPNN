## Path to ColabFold SIF
SIF_PATH="/data1/lareauc/shared_resources/colabfold_sif/colabfold_1.5.5-cuda12.2.2.sif"
## Path to ColabFold database
DB_FOLDER="/data1/lareauc/shared_resources/colabfold_db"

PYTHON_PATH="/data1/lareauc/users/chuh/miniconda3/envs/pdtk_general/bin/python" # Any environment with Biopython will do
BOLTZ_YAML_PY="/data1/lareauc/users/chuh/softwares/binder_scripts/pipeline_module/Boltz1/generate_yaml.py"

PYTHON_PATH="/data1/lareauc/users/chuh/miniconda3/envs/pdtk_general/bin/python" # Any environment with Biopython will do
SPLIT_DIR_PY="/data1/lareauc/users/chuh/softwares/binder_scripts/pipeline_module/Boltz1/split_dir.py"

BOLTZ_PATH="/data1/lareauc/users/chuh/miniconda3/envs/boltz2/bin/boltz"

BOLTZ_RUN_SCRIPT="/data1/lareauc/users/chuh/softwares/binder_scripts/pipeline_module/Boltz1/05_run_boltz_with_local_msa.sh"

PYTHON_PATH="/data1/lareauc/users/chuh/miniconda3/envs/pdtk_general/bin/python" # Any python with numpy will do
IPSAE_SCIRPT_PATH="/data1/lareauc/users/chuh/softwares/IPSAE/ipsae_modified.py"

PAE_UTIL_SCRIPT="/data1/lareauc/users/chuh/softwares/binder_scripts/pipeline_module/Boltz1/calculate_pae.py"

PAE_SCRIPT="/data1/lareauc/users/chuh/softwares/binder_scripts/pipeline_module/Boltz1/07_run_pae.sh"

CARPNN_DIR="${CARPNN_DIR:-$(cd "$(dirname "${BASH_SOURCE:-$0}")/../.." && pwd -P)}"
CARPNN_ROSETTA_PYTHON="${CARPNN_ROSETTA_PYTHON:-${CARPNN_DIR}/.local/worker-venv/bin/python}"
BINDCRAFT_UTIL_SCRIPT="${CARPNN_DIR}/workflows/Boltz/bindcraft_utils.py"

RMSD_UTIL_SCRIPT="/data1/lareauc/users/chuh/softwares/binder_scripts/pipeline_module/Boltz1/calculate_rmsd.py"
