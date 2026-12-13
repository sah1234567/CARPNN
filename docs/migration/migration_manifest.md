# CARPNN 版本核对与迁移清单

- **需求编号**：1、3、8、13
- **Fork 仓库**：`https://github.com/sah1234567/CARPNN`（所有者：`sah1234567`）
- **上游仓库**：`https://github.com/clareaulab/CARPNN`
- **选定上游基线提交**：`82990b15e0d28b1d0b7702322dc5d39570a9688b`
- **仓库管理基线提交**：`70cc64eb1ba971e91811096102adf10bd54046b8`（分支 `codex/repository-hygiene`，包含 `0ca132a` 与 `70cc64e`）
- **清点日期**：2026-12-13

## 1. 服务器现用版本核对

服务器路径为 `/mnt/data/vser_guoshishuo-data/tools/bindcraft/CARPNN`（软链 `/home/vser_guoshishuo/bindcraft/CARPNN`）。该目录不含 `.git`，文件主体与上游 `82990b1` 一致，另含以下本地部署调整：

| 项目 | 相对 `82990b1` 的变化 | 说明 |
| --- | --- | --- |
| `local_env.sh` | 服务器新增 | 导出 `CARPNN_DIR`、`CARPNN_PYTHON`、`LIGANDMPNN_DIR`、`LIGANDMPNN_PYTHON`、`SOLUBLEMPNN_DIR`、`CHECKPOINT_PATH`、`BOLTZ_DIR`、`BOLTZ_PATH`、`BOLTZ_CACHE`、`BINDCRAFT_DIR`、`BINDCRAFT_PYTHON` |
| `.venv/` | 服务器运行环境 | Python 3.11.16（biopython 1.88, pandas 3.1.2, numpy 2.4.6, PyYAML 6.0.4, matplotlib 3.11.2, seaborn 0.13.2, tqdm 4.70.1） |
| 24 个 `.sh` 文件 | 路径改为读取 `local_env.sh` | 原脚本中的 `/data1/lareauc/...` 替换为环境变量 |
| `workflows/Boltz/bindcraft_utils.py` | 2 处环境适配 | `InterfaceAnalyzerMover.set_interface` 兼容 `DockingPartners`；`DALPHABALL_PATH` 与 `DSSP_PATH` 改从 `BINDCRAFT_DIR/functions` 解析 |
| 其余 30 个非样例文件 | SHA256 完全一致 | 含两个 Notebook、全部 `filters/*.json`、`aggregate_boltz_outputs.py`、`calculate_pae.py`、`calculate_rmsd.py`、`ipsae_modified.py` 等 |

同级工具与运行依赖：

- **Boltz-2**：`/mnt/data/vser_guoshishuo-data/tools/bindcraft/Boltz-2`（`boltz 2.2.1`，本地缓存含 `boltz2_conf.ckpt`、`boltz2_aff.ckpt`、`mols/`）
- **LigandMPNN / SolubleMPNN**：`/mnt/data/vser_guoshishuo-data/tools/bindcraft/LigandMPNN` 与 `SolubleMPNN/solublempnn_v_48_020.pt`
- **BindCraft**：`/mnt/data/vser_guoshishuo-data/tools/bindcraft/BindCraft`（`.venv` 含 PyRosetta、ColabDesign、JAX，`params/` 含 15 份 AF2 权重，`functions/` 含 `DAlphaBall.gcc` 与 `dssp`；本期保持原样不改动）
- **服务器测试数据卷**：`/mnt/data5t/vser_guoshishuo-bindcraft-intermediates/`

## 2. Shell 脚本迁移清单（共 28 个 `.sh`）

| # | 路径 | 分类 | 原有职责与默认参数 | 第一阶段 Python 迁移去向 | 核对证据 |
| --- | --- | --- | --- | --- | --- |
| 1 | `workflows/AlphaFold/set_up_AlphaFold_workflow.sh` | 安装脚本（不纳入运行调度） | 克隆 `heme_binder_diffusion` 与下载 AF2 权重 | 仅保留安装文档参考，不纳入运行流 | 清点归类确认 |
| 2 | `workflows/AlphaFold/run_alphafold_monomer.sh` | 单体预测步骤 | 调用 `af2.py` 单序列模式预测单体（`AF2_MODELS=4`, `AF2_RECYCLES=10`, 输出 `AF2_score.csv`） | `carpnn/legacy/alphafold.py::run_alphafold_monomer` | 单元测试与命令等价核对 |
| 3 | `workflows/AlphaFold/run_alphafold_monomer_array.sh` | 单体批量调度 | 遍历目录内 `*.fasta` 逐项提交 `run_alphafold_monomer.sh` | `carpnn/legacy/alphafold.py::run_alphafold_monomer_batch` | 单元测试与目录遍历核对 |
| 4 | `workflows/Boltz/workflow_configs.sh` | 配置模板 | 定义 ColabFold SIF/DB、Python、Boltz、ipSAE、PAE、BindCraft、RMSD 路径 | `carpnn/legacy/runtime.py::LegacyRuntimeConfig` | 环境变量与路径解析测试 |
| 5 | `workflows/Boltz/02_generate_msa.sh` | MSA 生成步骤 | 通过 Singularity 运行 `colabfold_search` 生成本地 `.a3m` | `carpnn/legacy/boltz.py::generate_local_msa` | 命令构造与缺失依赖异常路径核对 |
| 6 | `workflows/Boltz/03_prep_boltz_yamls.sh` | YAML 准备（双链） | 调用 `generate_yaml.py -i <csv> -msa <a3m_dir> -out <out_dir>` | `carpnn/legacy/boltz.py::prep_boltz_yamls` | 在服务器 control 数据上对照输出一致 |
| 7 | `workflows/Boltz/03b_prep_boltz_yamls_multimer.sh` | YAML 准备（多链/单体） | 调用 `generate_yaml_multimer.py <a3m_dir> -o <out_dir> [-colabfold <csv>]` | `carpnn/legacy/boltz.py::prep_boltz_yamls_multimer` | 单元测试与参数分支核对 |
| 8 | `workflows/Boltz/04_split_boltz_yamls.sh` | YAML 分片 | 调用 `split_dir.py -src <in> -dest <out> -n <chunks> -csv <out>/split.csv` | `carpnn/legacy/boltz.py::split_boltz_yamls` | 单元测试与样例分片对照 |
| 9 | `workflows/Boltz/05_run_boltz_with_local_msa.sh` | Boltz 预测（本地 MSA） | 调用 `boltz predict`（`recycling_steps=10`, `diffusion_samples=5`, `output_format=pdb`, `--write_full_pae`） | `carpnn/legacy/boltz.py::run_boltz_local_msa` | 命令参数核对及服务器实测对照 |
| 10 | `workflows/Boltz/05_run_boltz_with_msa_server.sh` | Boltz 预测（在线 MSA） | 同上，增加 `--use_msa_server` | `carpnn/legacy/boltz.py::run_boltz_msa_server` | 命令参数与历史日志对照 |
| 11 | `workflows/Boltz/05b_run_boltz_with_local_msa_array.sh` | Boltz 批量调度 | 遍历分片子目录，跳过已存在非空 `predictions` 目录的子目录，否则调用 05 | `carpnn/legacy/boltz.py::run_boltz_local_msa_batch` | 跳过逻辑与遍历单元测试 |
| 12 | `workflows/Boltz/06_run_ipsae.sh` | ipSAE 评分 | 遍历子目录中 `*.pdb`，匹配 `pae_<stem>.npz` 调用 `ipsae_modified.py`（默认 `10 10 boltz1 pdb`） | `carpnn/legacy/scoring.py::run_ipsae` | 在服务器留存数据上与原版逐值一致 |
| 13 | `workflows/Boltz/06b_run_ipsae_array.sh` | ipSAE 批量调度 | 递归查找 `predictions` 目录逐一执行 06 | `carpnn/legacy/scoring.py::run_ipsae_batch` | 目录发现与执行测试 |
| 14 | `workflows/Boltz/07_run_pae.sh` | PAE 评分 | 遍历子目录调用 `calculate_pae.py -dir <sub_dir>` | `carpnn/legacy/scoring.py::run_pae` | 在服务器留存数据上与原版逐值一致 |
| 15 | `workflows/Boltz/07b_run_pae_array.sh` | PAE 批量调度 | 递归查找 `predictions` 目录逐一执行 07 | `carpnn/legacy/scoring.py::run_pae_batch` | 目录发现与执行测试 |
| 16 | `workflows/Boltz/08_run_rosetta.sh` | Rosetta 界面评分 | 遍历子目录调用 `bindcraft_utils.py -pdbdir <sub_dir> -binder_chain A -out binding_interface.tsv [-no_relax]` | `carpnn/legacy/scoring.py::run_rosetta` | 在服务器留存数据上对照 |
| 17 | `workflows/Boltz/08b_run_rosetta_array.sh` | Rosetta 批量调度 | 递归查找 `predictions` 目录逐一执行 08（透传 `binder_chain` 与 `-no_relax`） | `carpnn/legacy/scoring.py::run_rosetta_batch` | 目录发现与透传测试 |
| 18 | `workflows/Boltz/09_run_rmsd.sh` | RMSD 计算 | 调用 `calculate_rmsd.py -csv <in> -pred_col binder_path -monomer_col monomer_pdb --compute_monomer_rmsd --binder_chain A --target_chain B -out <out>` | `carpnn/legacy/scoring.py::run_rmsd` | 在服务器留存数据上与原版逐值一致 |
| 19 | `workflows/Boltz/10_aggregate_boltz_outputs.sh` | 预测汇总 | 遍历一层子目录调用 `aggregate_boltz_outputs.py <subdir> --output_csv <out>/<subdir>.csv` | `carpnn/legacy/scoring.py::aggregate_boltz_outputs` | 在服务器留存数据与官方样例上逐列逐值一致 |
| 20 | `workflows/Boltz/boltz_pipeline_wrapper_step_02_05_HC.sh` | 组合入口（双链 02–05） | 依次编排 02 -> 03 -> 04 -> 05b，使用 `colabsearch_output` / `boltz_inputs` / `input_yamls_chunked` / `boltz_predictions` 目录布局 | `carpnn/legacy/pipeline.py::run_boltz_step_02_05` | 步骤顺序与目录布局测试 |
| 21 | `workflows/Boltz/boltz_pipeline_wrapper_step_02_05_monomer_HC.sh` | 组合入口（单体 02–05） | 依次编排 02 -> 03b（传入 CSV 重命名）-> 04 -> 05b | `carpnn/legacy/pipeline.py::run_boltz_step_02_05_monomer` | 步骤顺序与参数测试 |
| 22 | `workflows/Boltz/boltz_pipeline_wrapper_step_02_05_multimer_HC.sh` | 组合入口（多链 02–05） | 依次编排 02 -> 03b（不传 CSV）-> 04 -> 05b | `carpnn/legacy/pipeline.py::run_boltz_step_02_05_multimer` | 步骤顺序与参数测试 |
| 23 | `workflows/Boltz/boltz_pipeline_wrapper_step_06_07_multimer_HC.sh` | 组合入口（多链 06–07） | 编排 06b + 07b（不跑 Rosetta） | `carpnn/legacy/pipeline.py::run_boltz_step_06_07_multimer` | 步骤顺序测试 |
| 24 | `workflows/Boltz/boltz_pipeline_wrapper_step_06_08_HC.sh` | 组合入口（双链 06–08） | 编排 06b + 07b + 08b（默认带 `-no_relax`） | `carpnn/legacy/pipeline.py::run_boltz_step_06_08` | 步骤顺序与 `-no_relax` 默认值核对 |
| 25 | `workflows/LigandMPNN/set_up_LigandMPNN_workflow.sh` | 安装脚本（不纳入运行调度） | 克隆 LigandMPNN、建 conda 环境并下载模型权重 | 仅保留安装文档参考，不纳入运行流 | 清点归类确认 |
| 26 | `workflows/LigandMPNN/SoluableMPNN_all_mutagenesis.sh` | MPNN 全链重设计 | 复制脚本/输入、写 `run_arguments.txt`，调用 `LigandMPNN/run.py`（`seed=1`, `soluble_mpnn`, `temp=0.4`, `omit_AA=C`, `chains_to_design=A`, `batch_size=5`, `number_of_batches=1`） | `carpnn/legacy/mpnn.py::run_soluble_mpnn` (`mode="all"`) | 参数及服务器实测对照 |
| 27 | `workflows/LigandMPNN/SoluableMPNN_interface_mutagenesis.sh` | MPNN 界面重设计 | 同上，增加 `--redesigned_residues_multi <interface_jsonl>` | `carpnn/legacy/mpnn.py::run_soluble_mpnn` (`mode="interface"`) | 服务器 design01/design02 同种子序列完全一致 |
| 28 | `workflows/LigandMPNN/SoluableMPNN_noninterface_mutagenesis.sh` | MPNN 非界面重设计 | 同上，改为 `--fixed_residues_multi <interface_jsonl>` | `carpnn/legacy/mpnn.py::run_soluble_mpnn` (`mode="noninterface"`) | 服务器 design01/design02 同种子序列完全一致 |

## 3. Notebook 迁移清单（共 2 个 `.ipynb`）

| 路径 | 核心逻辑单元 | 第一阶段 Python 迁移去向 | 备注 |
| --- | --- | --- | --- |
| `notebooks/bindcraft_to_boltz.ipynb` | `bc_to_colab`、写 `colabfold_table.csv`、调用 Boltz 02–05/06–08/10、加载汇总并拼接序列、可选单体 `dataframe_to_fasta_and_split` + AF2 + `load_af2_monomer_df` + RMSD 合并、`sort_columns_by_feature_group`、`average_dicts_across_columns`、`boltz_to_bindcraft_df`、`apply_bindcraft_filter`、`check_row_pass_filter`、`net_charge`、后置过滤（`unmet_conditions_length==0`, `net_charge<0`, `Average_ipSAE>=0.85`, 按 `backbone_name` 去重）、`write_report` / `df_to_fasta` | `carpnn/legacy/notebooks.py` 与 `carpnn/legacy/pipeline.py::run_bindcraft_to_boltz` | 第一阶段逐项保留原版公式、列名、过滤顺序与异常路径 |
| `notebooks/lead_optimization.ipynb` | 链交换（`swap_chain.py`）、界面识别（`get_interface_residues.py --cutoff 4`）、调用 3 路 SolubleMPNN、`parse_ligandmpnn_fasta`、合并/补 `wildtype`、`format_id`、按 `binder_seq` 去重、`hamming_distance`、写 `colabfold_table.csv`、调用 Boltz 02–05/06–08/10、加载汇总与可选单体 AF2+RMSD、`boltz_to_bindcraft_df`、`net_charge`、`apply_bindcraft_filter`、`check_row_pass_filter`、后置过滤（`unmet_conditions_length==0`, `net_charge<0`, `Average_ipSAE>0.85` 或亲本匹配、按 `backbone_name` 去重）、`write_report`、`plot_mutation_matrix` | `carpnn/legacy/notebooks.py` 与 `carpnn/legacy/pipeline.py::run_lead_optimization` | 第一阶段保留原版行为（包括原版 `pae_chain_a/b` KeyError、缺少 `ast`、`Average_dG` 分组规则等），不夹带修复 |

## 4. 既有 Python 脚本、配置、样例与历史输出清单

| 类别 | 文件 | 职责与处置 |
| --- | --- | --- |
| 既有 Python 脚本（11 个） | `public/ipSAE/ipsae_modified.py`、`workflows/AlphaFold/split_fasta.py`、`workflows/Boltz/{aggregate_boltz_outputs,bindcraft_utils,calculate_pae,calculate_rmsd,generate_yaml,generate_yaml_multimer,split_dir}.py`、`workflows/LigandMPNN/{get_interface_residues,swap_chain}.py` | 第一阶段保持原脚本逻辑不变并由 `carpnn/legacy` 统一调用；第二阶段在对应修复提交中独立修复缺陷 |
| 安装定义（1 个） | `carpnn.yml` | 仅用于环境参考，不纳入运行调度 |
| 过滤配置（5 个 JSON） | `filters/Boltz1_default_filters.json`、`filters/Boltz1_unrelaxed_filters.json`、`filters/Boltz1_default_filters_Lowered_UnsatHBonds.json`、`filters/Boltz1_disordered_filters.json`、`filters/reference_BindCraft_default_filters.json` | 保持只读，不因任务参数改写；`Boltz1_default_filters.json` 共 37 类指标（222 个顶层键），默认启用 18 类（61 个顶层键） |
| 官方样例与历史输出 | `examples/00_bindcraft_outputs` 至 `examples/04_final_selection` | 保留原样作为对照样例，不修改已跟踪样例文件 |
| 仓库管理配置 | `.gitignore`、`config/README.md`、`config/local.example.json`、`tests/test_repository_files.py` | 第二阶段接入实际配置加载与隔离留档 |
