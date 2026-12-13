# CARPNN 第一次验收报告：等价迁移

- **验收阶段**：第一次验收 · 等价迁移（仅迁移执行逻辑至 Python，不夹带原版缺陷修复）
- **需求编号**：1、3、7、8、13
- **上游基线提交**：`82990b15e0d28b1d0b7702322dc5d39570a9688b`（`clareaulab/CARPNN`）
- **受测 Fork 提交**：`7f7961854a8e7aed745932d5135ad6312c82ae4b`（分支 `feat/carpnn-service-refactor`，本报告随附打标 `phase1-acceptance`）
- **测试日期**：2026-12-13
- **测试环境**：服务器 `14.103.105.81`（NVIDIA GeForce RTX 4090 D，GPU 1），`CARPNN/.venv`（Python 3.11.16），`LigandMPNN/.venv`，`Boltz-2`（boltz 2.2.1），`BindCraft/.venv`

## 1. 验收结论摘要

| 核查项目 | 数据来源 | 预期表现 | 实际表现 | 差异原因 | 证据位置 | 结论 |
| --- | --- | --- | --- | --- | --- | --- |
| 仓库管理与清单核对 | Fork 仓库全量文件 | 28 个 `.sh` 与 2 个 `.ipynb` 全部登记；默认过滤配置 37 类 / 18 类启用 / 61 顶层键 | `tests/test_migration_manifest.py` 与 `tests/test_repository_files.py` 5 项全通过 | 无差异 | `docs/migration/migration_manifest.md`、`tests/test_migration_manifest.py` | **通过** |
| Shell 迁移命令等价性（全部步骤与包装器） | 单元测试临时夹具 | 参数名、默认值、目录结构、分片跳过与可选单体开关与原版一致 | `tests/test_legacy_workflows.py` 与 `tests/test_legacy_mpnn.py` 全通过 | 无差异 | `carpnn/legacy/{mpnn,boltz,alphafold,scoring,pipeline}.py` | **通过** |
| 官方样例 A（BindCraft 重折叠） | `examples/01_bindcraft_boltz_refolded/`（官方样例，未做临时处理） | 最终名单、`Average_ipSAE`、`Average_dG`、`Average_InterfaceAAs` 与 `BCMABinders.tsv` 一致 | 全部指标与入选顺序完全一致（13 项 unittest 全通过，耗时 0.237 s） | 无差异 | `tests/test_legacy_notebooks.py::test_bindcraft_to_boltz_matches_official_example_exact` | **通过** |
| 官方样例 B（亲本优化） | `examples/02`–`04`（官方样例，未做临时处理） | MPNN 表、最终名单、汉明距离、`Average_dG`、`Average_InterfaceAAs` 与 `BCMAEvolvedBinders.tsv` 一致 | 16 条 MPNN 记录、最终名单及全部对照指标完全一致 | 无差异 | `tests/test_legacy_mpnn.py`、`tests/test_legacy_notebooks.py::test_lead_optimization_matches_official_example_exact` | **通过** |
| 服务器留存数据 MPNN 界面与非界面重设计 | `/mnt/data5t/.../carpnn-default-20261213-1400-sqkaaL/input/design01,design02`（项目抽样） | `swap_chain`、界面残基集合及两路 SolubleMPNN（`seed=1`）输出与历史留存结果一致 | `design01` 与 `design02` 各自 26 个界面残基完全一致，两路各 6 条结合蛋白与靶标序列逐字符一致 | 无差异 | `/mnt/data5t/.../carpnn-phase1-acceptance-20261213/phase1_verification_summary.json` | **通过** |
| 服务器留存数据 Boltz 后处理（03/06/07/09/10） | `/mnt/data5t/.../carpnn-default-20261213-1400-sqkaaL/control/`（官方样例实跑对照） | YAML 序列行、ipSAE、PAE、单体 RMSD 及 80 列汇总表与历史留存结果一致 | YAML 序列一致；ipSAE/PAE 最大绝对误差 `0.0`；RMSD 最大绝对误差 `0.0`；`[5, 80]` 汇总表逐单元格相等 | 无差异 | `/mnt/data5t/.../carpnn-phase1-acceptance-20261213/control/` | **通过** |
| 原版 Rosetta 评分（08，未修改 `82990b1` 脚本） | `control/boltz_retry`（官方样例实跑对照） | 未夹带修复时，上游 `bindcraft_utils.py` 在新版 PyRosetta 上触发 `TypeError` | 复现 `TypeError: set_interface(): incompatible function arguments ... Invoked with 'A_B'` | 上游 `82990b1` 未适配新版 PyRosetta `DockingPartners`（登记为 BUG-09，移交第二阶段修复） | `phase1_verification_summary.json`（`rosetta_upstream_82990b1_error_reproduced: true`） | **通过（异常路径一致）；下游未运行部分标为未验证** |
| 原版 Notebook 读取远端汇总表（未处理） | `control/aggregate.csv`、`demo-api/aggregate.csv`（项目抽样） | 与原版一致触发 `KeyError: ['pae_chain_a', 'pae_chain_b']` | 精确复现 `KeyError`（`include_rmsd=True` 报 4 列缺失，`include_rmsd=False` 报 `pae_chain_a/b` 缺失） | 上游 `calculate_pae.py` 输出大写 `pae_chain_A/B`，Notebook 期望小写（BUG-01，移交第二阶段修复） | `phase1_verification_summary.json`、`demo-api/logs/notebook_check.log` | **通过（异常路径一致）** |
| 原版 Notebook 读取远端汇总表（临时内存改小写 PAE） | `demo-api/aggregate.csv`（**经临时处理**：仅内存将 `pae_chain_A/B` 改小写并设 `include_rmsd=False`） | 产出 `(6, 312)` 宽表、6/6 条 `Average_dG` 匹配 `dG` 与 `dG/dSASA` 混算均值、通过数 0 | 宽表形状 `[6, 312]`、`Average_dG` 6/6 与混算均值一致、`Average_InterfaceAAs` 全为 `{}`、通过数 0 | 与 2026-12-13 历史核查记录完全一致；失真由 BUG-02/03 引起，移交第二阶段修复 | `phase1_verification_summary.json` | **通过（对照一致）** |
| 本地 Singularity ColabFold MSA（02） | 服务器无 `singularity` 与本地 2 TB 数据库 | 与原版一致因缺少 `singularity` 报错 | 复现 `FileNotFoundError: [Errno 2] No such file or directory: 'singularity'` | 服务器不具备本地 ColabFold 容器与数据库；第二阶段按需求 6 改用外部 MSA API | `phase1_verification_summary.json`、`logs/default_pipeline.log` | **异常路径通过；本地数据库检索本身标为未验证** |
| 历史原版 `heme_binder_diffusion` AF2 单体脚本 | 服务器未安装 `public/heme_binder_diffusion` 与 `mlfold` | 命令构造与目录遍历与 `run_alphafold_monomer*.sh` 一致 | 命令构造单元测试通过；实跑路径因缺少原版依赖未执行 | 原版为可选步骤；第二阶段按需求 13 改为必选并在服务器实跑 AF2 单体分析 | `tests/test_legacy_workflows.py` | **命令等价通过；原版脚本实跑标为未验证** |
| 改动范围隔离（需求 7、11） | 工作台及服务器其他项目 | 未修改 BindCraft、现有网关或本机前后端 | 全部提交仅位于 `sah1234567/CARPNN` Fork 内 | 无差异 | `git log --stat 82990b1..7f79618` | **通过** |

## 2. 遗留至第二阶段处理的明确事项

第一次验收已证实 Python 迁移代码与上游 `82990b1` 逻辑逐项对应，不存在未解释差异。上述标记为异常路径一致或未验证的环节（BUG-01 至 BUG-10、外部 MSA API、必选单体分析、参数开放与配置隔离、独立后端接口及完整批次交付）均在第二阶段通过独立提交逐项修复并重新验收。
