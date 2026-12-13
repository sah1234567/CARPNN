# CARPNN 第二次验收报告：缺陷修复、功能变更与独立服务交付

- **验收阶段**：第二次验收 · 缺陷修复、新增需求与整批服务交付
- **需求编号**：2、4、5、6、7、8、9、10、11、12、13、14
- **第一次验收基线提交**：`d53d20ed6e33cb33d0c544d01c937a22c989b522`（标签 `phase1-acceptance`）
- **上游基线提交**：`82990b15e0d28b1d0b7702322dc5d39570a9688b`（`clareaulab/CARPNN`）
- **受测第二阶段提交**：`ea30075122e5f4e990c9af8b3c80a92945821f36`（分支 `feat/carpnn-service-refactor`）
- **测试日期**：2026-12-13
- **测试环境**：服务器 `14.103.105.81`（NVIDIA GeForce RTX 4090 D，GPU 1），`CARPNN/.venv`（Python 3.11.16），`Boltz-2`（boltz 2.2.1），`LigandMPNN`，`BindCraft/.venv`（PyRosetta + ColabDesign AF2）

## 1. 变更分类、提交追溯与复核结果

### 1.1 原版缺陷修复（与第一次验收基线对照）

| 缺陷编号 | 变更类型 | 修复提交 | 修复前表现（第一次验收） | 修复后实测表现（第二次验收） | 证据位置 | 结论 |
| --- | --- | --- | --- | --- | --- | --- |
| BUG-01 | 缺陷修复 | `fa4db12` | 读取新版汇总表 `pae_chain_A/B` 直接抛出 `KeyError` | `carpnn.metrics` 原生读取大写 `pae_chain_A/B` 并兼容旧版小写，无需临时改表 | `phase2_acceptance_summary.json`（Part A）、`tests/test_metrics_and_filtering_fixes.py` | **通过** |
| BUG-02 | 缺陷修复 | `fa4db12` | `Average_dG` 混入 `dG/dSASA`（6/6 与 5 模型均值不符），缺失 `Average_dG/dSASA` | 历史 6 份输入 `Average_dG` 与 5 模型独立均值最大绝对误差 `0.0`，`Average_dG/dSASA` 最大误差 `0.0` | `phase2_acceptance_summary.json`（Part A） | **通过** |
| BUG-03 | 缺陷修复 | `fa4db12` | 缺少 `import ast`，`Average_InterfaceAAs` 恒为 `{}`，跳过 `K/M` 阈值 | 历史 6 份及真实 GPU 任务均输出完整 20 种氨基酸均值字典，超限 `K/M` 触发过滤失败 | `phase2_acceptance_summary.json`（Part A/C）、`tests/test_metrics_and_filtering_fixes.py` | **通过** |
| BUG-04 | 缺陷修复 | `fa4db12` | 列名 `binder_monomer_RMSD` 与配置 `monomer_RMSD` 不一致，6 个阈值被跳过 | 统一映射为 `monomer_RMSD`，6 个阈值全部参与校验 | `tests/test_metrics_and_filtering_fixes.py`、`phase2-bcma-hits` 报告 | **通过** |
| BUG-05 | 缺陷修复 | `6770f4e`, `fa4db12` | 缺少 `Binder_pLDDT` 与 `binder_complex_backbone_target_aligned_rmsd`，历史抽样缺失 21 个启用键 | 历史 30/30 模型补齐 `Binder_pLDDT`；真实全流程任务全部 18 类 / 61 个默认启用键缺失数为 `0` | `phase2_acceptance_summary.json`（Part A/C） | **通过** |
| BUG-06 | 缺陷修复 | `fa4db12` | 缺失列与 `NaN` 静默通过筛选 | 历史缺单体/亲本对齐的 6 份输入均明确报出 15 项缺失键，不再静默放行 | `phase2_acceptance_summary.json`（Part A）、`tests/test_metrics_and_filtering_fixes.py` | **通过** |
| BUG-07 | 缺陷修复 | `6770f4e` | 缺 `pae_*.json` 或空目录/单体 PDB 时 `aggregate_boltz_outputs.py` 与 `calculate_pae.py` 崩溃 | 缺 `pae_*.json`、单体 PDB 及自定义链均稳定运行 | `tests/test_upstream_script_fixes.py` | **通过** |
| BUG-08 | 缺陷修复 | `6770f4e` | `calculate_rmsd.py` 异常回退键名错位 | 异常行回退键名与正常列名一致，并支持 `--monomer_chain` 与 `--compute_parental_binder_rmsd` | `tests/test_upstream_script_fixes.py` | **通过** |
| BUG-09 | 缺陷修复 | `2a5bd35` | 上游 `bindcraft_utils.py` 硬编码路径并在新版 PyRosetta 报 `TypeError` | 在服务器 `control` 5 个模型上零报错完成评分，5/5 输出有限 `dG` | `phase2_acceptance_summary.json`（Part A） | **通过** |
| BUG-10 | 缺陷修复 | `7853ca7`, `ccb202f` | Boltz 2.2.1 异常跳过时退出码仍为 0；亲本匹配列名错配 | 退出码为 0 但缺少预测产物时立即抛出 `ExternalMSAError` 并记入失败审计；亲本按 `is_parental`/`prediction_name` 精确识别 | `phase2_acceptance_summary.json`（Part B）、`tests/test_external_msa.py` | **通过** |

### 1.2 新增需求与服务化能力

| 需求编号 | 变更类型 | 提交号 | 验收项与实测表现 | 证据位置 | 结论 |
| --- | --- | --- | --- | --- | --- |
| 4 | 新增需求 | `7a51c7a`, `ccb202f` | 开放 `interface_designs`、`non_interface_designs`、`min_hamming_distance`、`design_chain`/`target_chain` 及全部官方默认启用指标（动态读取 18 类）阈值覆写；在 `phase2-design01-zero-override` 中直接以 `design_chain="B", target_chain="A"` 处理 112 aa 数据库设计并正常识别 26 个界面残基 | `phase2_acceptance_summary.json`（Job 2）、`tests/test_config_isolation.py` | **通过** |
| 5 | 新增需求 | `7a51c7a` | 未指定阈值时保持 `Boltz1_default_filters.json` 全部 18 类 / 61 个启用键原样不变；明确传入 `{"dG": -50.0}` 时统一作用于 `Average_dG` 与 `1_dG`–`5_dG`；任务间完全隔离，官方默认 JSON 前后 SHA256 均为 `60cdd9c6...` | `phase2_acceptance_summary.json`（Job 1 vs Job 2）、`tests/test_config_isolation.py` | **通过** |
| 6 | 新增需求 | `7853ca7` | 使用外部 MSA API（`https://api.colabfold.com`），默认 `target_only` 策略仅外发 36 aa 靶标抗原序列（每批仅查询 1 次、返回 982 条 MSA 并复用于同批其余 4 条候选），设计序列全部保留本机；不可达端点实测抛出 `ExternalMSAError` 且审计日志无凭据泄露 | `phase2_acceptance_summary.json`（Part B 与 Job 1/2 `msa_egress_summary`）、`tests/test_external_msa.py` | **通过** |
| 9、11 | 新增需求 | `0f50333` | 在 CARPNN Fork 内提供零额外依赖 HTTP 服务（`/health`、`/api/v1/defaults`、`/api/v1/jobs`、`/report`、`/artifacts/...`、`/cancel`），支持 `X-API-Key` 认证与路径穿越防护；本机前后端、BindCraft 及现有 8200 网关未做任何修改 | `docs/api/service_api.md`、`tests/test_service_api.py`、实测 HTTP 调用记录 | **通过** |
| 10、13 | 新增需求 | `ccb202f` | 单体分析改为必选（使用本机 AF2 `model_4`、10 recycles 单序列模式），按整批最终名单统一交付全部预测指标（含非筛选指标 `ipSAE`、`dG/dSASA`、`pDockQ`、`LIS`、`Binder_pTM`、`Binder_pAE` 等）、单体 PDB 与复合物 PDB | `phase2_acceptance_summary.json`（Job 1/2/3）、`tests/test_delivery_completeness.py` | **通过** |
| 12 | 新增需求 | `7a51c7a`, `0f50333` | `config/local.example.json` 仅含相对占位路径且不含凭据；服务器实际配置、日志、状态库与产物全部受 `.gitignore` 保护；单任务 `effective_config.json` 脱敏留档 | `tests/test_repository_files.py`、`tests/test_config_isolation.py` | **通过** |

## 2. 整批交付四类场景验收核对（对应计划第 4 节）

| 场景 | 数据来源与测试方式 | 预期表现 | 实际表现 | 证据位置 | 结论 |
| --- | --- | --- | --- | --- | --- |
| 1. 有入选结果（`completed_with_hits`） | 真实 GPU 任务 `phase2-bcma-hits`（官方 BCMA 亲本 `BCMA_l54_s662851_mpnn3_model2_chain_swapped.pdb`，`interface=2, non_interface=2, min_hamming=3, rosetta_relax=true`，100% 官方默认阈值未改写） | 全部必选分析（含 5/5 AF2 单体）完成，61/61 启用键无缺失；入选名单与指标、单体 PDB、复合物 PDB 一一对应且可通过 HTTP 下载 | 评估 5 条、入选 4 条（`BCMA_B5_nonint_0002`、`BCMA_B5_parental`、`BCMA_B5_int_0002`、`BCMA_B5_nonint_0001`），`missing_items=[]`；4 份复合物 PDB（~59 KB）与 4 份单体 PDB（~36 KB）及 TSV/FASTA 均 HTTP 200 下载通过，无密钥泄露 | `/mnt/data5t/.../carpnn-phase2-acceptance-20261213/service_runs/phase2-bcma-hits/delivery/` | **通过** |
| 2. 正常完成且入选数为零（`completed_zero_hits`） | 真实 GPU 任务 `phase2-design01-zero-override`（2026-12-13 数据库设计 `design01_target_complex.pdb`，`design_chain="B", target_chain="A", interface=2, non_interface=2, min_hamming=5`，覆写 `dG=-50.0`） | 返回完整批次报告，注明 `selected_count=0`，保留 5/5 必选单体分析与全部指标完整证据 | `delivery_status="completed_zero_hits"`，`delivery_complete=true`，`missing_items=[]`，5/5 单体完成，`Average_dG` 及 `1_dG`–`5_dG` 均为 `-50.0` | `/mnt/data5t/.../carpnn-phase2-acceptance-20261213/service_runs/phase2-design01-zero-override/delivery/` | **通过** |
| 3. 缺少必选分析、必需指标或结构文件（`incomplete_delivery`） | 单元与模拟 HTTP 接口测试（分别缺失单体 PDB、缺失必需指标 `Average_Binder_pLDDT`、缺失 `monomer_prediction` 阶段） | `delivery_status="incomplete_delivery"`，`delivery_complete=false`，`missing_items` 逐项列出缺失项，不得记为完整或正常空结果 | 3 种子场景及 HTTP `sim-inc` 均返回 `incomplete_delivery` 与明确 `missing_items` | `tests/test_delivery_completeness.py`、`tests/test_service_api.py` | **通过** |
| 4. 任务中断（`interrupted`） | 真实实时 HTTP 取消任务 `phase2-cancel-live` 与模拟中断测试 | 显示 `cancelled`/`interrupted` 状态，`final_report=false`，保留 `job.log`，部分产物不充当最终报告 | 在 `mpnn_redesign` 阶段响应取消，`delivery_status="interrupted"`，`final_report=false`，`partial_artifacts_status="partial_non_final"`，日志保留完整 | `/mnt/data5t/.../carpnn-phase2-acceptance-20261213/service_runs/phase2-cancel-live/interrupted_report.json` | **通过** |

## 3. 未涉及部分对照与测试汇总

- 服务器 `CARPNN/.venv` 全部 **30 项单元与模拟接口测试**（含第一次验收的 13 项原版等价迁移测试与第二阶段新增的 17 项测试）全部通过，耗时 1.432 s。
- 第一阶段迁移模块 `carpnn/legacy/` 与官方样例对照逻辑保持不变。
- `filters/Boltz1_default_filters.json` 在全部测试前后 SHA256 完全一致（`60cdd9c6eea40a1ff12497cf0ef459747e0dc064281fe88bb725bcfdce83f0f3`）。
- 未验证项说明：本地 2 TB Singularity ColabFold 数据库路径（第一阶段已记录服务器未部署）在第二阶段已按需求 6 由外部 MSA API 替代，不构成上线阻塞；外部 MSA API 的带凭据认证模式已通过单元测试与环境变量隔离检查，线上 `api.colabfold.com` 无凭据公共模式已完成实测。

**第二次验收总结论：通过。具备执行回退演练与服务器切换的条件。**
