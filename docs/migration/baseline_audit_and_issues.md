# 基线审查、历史测试证据与原版缺陷清单

- **需求编号**：1、4、5、8、13
- **上游基线提交**：`82990b15e0d28b1d0b7702322dc5d39570a9688b`
- **核查日期**：2026-12-13

## 1. 历史留存测试数据登记

| 数据集标识 | 位置 | 数据性质 | 覆盖范围与说明 |
| --- | --- | --- | --- |
| 官方样例 A（BindCraft 重折叠） | `examples/01_bindcraft_boltz_refolded/` | 官方样例 | 10 条 BCMA 结合蛋白，含预生成 `boltz_predictions_aggregated/chunk_{1,2}.csv`（旧版小写 `pae_chain_a/b`）、`af2_monomers/`、`rmsd_table_monomer.csv` 与 `final_report/BCMABinders.tsv` |
| 官方样例 B（亲本优化） | `examples/02_lead_candidate_mutagenized/`、`examples/03_lead_mutagenesis_boltz_refolded/`、`examples/04_final_selection/` | 官方样例 | 1 条亲本（`BCMA_all_wildtype`）+ 15 条三路变体（各 5 条），含预生成 `chunk_{1..3}.csv`、`af2_monomers/` 与 `BCMAEvolvedBinders.tsv` |
| 远端默认流程对照（2026-12-13） | `/mnt/data5t/vser_guoshishuo-bindcraft-intermediates/carpnn-default-20261213-1400-sqkaaL/control/` | 官方样例实跑对照 | 1 条官方样例 `BCMA_l64_s257143_mpnn2__BCMA`，复用官方 MSA，在 RTX 4090 D 上实跑 Boltz 2.2.1（5 模型）、ipSAE、PAE、Rosetta（`-no_relax`）与单体 RMSD |
| 远端项目抽样（2026-12-13） | `/mnt/data5t/vser_guoshishuo-bindcraft-intermediates/carpnn-default-20261213-1400-sqkaaL/results/` 与 `demo-api-20261213-1444-COVUl5/` | 项目抽样数据 | 2 条数据库亲本（`design01`、`design02`，112 aa）与 20 条 SolubleMPNN 变体（每亲本界面 5 条、非界面 5 条）。历史 `demo-api` 仅抽测 6 份输入（2 亲本 + 4 变体，30 个模型），其余 16 条变体未跑 Boltz；该次核查曾在内存中临时改小写 `pae_chain_a/b` 并跳过单体列，未修改原文件 |

## 2. 官方默认过滤配置范围（`filters/Boltz1_default_filters.json`）

`filters/Boltz1_default_filters.json` 共包含 **37 类指标**、**222 个顶层键**（每类含 `Average` 与 `1`–`5` 共 6 个键）。其中 **18 类指标默认启用**，共 **61 个启用顶层键**：

| 序号 | 指标类别 | 默认启用键（共 61 个） | 默认阈值与方向 | 2026-12-13 历史抽样覆盖状态 |
| --- | --- | --- | --- | --- |
| 1 | `complex_plddt` | `Average`, `1`, `2`（3） | `>= 0.8` | 覆盖（3/3） |
| 2 | `ptm` | `Average`, `1`, `2`（3） | `>= 0.55` | 覆盖（3/3） |
| 3 | `iptm` | `Average`, `1`, `2`（3） | `>= 0.5` | 覆盖（3/3） |
| 4 | `pae_interaction` | `Average`, `1`, `2`（3） | `<= 10.85` | 覆盖（3/3） |
| 5 | `Binder_Energy_Score` | `Average`, `1`, `2`（3） | `<= 0` | 覆盖（3/3） |
| 6 | `Surface_Hydrophobicity` | `Average`, `1`, `2`（3） | `<= 0.35` | 覆盖（3/3） |
| 7 | `ShapeComplementarity` | `Average`, `1`, `2`（3） | `Average >= 0.6`, `1–2 >= 0.55` | 覆盖（3/3） |
| 8 | `dG` | `Average`, `1`, `2`（3） | `<= 0` | `1_dG`/`2_dG` 覆盖；**`Average_dG` 均值失真** |
| 9 | `dSASA` | `Average`, `1`, `2`（3） | `>= 1` | 覆盖（3/3） |
| 10 | `n_InterfaceResidues` | `Average`, `1`, `2`（3） | `>= 7` | 覆盖（3/3） |
| 11 | `n_InterfaceHbonds` | `Average`, `1`, `2`（3） | `>= 3` | 覆盖（3/3） |
| 12 | `n_InterfaceUnsatHbonds` | `Average`, `1`, `2`（3） | `<= 4` | 覆盖（3/3） |
| 13 | `Binder_Loop%` | `Average`, `1`, `2`（3） | `<= 90` | 覆盖（3/3） |
| 14 | `InterfaceAAs` | `Average_InterfaceAAs`（1，含 `K <= 3`, `M <= 3`） | `K <= 3`, `M <= 3` | 原版因缺 `import ast` 输出 `{}`，未生效 |
| 15 | `binder_complex_backbone_target_aligned_rmsd` | `Average`, `1`, `2`（3） | `<= 6` | 缺失（0/3） |
| 16 | `Binder_pLDDT` | `Average`, `1`–`5`（6） | `>= 0.8` | 缺失（0/6） |
| 17 | `monomer_RMSD` | `Average`, `1`–`5`（6） | `<= 3.5` | 缺失（0/6；且原版列名 `binder_monomer_RMSD` 不匹配） |
| 18 | `monomer_lDDT` | `Average`, `1`–`5`（6） | `>= 80` | 缺失（0/6；原版单体预测为可选项） |

其余 19 类指标（`pae_all`, `i_pLDDT`, `ss_pLDDT`, `Unrelaxed_Clashes`, `Relaxed_Clashes`, `PackStat`, `dG/dSASA`, `Interface_SASA_%`, `Interface_Hydrophobicity`, `InterfaceHbondsPercentage`, `InterfaceUnsatHbondsPercentage`, `Interface_Helix%`, `Interface_BetaSheet%`, `Interface_Loop%`, `Binder_Helix%`, `Binder_BetaSheet%`, `target_complex_backbone_rmsd`, `Binder_pTM`, `Binder_pAE`）在官方默认配置中阈值全为 `null`（明确关闭过滤，但仍在最终批次报告中保留数值）。

## 3. 原版代码缺陷清单（第一阶段保留并记录，第二阶段逐项修复）

| 缺陷编号 | 涉及文件 | 缺陷现象与成因 | 影响范围 | 处置阶段 |
| --- | --- | --- | --- | --- |
| BUG-01 | `notebooks/lead_optimization.ipynb`, `notebooks/bindcraft_to_boltz.ipynb` | `calculate_pae.py` 与 `aggregate_boltz_outputs.py` 输出大写 `pae_chain_A` / `pae_chain_B`，但 Notebook 的 `boltz_to_bindcraft_df` 硬编码小写 `pae_chain_a` / `pae_chain_b`，导致读取新汇总表直接抛出 `KeyError` | 所有基于 `82990b1` 脚本新生成的 Boltz 汇总表 | 第二阶段独立修复 |
| BUG-02 | `notebooks/lead_optimization.ipynb`, `notebooks/bindcraft_to_boltz.ipynb` | `sort_columns_by_feature_group` 使用正则 `r"([a-zA-Z0-9_%]+)"`，在 `/` 处截断，导致 `1_dG/dSASA`..`5_dG/dSASA` 被归入 `dG` 分组，`Average_dG` 变成 `dG` 与 `dG/dSASA` 共 10 列的均值，且缺失 `Average_dG/dSASA` | 所有记录的 `Average_dG` 数值失真 | 第二阶段独立修复 |
| BUG-03 | `notebooks/lead_optimization.ipynb`, `notebooks/bindcraft_to_boltz.ipynb` | 两个 Notebook 均未 `import ast`，`average_dicts_across_columns` 与 `check_row_pass_filter` 中 `ast.literal_eval` 触发 `NameError` 被裸 `except` 吞掉，`Average_InterfaceAAs` 恒为 `{}` | `Average_InterfaceAAs` 的 `K <= 3`、`M <= 3` 过滤完全失效（官方样例 `BCMAEvolvedBinders.tsv` 亦受此影响） | 第二阶段独立修复 |
| BUG-04 | `notebooks/lead_optimization.ipynb`, `notebooks/bindcraft_to_boltz.ipynb` | Notebook 将 `binder_complex_monomer_rmsd` 重命名为 `binder_monomer_RMSD`，与默认配置中的 `monomer_RMSD` 不一致 | 全部 6 个 `monomer_RMSD` 阈值被静默跳过 | 第二阶段独立修复 |
| BUG-05 | `workflows/Boltz/aggregate_boltz_outputs.py`, `workflows/Boltz/09_run_rmsd.sh`, Notebooks | 默认流程未从 `plddt_*.npz` 提取结合蛋白链平均 `Binder_pLDDT`，也未默认计算与合并亲本复合物对齐的 `binder_complex_backbone_target_aligned_rmsd` 与 `target_complex_backbone_rmsd` | 21 个默认启用顶层键缺失（含 6 个 `Binder_pLDDT`、3 个 `binder_complex_backbone_target_aligned_rmsd` 以及未跑单体时的 12 个单体指标） | 第二阶段独立修复 |
| BUG-06 | `notebooks/lead_optimization.ipynb`, `notebooks/bindcraft_to_boltz.ipynb` | `check_row_pass_filter` 对缺失列直接 `continue`，对 `NaN` 值因 Python 比较恒为 `False` 而放行 | 缺失或非有限值的必需指标被误判为通过筛选 | 第二阶段独立修复 |
| BUG-07 | `workflows/Boltz/aggregate_boltz_outputs.py`, `workflows/Boltz/calculate_pae.py` | 当 `pae_*.json` 不存在时 `extract_boltz_pae_npz` 返回 `dict` 而非 `DataFrame`，导致 `pd.concat(pae_rows)` 报错；单体 PDB 或非 A/B 链时 `pae_res["pae_interaction_A_B"]` 抛出 `KeyError`；目录为空时 `load_ipsae_dir` 抛出 `ValueError` | 无预提取 PAE JSON、单体预测或空目录场景崩溃 | 第二阶段独立修复 |
| BUG-08 | `workflows/Boltz/calculate_rmsd.py` | 异常分支回退键名为 `monomer_rmsd`/`target_rmsd`/`hotspot_rmsd`，与正常返回键名 `binder_complex_monomer_rmsd`/`target_complex_backbone_rmsd`/`binder_complex_backbone_target_aligned_rmsd` 不一致 | 单行异常时输出表新增错位列 | 第二阶段独立修复 |
| BUG-09 | `workflows/Boltz/bindcraft_utils.py` | 上游硬编码 `/data1/lareauc/.../DAlphaBall.gcc` 与 `dssp`，且 `iam.set_interface(interface_string)` 在新版 PyRosetta 上需传入 `DockingPartners` | 在非原 HPC 路径或新版 PyRosetta 环境运行失败 | 第二阶段独立修复 |
| BUG-10 | `notebooks/lead_optimization.ipynb`（Cell 49）与 Boltz 2.2.1 行为 | Cell 49 用 `binder_name == parental_prediction_name` 匹配亲本（前者不含 `__target` 后缀，后者含后缀）；Boltz 2.2.1 在混用自定义与自动 MSA 时跳过输入但退出码仍为 0 | 亲本保留条件失效；Boltz 静默空产出不易被上层捕获 | 第二阶段独立修复 |
