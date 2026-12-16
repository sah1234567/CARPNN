# CARPNN 独立服务接口说明

- **需求编号**：4、5、6、9、10、11、12、13
- **启动方式**：`python -m carpnn.service --config config/local.json`（或使用 `scripts/start_carpnn_service.sh` 启动独立 tmux 会话）
- **认证方式**：若环境配置了 `CARPNN_API_KEY`（或密钥文件 `CARPNN_API_KEY_FILE`），除 `GET /health` 外所有接口均须在请求头携带 `X-API-Key`。

## 1. 接口清单

| 方法与路径 | 说明 |
| --- | --- |
| `GET /health` | 返回服务状态、当前运行 Git 提交号、配置的输出目录、排队/运行中任务数、GPU 标识与磁盘余量 |
| `GET /api/v1/defaults` | 返回只读官方默认过滤配置（`filters/Boltz1_default_filters.json`）、SHA256、全部 37 类 / 18 类启用指标清单、默认任务参数及阈值覆盖规则说明 |
| `POST /api/v1/jobs/validate` | 按提交规则校验请求，返回生效参数，不创建任务或入队 |
| `POST /api/v1/jobs` | 提交整批 CARPNN 亲本优化任务，校验全部参数后返回 `202 Accepted` 及初始任务快照 |
| `GET /api/v1/jobs` | 查询最近任务列表（支持 `?limit=100`） |
| `GET /api/v1/jobs/{job_id}` | 查询任务实时进度（`status`, `stage`, `progress_percent`, `message`, `delivery_status`, `delivery_complete`） |
| `GET /api/v1/jobs/{job_id}/report` | 任务结束后返回整批报告 JSON（含全部候选指标、最终入选名单、单体/复合物结构附件清单及必选分析完成证据；任务未结束返回 `409`） |
| `GET /api/v1/jobs/{job_id}/artifacts/{relpath}` | 下载任务产出文件（如 `delivery/all_candidates_metrics.tsv`、`delivery/selected_candidates.tsv`、`delivery/selected_candidates.fasta`、`delivery/complex_structures/*.pdb`、`delivery/monomer_structures/*.pdb`、`effective_config.json`、`msa_egress_audit.json`、`job.log`），拒绝路径穿越 |
| `POST /api/v1/jobs/{job_id}/cancel` | 取消排队中或运行中的任务，产出 `interrupted` 非最终记录并保留日志 |
| `DELETE /api/v1/jobs/{job_id}` | 永久删除已结束任务的服务端记录和任务目录（含输入副本、配置、日志与结果） |

### 默认值展示

工作台从 `GET /api/v1/defaults` 的 `default_job_parameters.temperature` 读取采样温度。该值表示服务默认配置，不能用来推断某次历史任务的实际设置。若服务未返回此字段，页面显示「未提供默认值」。

### 校验参数、停止与删除任务

- 校验使用第 2 节的完整请求体，包含输入结构。成功返回 `200` 和 `valid: true`、`params`、`filter_override_audit`，解析了链时还返回 `chain_resolution`。校验失败与提交返回相同的错误。校验不保存草稿、不占用任务编号，正式提交时会再次校验。已存在的任务或同名目录会返回 `409`。
- 停止任务调用 `POST /api/v1/jobs/{job_id}/cancel`。排队任务直接取消。运行中返回 `200` 表示已接收停止请求，页面可每 5 秒查询任务状态，直到 `status=cancelled`。已结束的任务返回 `409`。
- 默认执行器会主动终止当前外部命令。Linux 下先通知任务的独立进程组退出，3 秒后强制终止仍存活的组内进程。Windows 下请求终止进程树。进程内计算在下一个取消检查点停止。停止后保留日志和中断报告，`delivery_status=interrupted`、`final_report=false`，不发布最终报告。
- 仅可删除 `completed`、`incomplete`、`failed` 或 `cancelled` 任务。排队或运行中返回 `409`，可先取消并等待任务结束。成功返回 `200` 和 `{"job_id":"example","deleted":true}`。任务不存在或重复删除返回 `404`。清理文件失败时保留记录，可重试。
- 工作台自行保存和删除尚未提交的本地草稿。删除接口仅处理已提交的服务端任务，不会移除任务目录外的原始输入文件。

## 2. 提交任务请求体（`POST /api/v1/jobs`）

输入结构支持 `parental_pdb_base64`（推荐，供远端后端调用）或服务器本机路径 `parental_pdb_path` 二选一。

```json
{
  "job_id": "opt-bcma-001",
  "parental_filename": "parental_complex.pdb",
  "parental_pdb_base64": "<base64-encoded PDB>",
  "parental_name": "design01",
  "target_name": "BCMA",
  "design_chain": "A",
  "target_chain": "B",
  "interface_designs": 5,
  "non_interface_designs": 5,
  "min_hamming_distance": 5,
  "threshold_overrides": {
    "dG": -5.0,
    "monomer_RMSD": 3.5,
    "InterfaceAAs": {"K": 3, "M": 3}
  }
}
```

### 参数与阈值规则

1. 未传入 `threshold_overrides` 中某项指标时，沿用 `filters/Boltz1_default_filters.json` 的官方默认范围与阈值，字段缺失不会缩小官方默认启用范围。
2. 明确传入某项官方默认启用指标的阈值时，该阈值统一作用于 Boltz2 全部 5 份输出（`1_` 至 `5_`）及 `Average_`。
3. 传入未在官方默认启用的指标或 `null` 阈值会返回 `422 INVALID_PARAMETERS`。
4. 每个任务在 `<output_dir>/<job_id>/effective_config.json` 独立留存生效配置与版本提交号，剔除凭据，不修改官方默认 JSON，也不影响其他任务。
5. `min_ipsae` 和 `max_net_charge` 只接受有限数值或 `null`。设置数值后，对应字段 `Average_ipSAE` 或 `binder_seq_net_charge` 必须有有效数值。未设置或为 `null` 的附加条件不参与检查。
6. `Average_InterfaceAAs` 按每条记录独立统计。子项在任一参与计算的模型中缺失或无效时，该子项的平均值也视为缺失。明确记录的零值正常参与计算。

已启用的条件缺少必需数据时，该记录不会入选。`missing_required_conditions` 列出缺项，整批状态为 `incomplete_delivery`。数据完整但没有记录满足筛选条件时，整批状态为 `completed_zero_hits`。

## 3. 整批交付状态（`delivery_status`）

| `delivery_status` | `delivery_complete` | 含义 |
| --- | --- | --- |
| `completed_with_hits` | `true` | 全部必选分析（含 AF2 单体分析）完成，无必需指标缺失，且每条入选结果均一一对应全部指标、单体 PDB 与复合物 PDB |
| `completed_zero_hits` | `true` | 全部必选分析完成且必需指标齐全，按规则无候选入选，报告注明入选数为 0 并附必选分析完成证据 |
| `incomplete_delivery` | `false` | 缺少任一必选分析、必需指标或入选结果的结构附件，`missing_items` 逐项列出缺失内容 |
| `interrupted` | `false` | 任务中断或取消，保留日志，`final_report` 为 `false`，部分产出文件不作为最终报告 |
