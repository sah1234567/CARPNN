# CARPNN 服务器切换、回退演练与上线核验记录

- **需求编号**：2、7、8、11、12、14
- **切换日期**：2026-12-13
- **目标服务器**：`14.103.105.81`
- **验收候选提交**：`bb11a88317f5bfa257b8e0c176cd435f0e0c4a8c`（标签 `phase2-acceptance`）
- **部署路径**：`/mnt/data/vser_guoshishuo-data/tools/bindcraft/CARPNN`（软链 `/home/vser_guoshishuo/bindcraft/CARPNN`）
- **旧版留存路径**：`/mnt/data/vser_guoshishuo-data/tools/bindcraft/CARPNN.backup-20261213-pre-switchover`
- **运行输出目录**：`/mnt/data5t/vser_guoshishuo-bindcraft-intermediates/carpnn-service`（仅写入受 `.gitignore` 保护的 `config/local.json`）

## 1. 上线前切换条件逐项核对

| 序号 | 检查项 | 核验结果 | 结论 |
| --- | --- | --- | --- |
| 1 | 两次验收均通过且提交号可追溯 | 第一次验收 `phase1-acceptance`（`d53d20e`）与第二次验收 `phase2-acceptance`（`bb11a88`）均已通过并留档 | **通过** |
| 2 | 历史缺失字段、均值差异与兼容性均复核关闭 | BUG-01 至 BUG-10 均附独立修复提交与复核证据，真实 GPU 任务 61/61 默认启用键零缺失 | **通过** |
| 3 | 整批报告、全部指标、必选单体分析与两类结构文件核对完成 | 四类交付场景（`completed_with_hits`、`completed_zero_hits`、`incomplete_delivery`、`interrupted`）均已核验 | **通过** |
| 4 | 示例配置仅含占位路径，私有配置/日志/产物不入 Git | 生产目录存在 `.venv`、`local_env.sh`、`config/local.json` 时 `git status --short` 为空 | **通过** |
| 5 | 本机前后端、BindCraft 与 8200 网关未改动，旧版留存且回退演练通过 | 8200 `bindcraft-gateway` 持续健康运行；主工作区与 BindCraft 未受影响；旧版保留并完成回退验证 | **通过** |

## 2. 回退演练记录

1. **切换前基线校验**：记录旧版 `local_env.sh`（SHA256 `2daf3b27b58a22b72abddd481f483095be33e9ae78a85053c28c81e59fe01f85`）与 `workflows/Boltz/workflow_configs.sh`（SHA256 `32a8860eb744431a9ce6c34c95dba5ffcb91be21847ca5bcb16b6478329c745e`）。
2. **首次切换**：将旧版移至 `CARPNN.backup-20261213-pre-switchover`，将候选版本移入 `CARPNN`，启动 `carpnn-service` 会话并确认 `GET http://127.0.0.1:8210/health` 返回 `status: "ok"` 与目标提交号。
3. **执行回退**：停止 `carpnn-service` 会话，将新版本移回临时目录，将 `CARPNN.backup-20261213-pre-switchover` 恢复至 `CARPNN`。
4. **回退验证**：确认目录无 `.git`、`local_env.sh` 与 `workflow_configs.sh` SHA256 与切换前完全一致，旧版 `.venv/bin/python` 导入 `pandas`/`numpy`/`Bio` 正常（`ROLLBACK_DRILL_OLD_VENV_OK`）。
5. **回退命令备忘**：若后续需紧急回退，执行：
   ```bash
   tmux kill-session -t carpnn-service || true
   mv /mnt/data/vser_guoshishuo-data/tools/bindcraft/CARPNN /mnt/data/vser_guoshishuo-data/tools/bindcraft/CARPNN.failed-$(date +%Y%m%d-%H%M%S)
   mv /mnt/data/vser_guoshishuo-data/tools/bindcraft/CARPNN.backup-20261213-pre-switchover /mnt/data/vser_guoshishuo-data/tools/bindcraft/CARPNN
   ```

## 3. 正式切换后核验结果

- **实际运行提交**：与 `sah1234567/CARPNN` 推送分支一致，`git status --short` 为空（`dirty: false`）。
- **服务状态**：tmux 会话 `carpnn-service` 监听 `http://127.0.0.1:8210`（GPU 1），`GET /health` 返回 `status: "ok"`，`GET /api/v1/defaults` 返回 222 顶层键 / 18 类启用 / 61 个启用键且 `Boltz1_default_filters.json` SHA256 为 `60cdd9c6eea40a1ff12497cf0ef459747e0dc064281fe88bb725bcfdce83f0f3`。
- **生产目录自测**：在部署后的 `/mnt/data/vser_guoshishuo-data/tools/bindcraft/CARPNN` 内运行 `python -m unittest discover -s tests`，30 项测试全部通过（1.474 s）。
- **既有服务隔离核验**：`bindcraft-gateway`（`http://127.0.0.1:8200/health`，GPU 2）保持运行且未被修改；历史测试目录 `/mnt/data5t/vser_guoshishuo-bindcraft-intermediates/carpnn-default-20261213-1400-sqkaaL` 保持原样。
