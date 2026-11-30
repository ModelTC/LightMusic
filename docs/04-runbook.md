# 运行与故障处理

从仓库根目录执行，输入和参考使用自己的文件。完整参数见 [USAGE](../USAGE.md)，后端选择见 [零样本总览](29_zero_shot_backends.md)。

```bash
source scripts/environment.sh
mkdir -p configs/local
cp -n configs/examples/cover_original.yaml configs/local/my_cover.yaml
# 编辑配置中的源歌、歌词、目标参考和参考窗口。
bash scripts/run_baseline.sh --config configs/local/my_cover.yaml \
  --voice-backend vevo2 --until 06_mix --plan
bash scripts/run_baseline.sh --config configs/local/my_cover.yaml \
  --voice-backend vevo2 --until 06_mix --preflight
bash scripts/run_baseline.sh --config configs/local/my_cover.yaml \
  --run runs/my_cover_v001 --voice-backend vevo2 --until 06_mix --gpu 0
```

静态计划不加载模型，预检不等于推理成功。`stage_state.json` 指定有效 attempt；失败时查看该 attempt 的 `process.log`、`failure.json`，成功产物按 `outputs.json` 定位。

| 情况 | 处理 |
|---|---|
| FFmpeg/FFprobe 或 Rubber Band 缺失 | 加载 environment.sh 并核对 PATH；非零原编曲移调需要 R3 与 FFmpeg rubberband 滤镜 |
| 缺模型或哈希不匹配 | 查所选后端资产锁及下载器，恢复固定版本；不要改哈希绕过检查 |
| 缺依赖或上游 API 不兼容 | 查当前 command.json 的解释器；使用项目兼容层，避免覆盖共享环境的整套 requirements |
| Vevo2 scoped runtime 缺失或不匹配 | 使用 download_vevo2.py 检查项目专用安装目录；先检查失败安装，不直接覆盖未知文件 |
| 上游缓存失效 | 从报错指出的最早失效模块恢复；不手改清单伪装有效 |
| 模型 OOM | 检查显存、实际输入长度和模型日志；不通过缩短待交付歌曲掩盖错误 |
| 同素材比较后端 | fork 已完成的 00–04，再执行新 05；保留源 run 和原参考 |
| 更换目标参考 | 从新的 00 任务开始，不把 fork 当作换参考入口 |
| 推理完成但指标不合格 | 保留音频和评价，区分执行成功、指标异常及需要试听 |

后续评估与交付：

```bash
bash scripts/run_baseline.sh --run runs/my_cover_v001 --from 10_evaluation --no-review --gpu 0
bash scripts/run_baseline.sh --run runs/my_cover_v001 --status
```

`--no-review` 跳过 07–09，仍执行 10–11。只读核验已完成交付使用 `scripts/verify_review.py`，见 [交付指南](21_delivery.md)。旧 v0.1 诊断与早期操作计划保留在 `scripts/legacy/` 和 [历史 runbook](archive/04-runbook_before_cleanup_20261029.md)。
