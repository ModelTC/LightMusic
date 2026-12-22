# YingMusic-SVC LoRA 训练与推理

[English](yingmusic_lora.md) · **简体中文** · [后端选择](backends_CN.md) · [批量换声](../README_batch_CN.md)

使用项目锁定的 YingMusic-SVC 基座适配一个音色。所有训练片段都会作为目标参与训练。推理时仍需一段短参考音频。已有权重可直接跳到[单曲换声](#单曲换声)。

## 准备环境

按[部署指南](setup_CN.md)准备 Linux CUDA 环境，在项目根目录使用 Bash。只需下载一次模型，特征提取、训练和推理均使用本地文件。

```bash
source scripts/environment.sh
git submodule update --init third_party/YingMusic-SVC
envs/base/bin/python scripts/setup/download_yingmusic_svc.py
```

## 提取特征

在 `data/voice/clips/` 及其子目录放入同一人的至少两段不同的干净 WAV 或 FLAC 干声，每段 1–25 秒，建议包含几段 6–10 秒的参考。每个目标片段都需要另一段参考，两段合计要能放入 30 秒上下文。请预先切片、去除伴奏，提取器只读取音频，无需文本。

```bash
run=runs/yingmusic
python prepare_yingmusic.py --input data/voice/clips --output "$run/features"
python train_yingmusic.py --dataset "$run/features" --output "$run/lora" --plan
```

提取器将音频转为 44.1 kHz 单声道，在 `00_manifest/train.jsonl` 写入清单，在 `02_features/*.npz` 保存梅尔频谱、Whisper 内容特征、RMVPE 基频和 CAMPPlus 说话人向量。输出目录应为空且位于输入目录之外。`--plan` 可在 CPU 上检查清单与参数，训练时按文件校验特征。

## 训练与续训

```bash
python train_yingmusic.py --dataset "$run/features" --output "$run/lora"
```

[默认配置](../configs/yingmusic_train/lora.yaml)训练 2,000 个优化器步，使用 BF16、秩 8、alpha 16 和 0.0001 学习率。冻结基座，只更新 17 层注意力中 `wqkv` 与 `wo` 两类投影的 LoRA 参数。每张卡每步使用 2 对样本，累积 8 次梯度后更新一次。不支持 BF16 的卡可用 `--precision fp32`。双卡训练将 `python train_yingmusic.py` 替换为 `torchrun --standalone --nproc-per-node=2 train_yingmusic.py`。

每次新实验使用独立目录。在 `metrics.jsonl` 查看损失和梯度范数，`latest.json` 记录最新导出路径。每 500 步及训练结束时，`exports/step_NNNNNN/` 会同时生成独立适配器 `adapter.pt` 和合并权重 `model.pt`。`resume.pt` 用于续训。

```bash
python train_yingmusic.py --dataset "$run/features" --output "$run/lora" --resume --steps 3000
```

`--steps` 表示目标总步数。续训时保持数据、基座、GPU 数量和训练设置一致，可另行调整保存间隔 `--save-every` 与数据加载进程数 `--workers`。

## 单曲换声

将[歌曲模板](../configs/examples/cover_original.yaml)复制到 `configs/local/song.yaml`，填写 `request.song` 和 `request.reference`，选取 1–25 秒的干净参考。以下示例保留原调，将主伴唱一起换声。[主翻唱流程](31_style_cover_CN.md)也可复用相同的 05 节点参数。

```bash
weights=runs/yingmusic/lora/exports/step_002000
bash scripts/run_baseline.sh --config configs/local/song.yaml --run runs/ying_cover \
  --voice-backend yingmusic_svc --voice-mode lora --voice-profile "$weights/adapter.pt" \
  --transpose 0 --vocal-mode both --both-strategy joint --until 06_mix
```

`--voice-profile` 可传任一导出权重，两者均需保留项目锁定的基座。通过 `conversion.json` 核对模式 `mode`、训练步数 `step` 和权重摘要。05 的 `converted.wav` 为干声，06 的 `final.mp3` 为混音成品。对比零样本时，换一个运行目录，使用 `--voice-mode zero_shot` 并省略 `--voice-profile`。两个模式均采用 100 步扩散推理，CFG 为 0.7，换声节点不额外移调。

## 批量换声

使用 1–25 秒的 44.1 kHz 单声道 WAV 参考。以下示例加载合并权重，并单独保留干声。

```bash
python batch_voice_convert.py --backend yingmusic_svc --input-dir data/batch/originals \
  --output-dir outputs/voice_conversion/ying --audit_dir runs/yingmusic/dry \
  --yingmusic-reference data/voice/reference.wav --model-path "$weights/model.pt" \
  --transpose 0 --vocal-mode both --both-strategy joint
```

如需独立适配器，将 `--model-path "$weights/model.pt"` 替换为 `--yingmusic-adapter "$weights/adapter.pt"`。省略两者即为零样本推理。更多设置见[批量换声及结果说明](../README_batch_CN.md)。
