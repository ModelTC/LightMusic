# Vevo2 FM-only：05 节点接入

本路线使用 [Amphion Vevo2](https://github.com/open-mmlab/Amphion/tree/main/models/svc/vevo2) 的 FM-only SVC：原主唱提供内容、旋律和演唱方式，任务参考提供音色。只转换 04 的主唱，06 保留伴唱与乐器；不启用 AR、歌词生成或自动移调，不需要人物训练。

## 部署到现有环境

```bash
source scripts/environment.sh
git submodule update --init third_party/Amphion
envs/base/bin/python scripts/setup/download_vevo2.py
```

[资产锁](../configs/vevo2_assets.lock.json) 固定 Amphion 源码、内容/风格 tokenizer、FM、Vocos 和 OpenAI Whisper medium。下载器校验 SHA256，拒绝覆盖不匹配文件。Whisper 必须是 OpenAI medium，不能用其他路线的 HF Whisper base/small 替代。

使用已有 `envs/base`。只将 openai-whisper、more-itertools、json5 安装到 `third_party/vevo2_runtime`，通过锁定的下载 URL 与 SHA256 安装，预检校验完整安装文件清单；该目录仅加入 Vevo2 子进程的 Python 路径。不安装 Amphion 整套 requirements，不替换 Torch、Torchaudio、Transformers 或 NumPy。

兼容补丁由 `backends/vevo2_compat.py` 在独立进程内执行，源文件仍保持上游字节：

- Mel 前端不导入未使用的 pyworld；禁用自动移调时不提前导入 pyworld/torchcrepe。
- 保留上游 `OldLlamaAttention` 和 RoPE；仅给新版配置缺少的 `pretraining_tp` 提供默认值 1，禁用不使用的 KV cache。
- Whisper 直接加载锁定的本地文件；FM 配置中的 Whisper 统计文件路径在本次 artifacts 的配置副本中修正。
- tokenizer、FM、Vocos 的所有推理 state tensors 必须严格加载且数值相等。tokenizer 权重中仅允许未实例化的训练 decoder/output 层作为冗余键，并逐项记录。

## 从已有 00–04 运行

```bash
bash scripts/05_voice_conversion/fork_run.sh \
  --source-run runs/my_cover_v001 --run runs/my_cover_vevo2_v001
bash scripts/05_voice_conversion/vevo2/run.sh \
  --run runs/my_cover_vevo2_v001 --gpu 0 --preflight
bash scripts/05_voice_conversion/vevo2/run.sh \
  --run runs/my_cover_vevo2_v001 --gpu 0
bash scripts/06_mix/run.sh --run runs/my_cover_vevo2_v001 --gpu 0
```

通用入口同样支持 `--voice-backend vevo2 --voice-mode zero_shot`。fork 引用经过哈希验证的原 00–04，必须保留源 run；它不会换掉源任务的参考音色。若目标参考改变，应创建新的 00 任务。

## 参数与时间线

| 项目 | 设置 |
|---|---|
| 官方 FM 步数 | 32，独立于 Seed-VC 的 steps |
| CFG / rescale CFG | 官方推理默认 1.0 / 0.75 |
| 原生输入/输出 | 24 kHz、单声道、FP32 |
| 音高策略 | 0 半音、关闭自动 F0 移调 |
| 参考 | 1–25 秒，不静默截断；填充到 80 ms token 网格 |
| 整曲 | 最多 24 秒窗口，至少 0.64 秒重叠，余弦交叉淡化 |
| 输出长度 | 每块原生长度严格检查，仅裁去整曲末尾不足 80 ms 的网格填充 |
| 增益 | 输出原生 FLOAT 干声，不调用上游 −25 dB RMS 归一化 |

Whisper 的 source 与 reference 分别编码，各自不能超过 30 秒；适配器在特征入口硬检查。分块覆盖全部输入采样点，不通过拉伸音频修补时间线。`conversion.json` 保存输入与模型哈希、实际前向次数、加载记录、分块范围、时间和显存。

## 验证

```bash
CUDA_VISIBLE_DEVICES="" PYTHONPATH=src envs/base/bin/python -m unittest discover -s tests -p 'test_vevo2*.py' -v
```

轻量测试检查路由、官方参数、参考长度、源文件损坏和超长音频全覆盖；数值测试在独立进程中，将 attention 与独立的旧版 Transformers 实现比较，并验证完整 diffusion forward 与非因果上下文。实际部署还需完成 GPU 试跑、整曲 05→06、解码和时间线检查。

公平对比使用同一分离主唱、同一参考、相同原调和种子，各模型使用各自官方步数。ECAPA 在相同源音频选出的窗口计算；F0 在所有输出共同有效帧上计算并报告覆盖率。对比混音使用相同三轨增益和共同 master gain，与默认 06 的每曲增益处理区分。结果只描述该歌曲/参考/种子，不代表身份准确率或主观听感排名。实际验收记录见 [VALIDATION](../VALIDATION.md)。
