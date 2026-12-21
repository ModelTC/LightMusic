# Fish Diffusion 兼容补丁

[English](README.md) · **简体中文** · [训练指南](../../docs/training_CN.md)

仅适用于版本 `8e8f8cd849717f2db561e6c194df1a320c910e62`。[files.json](files.json) 记录补丁前后的 SHA-256，安装器会拒绝未知改动。

适配代码加载 ContentVec、Parselmouth、WaveNet 和 NSF-HiFiGAN，推迟可选依赖的导入，加载本地 NSF 权重，修复仅一个 F0 非零时的索引。保留上游扩散损失和去噪器。上游代码仍遵循 MIT 许可，权重请分别查阅对应许可，包括 NSF 发布许可。
