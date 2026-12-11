# EnergyAdapter 实验

冻结 YingMusic-SVC，只训练一个 248,960 参数的逐帧能量编辑模块。实验代码和输出位于本目录，不修改已有模型、配置、推理文件或此前音高实验。

这是信号能量控制实验，不是气声、强混声或情绪控制模型。

## 数据与方法

- M4Singer 20 位歌手：训练每人 64 条，验证、测试每人各 4 条，共 1,440 条；每条最多 10 秒。
- 全局按歌曲分组，防止同一首歌跨训练、验证、测试集合。归一化统计只取训练集。预训练主模型的数据重叠无法排除。
- 最终实验为 `disjoint`：训练参考和目标梅尔帧严格不重叠，短录音会缩短目标。`main` 是保留的首轮试验，训练采样存在部分重叠，不是最终报告的结果。
- Whisper、RMVPE、CAMPPlus、长度调节器均冻结，特征缓存为 FP16。训练只保留冻结的流估计器和可训练 Adapter，使用 BF16。
- Adapter 输入源能量、编辑后的能量和相对编辑量；输出 768 维残差，加在长度调节器的内容条件上。能量条件是线性梅尔幅值 RMS 的 dB 表示，不是 LUFS。
- 用平滑的随机增益构造对数梅尔谱训练目标，范围 ±6 dB。其物理意义是近似的信号增益，不是自然演唱力度配对。
- 编辑量为零时，Adapter 输出严格为零；对相同条件和噪声，中性控制不改变原生成输入。
- 使用项目原有流匹配目标的有效帧 L1 损失，加 1e-4 残差 L2。原 CFM.forward 的位置参数与 DiT 不兼容，因此实验直接调用估计器；不修改原文件。

## 复现

在仓库根目录执行。以下命令使用已安装的 `ymsvc-pitch` 环境及本地模型缓存，默认 GPU 1；按实际空闲 GPU 调整。

```bash
/home/hyx25/miniconda3/envs/ymsvc-pitch/bin/python -B -u \
    experiments/energy_adapter/prepare.py --device cuda:1
```

```bash
/home/hyx25/miniconda3/envs/ymsvc-pitch/bin/python -B -u \
    experiments/energy_adapter/check_experiment.py --gpu --device cuda:2
```

```bash
/home/hyx25/miniconda3/envs/ymsvc-pitch/bin/python -B -u \
    experiments/energy_adapter/train.py --device cuda:1 --steps 5000 --tag disjoint
```

中断后恢复时加 `--resume`，并保留原来的 `--steps 5000 --tag disjoint` 及其他训练设置；已完成的训练会直接返回而不覆盖结果。另一个独立训练应使用新 `--tag`。

```bash
/home/hyx25/miniconda3/envs/ymsvc-pitch/bin/python -B -u \
    experiments/energy_adapter/evaluate.py --device cuda:1 --tag disjoint
```

评估全部 80 个 M4Singer 歌曲测试片段和 20 个 NUS-48E 配对。每个样例四种控制，对比原模型、Adapter、直接输出增益。生成步骤 30，CFG 0.7；每个样例固定随机噪声。评价的是相对原模型的能量响应、音高/清浊音及音色嵌入稳定性。

```bash
/home/hyx25/miniconda3/envs/ymsvc-pitch/bin/python -B -u \
    experiments/energy_adapter/make_report.py
```

报告为 `outputs/m4_energy_v1/report_disjoint.html`，包含图表、原始结果链接、具有共同防削波增益的试听音频。首轮报告与结果单独保留。

## 使用检查点

`training/disjoint/best.pt` 是按固定验证损失选择的检查点；`last.pt` 用于继续训练，不能把重新训练结果写回同一评估目录。`energy_adapter.pt` 为不含优化器的独立推理权重。

实验 CLI 接受各不超过 25 秒、合计不超过 30 秒的源片段与参考片段。示例：

```bash
/home/hyx25/miniconda3/envs/ymsvc-pitch/bin/python -B -u \
    experiments/energy_adapter/infer.py \
    --source /path/to/source.wav \
    --reference /path/to/reference.wav \
    --output /path/to/new_output.wav \
    --device cuda:1 \
    --gain-db 3
```

- `--gain-db`：生成目标的整体能量编辑。
- `--dynamics`：相对源能量均值的动态对比倍数，默认 1，允许 0.5–1.5。
- `--region-start`、`--region-end`、`--region-db`、`--region-mode`：局部强调、渐强或渐弱；单位为秒、dB。
- `--output-gain-db`：生成后的独立输出增益。
- 所有生成编辑的合计幅度必须处于训练的 ±6 dB 范围。目标值不保证等于实测变化。
- 输出浮点 WAV，不施加峰值归一化或限幅；正式产品需要独立的输出峰值管理。整首分块推理和 Gradio 接入尚未实现。

## 文件

`adapter.py` 为模块与控制曲线，`common.py` 为冻结模型/音频工具，`prepare.py` 为数据分组及缓存，`train.py` 为训练，`evaluate.py` 为完整评估，`check_experiment.py` 为数值与真实反向传播检查，`infer.py` 为独立短片段推理，`make_report.py` 为图表与 HTML 报告。

本地 `.gitignore` 忽略整个 experiments 目录，因而这些实验文件默认不会出现在普通 `git status` 中；尚未提交或上传。
