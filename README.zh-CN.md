# 中文使用指南

普通使用请先读 [整合版使用说明](整合版使用说明.md)：它说明本机启动、默认 GPU/CPU 回退、上传录音、组合控制及报告查看。依赖与模型下载见 [README](README.md)。所有命令都在**自己电脑的项目根目录**运行，输出也保存在这台电脑上。

## 模型需要哪两个输入

- 源歌声：决定歌词、旋律和时间位置。
- 目标参考：提供想转换成的音色，可以唱另一首歌。
- 人工 F0 CSV：可选，只用于有人工标注时的对照实验，普通转换不需要。

## 三个完整的命令行例子

这些命令在 Windows PowerShell、Linux 终端均可单行运行。模型按 README 放好后即可执行，默认优先本机 CUDA，无可用 CUDA 时使用 CPU。

### 例子一：使用项目自带的录音转换

```shell
python my_inference.py --source prompts/syz.wav --target prompts/tp.wav --diffusion-steps 20 --semi-tone-shift 0 --expname example-original
```

源录音是 `prompts/syz.wav`，目标音色是 `prompts/tp.wav`。结果在 `outputs/example-original`。`--semi-tone-shift 0` 表示保持原调。

### 例子二：同一条录音开启音高和转音修复

```shell
python my_inference.py --source prompts/syz.wav --target prompts/tp.wav --diffusion-steps 20 --semi-tone-shift 0 --repair-high --expname example-repaired
```

只改变修复开关，结果在 `outputs/example-repaired`。`--repair-high` 包含现有高音、转音轮廓、短暂掉八度及持续颤音检查。实际采用的修复会打印在终端。要在固定随机种子下做可复核对照，建议用网页的基线/当前效果，或下面的对比工具。

### 例子三：固定种子生成基线、修复版与逐帧报告

```shell
python pitch_compare.py --source prompts/syz.wav --target prompts/tp.wav --steps 20 --semi-tone-shift 0 --seed 42 --repair-high --out outputs/example-pitch-report
```

源录音仍为同一个 `prompts/syz.wav`。报告是 `outputs/example-pitch-report/report.html`，逐帧数值是同目录的 `frames.csv`。该输出目录必须尚不存在，再跑请换目录名。

已有自己的录音时，把 `--source` 后的路径换成自己的文件，路径有空格需用双引号包住。明确使用 CPU 时，以上任一命令加 `--device cpu`。风格和 EnergyAdapter 的组合通过原来的网页工作台使用。

## 使用自己下载的数据集

数据集不是启动 Demo 的必要条件。以自己电脑上保存的 vocadito 第 33 条为例，Windows 下假设它位于 `D:/datasets/vocadito`：

```shell
python pitch_compare.py --source D:/datasets/vocadito/Audio/vocadito_33.wav --target prompts/tp.wav --reference-f0 D:/datasets/vocadito/Annotations/F0/vocadito_33_f0.csv --region octave:8.47:8.67 --repair-high --seed 42 --steps 20 --out outputs/vocadito33-check
```

这里明确使用 **`vocadito_33.wav`**，人工标注必须是对应的 **`vocadito_33_f0.csv`**。其他电脑请改为自己的数据集路径。标注 CSV 每行两列：时间（秒）、F0（Hz），可带 `time,f0` 表头，时间递增，无有效基频的帧填 0。

`--region` 格式为 `类型:起点秒:终点秒`，可以重复传入。类型可用 `high`、`octave`、`glide`、`vibrato`、`breath`、`other`。只想观察区间外的音高也可以直接在报告里移动时间位置。

## 人工 F0 对照怎么选

- `--oracle`：配合人工标注和 `octave` 区间，只替换指定八度错误区间的有效标注。
- `--oracle-voiced`：替换整段所有具有正值人工标注的输入帧；其他帧沿用原始提取。
- `--independent-f0`：配合至少一个 `--region`，用 pYIN 对标记区间复核。

报告分别显示送入模型的 F0 和输出 WAV 中测得的 F0，便于对照输入修正与输出变化。

## 已生成音频怎么对比

`--compare` 不再生成，只分析指定的现有 WAV。例子中的两个文件路径需要换为自己实际生成的文件名：

```shell
python pitch_compare.py --source prompts/syz.wav --compare "基线=outputs/example-original/实际基线文件.wav" --compare "修复=outputs/example-repaired/实际修复文件.wav" --out outputs/existing-audio-report
```

网页的“逐帧音高对比报告”可以直接使用当前基线和当前结果，无需手动寻找文件名。

## 呼吸声

用核对过的 `<AP>` JSON，命令行添加 `--breath-labels 自己的标注.json`；标注与源 WAV 同名、同目录时可加 `--breath-sidecar`。网页也有对应上传入口。

没有标注时，可运行 `python -m modules.breath_detection --source 自己的清唱.wav --out breath-candidates.json` 生成候选，但需要逐段试听核对。候选不能直接当作可靠标注。当前恢复方法处理已有弱吸气，完全丢失的吸气不在它的能力范围内。
