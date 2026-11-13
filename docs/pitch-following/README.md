GitHub 文档页可点击各段音频的文件链接；带播放器的版本为本目录的 `index.html`。

在线播放使用完整录音的 MP3 试听副本；每个播放器下方提供原始 WAV 下载。

# YingMusic-SVC 清唱转换评估实验报告

## 1. 实验目的

在清唱小子集上评估YingMusic-SVC的音高跟随、清浊音错误和歌词可懂度。

## 2. 数据与实验设置

采用 NUS-48E 的 `sing` 清唱录音。该语料包含 12 位歌手的英语演唱及对应朗读录音，并提供音素级时间标注。

> 由于男女声声域具有差别，所以若跨性别转换差距八度，视为同一音高。

| 项目 | 设置 |
|---|---|
| 目标歌手 | ADIZ、JLEE |
| 源歌手 | JTAN、KENN、MCUR、MPOL、MPUR、NJAT、PMAR、SAMF、VKOW、ZHIY |
| 源录音 | 每位源歌手 4 条，共 40 条 |
| 固定目标参考 | `ADIZ/sing/01.wav`、`JLEE/sing/05.wav`，推理使用各自前 25 秒 |
| 转换配对 | 40 条源录音 × 2 个目标，共 80 对 |
| 模型权重 | `checkpoints/YingMusic-SVC/YingMusic-SVC-full.pt` |

80 个配对均完成转换和 F0 提取，输出总时长约 188.03 分钟。本批次实际移调分布为：0 半音 46 对、+12 半音 34 对，无 −12 半音样本。

## 3. 评估方法

### 3.1 音高提取与时间对齐

采用项目自带的 RMVPE，统一提取源录音和转换输出的 F0。

### 3.2 音高跟随指标

在参考和输出均有声的帧上，计算绝对音分误差：

`e(t) = |1200 × log2(输出 F0(t) / 参考 F0(t))|`。

| 指标 | 定义 |
|---|---|
| Acc@50 | 输出有声且 e(t) < 50 cent 的帧数 ÷ 参考有声帧数 |
| F0 MAE | 参考与输出均有声的帧上的平均绝对音分误差 |

### 3.3 清浊音错误指标

| 指标 | 定义 |
|---|---|
| 浊音覆盖率 | 双方有声帧数 ÷ 参考有声帧数 |
| 浊音漏检率 | 参考有声、输出无声的帧数 ÷ 参考有声帧数，即 1 − 浊音覆盖率 |
| 清音误报率 | 参考无声、输出有声的帧数 ÷ 参考无声帧数 |

漏检率与误报率的分母不同，不能直接相加作为总体错误率。本实验未剔除静音帧，因此清音误报率也包含源静音区间中的输出有声检测。

## 4. 实验结果

### 4.1 总体结果

以下均为源歌手等权平均；浊音漏检率及其区间由覆盖率取补集得到。

| 维度 | 指标 | 实测值 | 95% 置信区间 |
|---|---|---|---|
| 音高跟随 | Acc@50 | 93.80% | 93.23%–94.34% |
| 音高跟随 | F0 MAE | 16.17 cent | 15.49–16.86 cent |
| 清浊音 | 浊音覆盖率 | 98.67% | 98.25%–99.03% |
| 清浊音 | 浊音漏检率 | 1.33% | 0.97%–1.75% |
| 清浊音 | 清音误报率 | 2.40% | 1.97%–2.84% |
| 歌词内容 | WER | 3.02% | 1.47%–5.07% |

![各源歌手的音高跟随分布：全部 80 个配对的 Acc@50 和 F0 MAE](figures/02_pitch_distribution.png)

作为补充，将全部配对帧直接累计，得到有声漏检 10,449 帧、无声误报 6,589 帧，共 1,128,260 个参考帧。因此，按帧累计的总体有声／无声不一致率为 1.51%。这是帧级微平均结果，与上表按歌手宏平均且使用不同分母的两项错误率应分开解读。

![各源歌手的浊音漏检率和清音误报率，含总体宏平均参考线](figures/03_voicing_errors.png)

### 4.2 按目标歌手分组

| 目标歌手 | 配对数 | Acc@50 | F0 MAE | 浊音覆盖率 | 清音误报率 |
|---|---:|---:|---:|---:|---:|
| ADIZ | 40 | 93.58% | 16.47 cent | 98.80% | 2.81% |
| JLEE | 40 | 94.02% | 15.87 cent | 98.55% | 1.99% |

最低 Acc@50 配对为 `KENN_12_to_ADIZ`，为 88.37%；最高 MAE 配对为 `MPUR_14_to_ADIZ`，为 23.31 cent。这两例可用于后续试听和参考 F0 复核，当前指标不能区分误差来自转换过程还是音高提取。

![最低 Acc@50 配对 KENN_12_to_ADIZ 的完整 F0 曲线与局部放大，灰色区域标记清浊音不一致](figures/04_pitch_example.png)

**试听：`KENN_12_to_ADIZ`（最低 Acc@50，+12 半音）**

原音频 KENN（53.27 秒）：

<audio id="audio-1" controls preload="metadata" aria-label="KENN_12 原音频">
  <source src="audio/mp3/KENN_12_source.mp3" type="audio/mpeg">
  <source src="audio/wav/KENN_12_source.wav" type="audio/wav">
</audio>

[下载原始 WAV](audio/wav/KENN_12_source.wav) · [打开 MP3 试听副本](audio/mp3/KENN_12_source.mp3)

转换音频 ADIZ（53.27 秒）：

<audio id="audio-2" controls preload="metadata" aria-label="KENN_12_to_ADIZ 转换音频">
  <source src="audio/mp3/KENN_12_to_ADIZ_converted.mp3" type="audio/mpeg">
  <source src="audio/wav/KENN_12_to_ADIZ_converted.wav" type="audio/wav">
</audio>

[下载原始 WAV](audio/wav/KENN_12_to_ADIZ_converted.wav) · [打开 MP3 试听副本](audio/mp3/KENN_12_to_ADIZ_converted.mp3)

**试听：`MPUR_14_to_ADIZ`（最高 F0 MAE，0 半音）**

原音频 MPUR（154.74 秒）：

<audio id="audio-3" controls preload="metadata" aria-label="MPUR_14 原音频">
  <source src="audio/mp3/MPUR_14_source.mp3" type="audio/mpeg">
  <source src="audio/wav/MPUR_14_source.wav" type="audio/wav">
</audio>

[下载原始 WAV](audio/wav/MPUR_14_source.wav) · [打开 MP3 试听副本](audio/mp3/MPUR_14_source.mp3)

转换音频 ADIZ（154.74 秒）：

<audio id="audio-4" controls preload="metadata" aria-label="MPUR_14_to_ADIZ 转换音频">
  <source src="audio/mp3/MPUR_14_to_ADIZ_converted.mp3" type="audio/mpeg">
  <source src="audio/wav/MPUR_14_to_ADIZ_converted.wav" type="audio/wav">
</audio>

[下载原始 WAV](audio/wav/MPUR_14_to_ADIZ_converted.wav) · [打开 MP3 试听副本](audio/mp3/MPUR_14_to_ADIZ_converted.mp3)

## 5. 歌词自动评估与结果

识别使用 `openai/whisper-large-v3-turbo`。

仅计算词级 WER：`(替换词数 + 删除词数 + 插入词数) / 参考词数`。本次参考为源录音的自动转写，因此结果表示词级 ASR 转写差异率。

| 目标歌手 | 配对数 | WER |
|---|---:|---:|
| ADIZ | 40 | 3.10% |
| JLEE | 40 | 2.95% |

按源歌手分组，MPUR 和 ZHIY 的词级转写差异较高，分别为 8.60% 和 8.34%；其余源歌手为 0.46%–3.41%。差异最大的配对为 `MPUR_02_to_JLEE`，为 14.71%。

对差异较大的样本检查编辑项，发现 `so/sew`、`note/knot` 等同音拼写变化，以及唱名、非词发声的识别和规范化差异。这些因素可能增大词级差异，不能视为同等程度的发音损失；当前结果保留了预先冻结的规范化规则，未针对这些样本事后调分。

**试听：`MPUR_02_to_JLEE`（最大 ASR 词级转写差异，0 半音）**

原音频 MPUR（71.65 秒）：

<audio id="audio-5" controls preload="metadata" aria-label="MPUR_02 原音频">
  <source src="audio/mp3/MPUR_02_source.mp3" type="audio/mpeg">
  <source src="audio/wav/MPUR_02_source.wav" type="audio/wav">
</audio>

[下载原始 WAV](audio/wav/MPUR_02_source.wav) · [打开 MP3 试听副本](audio/mp3/MPUR_02_source.mp3)

转换音频 JLEE（71.65 秒）：

<audio id="audio-6" controls preload="metadata" aria-label="MPUR_02_to_JLEE 转换音频">
  <source src="audio/mp3/MPUR_02_to_JLEE_converted.mp3" type="audio/mpeg">
  <source src="audio/wav/MPUR_02_to_JLEE_converted.wav" type="audio/wav">
</audio>

[下载原始 WAV](audio/wav/MPUR_02_to_JLEE_converted.wav) · [打开 MP3 试听副本](audio/mp3/MPUR_02_to_JLEE_converted.mp3)

## 6. 结论

在本次 NUS-48E 清唱小子集、固定两个目标参考和单一生成种子条件下，允许项目预先决定全局八度移调后，YingMusic-SVC 的 RMVPE 参考 Acc@50 为 93.80%，双方有声帧上的 F0 MAE 为 16.17 cent；浊音漏检率为 1.33%，清音误报率为 2.40%。源与输出的词级 ASR 转写差异率为 3.02%。
