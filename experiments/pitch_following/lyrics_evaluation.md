# 歌词自动评估说明

40 条源录音和 80 条输出的 Whisper large-v3-turbo 转写已由 `evaluate_lyrics.py` 完成。当前使用 `score_lyrics_wer.py` 复用这 120 条转写，仅计算词级 WER。

模型固定为 `openai/whisper-large-v3-turbo` 的 `41f01f3fe87f28c78e2fbf8b568835947dd65ed9` 版本。模型、分词器和规范化文件的 SHA256 保存在 `checkpoints/lyrics_asr/whisper-large-v3-turbo/download_manifest.json`，运行配置和输入音频指纹另行保存在实验输出中。

## 当前可测量的内容

由于没有人工核验的词级参考歌词，默认模式为 `asr_consistency_wer`：将源录音的自动转写作为伪参考，与对应输出的自动转写比较。

- `asr_disagreement_wer`：词级编辑距离 ÷ 源转写词数。
- 编辑距离包含替换、删除和插入；错误率可以超过 100%，不截断。
- 每个配对先独立评分，然后在源歌手内平均，最后对源歌手等权平均。
- 95% 区间为源歌手聚类 bootstrap，2000 次，种子 2026。

该指标衡量 ASR 文本的变化，不是对真实歌词的错误率，也不是人的听懂率。源和输出共同识别错误可能不产生差异，输出识别纠正了源识别错误也可能产生差异。因此不能将 `1 − asr_disagreement_wer` 报告为歌词可懂度。

## 识别协议

完整录音统一加载为 16 kHz 单声道，不使用额外 VAD、音高校正或歌词提示。固定英语和转写任务，使用贪心解码、关闭前段文本条件，采用 Whisper 原生带时间戳的顺序长音频推理。特征提取显式设置 `truncation=False`，防止只处理前 30 秒。文本使用模型对应的 `Whisper EnglishTextNormalizer` 统一处理大小写、标点、缩写和数字。

运行以下命令仅从已有转写重新计算 WER，无需 GPU：

```bash
/home/hyx25/miniconda3/envs/ymsvc-pitch/bin/python -B -u \
    experiments/pitch_following/score_lyrics_wer.py
```

WER 评分输出目录为 `outputs/nus48e_full/conversion/seed_2026/lyrics/whisper_large_v3_turbo_v1/scores/asr_consistency_wer/`，包含逐配对、分歌手和总体结果。

## 完成人工歌词后计算标准 WER

`reference_review.csv` 每条源录音一行，共 40 行。`draft_text` 是自动生成的待核验草稿，不会自动填入真实参考列。核验时只听源录音，逐条填写：

| 字段 | 填写要求 |
|---|---|
| `reference_text` | 与实际演唱一致的完整歌词，保留实际重复或漏唱情况 |
| `review_status` | 完成核验后填写 `approved` |
| `reviewer` | 核验者标识 |
| `notes` | 可选，记录不确定内容和非词发声的处理 |

保留 `audio_id` 和 `audio_sha256`，用于与原始音频对应。脚本不会覆盖已有的核验表。所有 40 条均核验后，运行 `score_lyrics_wer.py --references-csv <核验表路径>`：源与输出都与同一真实歌词比较，分别得到源 WER、输出 WER、配对 ΔWER，保存到独立的 `scores/verified_reference_wer_only/`。未核验的草稿会被拒绝。

人的歌词可懂度仍需要独立听者盲听转写；本脚本不会把自动识别标记为听者测试。

方法依据：[Whisper 模型与长音频接口](https://huggingface.co/openai/whisper-large-v3-turbo)、[JiWER 编辑距离指标](https://jitsi.github.io/jiwer/)。
