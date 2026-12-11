# 男声升八度与假声感探索

在已转换的男声基线上升一个八度（**+12 半音**），检查听感是否更像假声。使用已有 YingMusic-SVC 权重进行 F0 条件移调和重新合成，没有新增训练。

## 对照设置

- M4Singer 的 Bass-1、Tenor-1、Tenor-2，各取两段，共 6 例。男性身份来自 [M4Singer 原论文](https://proceedings.neurips.cc/paper_files/paper/2022/file/2de60892dd329683ec21877a4e7c3091-Paper-Datasets_and_Benchmarks.pdf)。
- 从已有 EnergyAdapter 实验的测试清单选取；按标注最高音排序，取首尾，选择不依赖合成效果。原录音没有真声/假声标签。
- 源片段不超过 8 秒，音色参考不超过 4 秒。参考为同一歌手的另一条录音，优先不同歌曲。
- 每例生成 +0、+6、+12 半音；另生成 +12 且固定原 F0 关联动态音色残差的分支对照，共 24 条输出。
- 自动移调和 EnergyAdapter 关闭。使用相同目标参考、随机种子、30 步、CFG=0.7、BF16 生成。音高条件保留无声帧；+12 将有声 F0 乘以 2。
- 所有主要音高评分均以**转换后的 +0 输出**为基准。普通 +12 的目标为其 F0 × 2，不额外补偿八度错误或使用 DTW。Acc@50 的分母为基线有声帧，MAE 只统计双方有声帧。

## 运行

在项目根目录，使用已配置好的 `ymsvc-pitch` 环境。依赖 `experiments/pitch_shift/pitch_utils.py`、已有 M4Singer 数据与清单，以及本地模型缓存。

```bash
/home/hyx25/miniconda3/envs/ymsvc-pitch/bin/python -B -u \
  experiments/octave_style/run_experiment.py --device cuda:1
```

```bash
/home/hyx25/miniconda3/envs/ymsvc-pitch/bin/python -B -u \
  experiments/octave_style/check_pitch.py
```

上一步用 pYIN 复核 RMVPE 得分最低的 `Tenor-2_higher`；结果会在生成报告时自动加入。若只需主实验，可跳过该复核。

```bash
/home/hyx25/miniconda3/envs/ymsvc-pitch/bin/python -B -u \
  experiments/octave_style/make_report.py
```

默认目录：`experiments/octave_style/outputs/male_octave_v1/`。可通过 `--run` 另选实验目录；生成参数或输入指纹变化时需要新目录。已有结果校验 SHA256 后复用。

## 结果和试听

- `report.html`：主报告，7 张图、30 个内嵌音频。每例含原音频、音色参考、+0、+6、+12。
- `residual_ablation.html`：12 个内嵌音频，比较普通 +12 与固定动态残差的 +12。
- `audio/`：44.1 kHz 原始浮点输出，客观评分使用这些文件。
- `report_assets/audio/`：PCM16 试听音频。先按 BS.1770 响度做标量增益对齐，再对整组施加共同防削波增益；不使用压缩器或限幅器。
- `per_condition.csv`、`summary.json`、`contours/`：逐条评分、歌手宏平均、F0 曲线。
- `independent_pitch/`：pYIN 独立复核的 F0、参数、结果和对应音频指纹。
- `spec.json`、`provenance/`：固定参数、输入与代码指纹，以及按原路径保存的生成代码副本。
- `preview_manifest.json`、`report_audit.json`：试听增益、文件指纹和媒体核验。
- `listening_template.csv`：待填试听表；网页也可以选择主要听感并导出本地 JSON。

在 VSCode 按 `Ctrl+P`，粘贴报告路径，打开文件后右击编辑器标签，选择 **Open in Integrated Browser**。不要在终端中查看 HTML。图片和音频已内嵌，无需另开 HTTP 服务；是否能播放仍取决于客户端，页面会显示加载状态或错误。

## 本轮客观结果与边界

普通 +12 的歌手宏平均：实际移调 **+11.942 半音**，Acc@50 **79.47%**，MAE **131.24 cent**。`Tenor-2_higher` 的 Acc@50 为 **52.53%**，需重点核对偏离目标的帧，RMVPE 本身也可能出错。

同一低分样例经 pYIN 复核，实测 **+11.80 半音**，Acc@50 **56.22%**，MAE **512.00 cent**。两种方法均提示较多帧偏离目标，整体中位移调接近 +12 仍不能代表整段稳定跟随。这项复核也不是人工确认的真实 F0。

这只确认了整体移调和部分帧级偏差。**是否更有假声感尚未人工评定**，不能从 F0 翻倍或 CAMPPlus 相似度下降推出假声结论。试听应分开记录假声感、换人感和失真；也要先确认原录音是否已有假声感。低音男声升八度可能仍处于普通音区，高音男声则可能超过该歌手的录制音域。

这是带标签的探索性试听，不是正式盲听或声带生理验证；同歌手重合成也不能代表陌生歌手泛化。固定动态残差的对照仅隔离该分支，其他 F0 条件仍参与合成。
