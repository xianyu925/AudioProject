# 整体移调控制实验

实验位于 `experiments/pitch_shift/`，原 `experience` 路径已迁移；原始音频和评分保留。

本实验开放 YingMusic-SVC 已有的 F0 条件控制，不训练新模型；EnergyAdapter 和输出增益均关闭。

## 控制定义

- `s=-1`：在自动转换的基础上降低一个半音。
- `s=-2`：降低一个全音。
- 用户操作和主评分的零点均为转换后的歌声。额外 `0` 是转换基线，不表示与原始源歌声保持同一绝对音高。主要期望 F0 为 `F0_baseline * 2^(s/12)`。
- 默认 `--base-mode auto`：每个配对只计算一次自动八度移调 `k`，五档共用它，最终源 F0 移调为 `k+s`。
- 若 `k=12`、`s=-2`，最终相对源歌声为 `+10` 半音。
- 使用 `--base-mode source` 可关闭自动八度匹配，此时 `k=0`；必须放入另一个输出目录，避免混用结果。
- 原参考歌声的 F0 和音色条件保持不变，只修改源 F0。源 F0 关联的音色残差会重新计算。

## 固定数据

复用上一轮已固定的 NUS-48E 20 个配对：10 位源歌手各一段，目标 ADIZ、JLEE。每个源片段 8 秒、参考 4 秒，源文件和时间起点来自 `experiments/energy_adapter/outputs/m4_energy_v1/evaluation/disjoint/examples.json`。这是为了复用固定片段，不按本轮成绩挑选音频。

默认测试 `-2 -1 0 1 2` 五档，共 100 条输出。原始音频、模型和已有实验不改动。

## 运行

从项目根目录执行；更换 GPU 时调整 `--device`。

```bash
/home/hyx25/miniconda3/envs/ymsvc-pitch/bin/python -B -u \
  experiments/pitch_shift/check_metrics.py
```

```bash
/home/hyx25/miniconda3/envs/ymsvc-pitch/bin/python -B -u \
  experiments/pitch_shift/run_experiment.py --device cuda:1
```

可先加 `--limit 1` 验证一个配对，再运行原命令继续。已完成且指纹一致的配对会复用；音频内容会校验 SHA256。更改步数、CFG、移调档位、模型或实现时，使用新的 `--run` 输出目录。

```bash
/home/hyx25/miniconda3/envs/ymsvc-pitch/bin/python -B -u \
  experiments/pitch_shift/make_report.py
```

默认输出：

```text
experiments/pitch_shift/outputs/nus20_v1/
├── spec.json             # 参数、代码、模型和输入文件指纹
├── pairs.json            # 配对和原始文件时间起点
├── audio/                # 原始浮点 WAV，五档及源/参考音频
├── contours/             # 源 F0、期望 F0、输出 F0
├── records/              # 单配对完整评分，支持复用
├── per_condition.csv     # 逐配对、逐移调档位成绩
├── summary.json          # 按源歌手宏平均
├── report.html           # 图片、音频和下载数据均内嵌的离线报告
├── report_assets/        # 图表与试听 PCM16 文件
└── report_audit.json     # 资源、音频、评分和时长检查
```

## 如何评分

1. **主指标：相对转换基线的控制准确性**：输出与 `F0_baseline * 2^(s/12)` 比较，衡量在已经转换的歌声上再升降半音的响应。
2. **辅助指标：相对源 F0 的总移调跟随**：输出与 `F0_source * 2^((k+s)/12)` 比较。Acc@50 的分母是对应参考有声帧，输出无声也计为失败；MAE 只取双方有声帧。
3. **实测移调量**：逐帧输出与零档输出的有声音分差中位数，除以 100 得到半音。平均值还可能掩盖局部错误，因此同时报告逐帧指标。
4. 记录浊音覆盖、清浊误报、CAMPPlus 相似度、能量变化、时长差及 F0 超出模型嵌入范围的比例。

所有方法固定参考、内容、随机噪声、30 步生成和 CFG=0.7，采用 BF16 生成。评分保持 10 ms 原位时间轴；不做 DTW，也不消除额外八度错误。缺失的输出帧按无声处理。

这里只测短片段的 ±2 半音效果，不能据此宣称任意降调、整首转换、歌词可懂度或主观音质都可靠。本轮没有测试与 EnergyAdapter 的联合控制。

## 在 VSCode 中查看报告

在 VSCode 编辑区按 `Ctrl+P`，输入 `experiments/pitch_shift/outputs/nus20_v1/report.html`。打开文件后，在顶部标签页右键选择 **Open in Integrated Browser**。远程预览需要启用 `workbench.browser.enableRemoteProxy`，并保持浏览器存储为 `default`。

报告使用内嵌 PCM16 音频，并预加载时长。若客户端仍不能播放，播放器下方会显示媒体错误；文件解码核验不等于对你的客户端播放能力作保证。

## 样例审计

`audit_case.py` 核验用户指出的 `nus_JTAN_07_to_JLEE`：原始片段和源文件 SHA、报告内嵌试听与磁盘文件的映射、采样率、共同增益和 PCM16 量化误差；另以独立的 pYIN 复核源歌声至转换基线的八度变化。审计不修改生成结果或原始评分。

```bash
/home/hyx25/miniconda3/envs/ymsvc-pitch/bin/python -B -u \
  experiments/pitch_shift/audit_case.py
```
