# 气声风格向量实验

选用 [GTSinger](https://huggingface.co/datasets/GTSinger/GTSinger)，利用同歌手、同歌词的自然演唱与气声演唱配对，验证“向量相减，再注入”的方法。

- 参考歌手：ZH-Alto-1、ZH-Tenor-1。
- 18 对录音、6 首歌曲用于提取；4 对录音、4 首其他歌曲用于试听参考。按歌名全局划分。
- 使用项目已有的 CAMPPlus 提取 192 维向量。先计算每对 `E(气声) − E(自然)`，再按歌曲、歌手等权平均。
- 将方向加到目标参考向量上，保留参考向量的范数。关闭自动八度移调，固定源 F0、种子、30 步及 CFG 0.7。
- 4 组跨歌手转换，每组包含基准、反向、0.5 / 1 / 2 倍注入、跨歌手方向、随机方向及气声参考替换，共 32 条生成音频。

这是候选风格方向的试听实验，没有新增训练。CAMPPlus 是说话人编码器；风格感与换人感分开判断。

## 查看试听

报告位于 `outputs/gtsinger_breathy_v1/report.html`，含图表和 44 个内嵌音频，可离线打开。使用 VSCode 时，按 `Ctrl+P` 输入该文件路径，打开后选择 **Open in Integrated Browser**。

先听真实的自然/气声参考，再比较转换基准、α = 1、跨歌手方向和气声参考替换。试听音频做响度对齐；客观评分使用原始浮点输出。

## 增大 α 试听

新增 α = 3、4、6，与原 α = 0、1、2 并排试听。源音频、参考、候选方向、种子和生成参数一致。

```bash
python -B -u experiments/style_vector/sweep_alpha.py --device cuda:0
```

新报告位于 `outputs/gtsinger_breathy_alpha_v1/report.html`，含 4 组、40 个内嵌播放器和强度响应图。建议按 **α = 0 → 2 → 4 → 6** 比较，分别判断气声感、换人感和失真。原始报告和音频保留。

## 复现

在项目根目录激活 `ymsvc-pitch` 环境后执行：

```bash
python -B -u experiments/style_vector/prepare.py
python -B -u experiments/style_vector/extract_vectors.py --device cuda:0
python -B -u experiments/style_vector/synthesize.py --device cuda:0
python -B -u experiments/style_vector/make_report.py
python -B -u experiments/style_vector/check_experiment.py
```

数据默认通过 ModelScope 镜像下载到 `data/GTSinger/`，逐条验证 SHA256。`style_vectors.pt` 保存总体、逐歌手及排除目标歌手后的方向；`manifest.json` 保存数据配对；`spec.json` 保存生成参数及输入指纹。`listening_template.csv` 可填写气声感、音色相似度和质量评分。

原始数据与转换音频按 [GTSinger 的 CC BY-NC-SA 4.0 许可](https://huggingface.co/datasets/GTSinger/GTSinger/blob/main/dataset_license.md)使用；数据结构见[官方说明](https://github.com/AaronZ345/GTSinger/blob/main/docs/data-format.md)。
