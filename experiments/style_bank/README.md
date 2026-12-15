# GTSinger 多风格候选向量与试听

沿用气声实验的小子集方案，提取六种技巧和十个全局标签，共 16 个候选方向。方向与精选试听已集成到 Demo，没有新增训练。

- 技巧：混声、假声、气声、咽音、颤音、滑音；每种 18 对同歌手、同歌词录音，按歌曲和歌手等权平均差向量。
- 情绪：快乐、悲伤；速度：慢、中、快；音区：低、中、高。使用同歌手跨歌曲的类别中心减去均衡中心。当前音区子集中，覆盖完整三类的歌手只有 ZH-Alto-1。
- 演唱方式：流行、美声。标注中两类来自不同歌手，因此提取的是含身份差异的类别差向量，单独标记。
- 239 条音频用于表征与真实样例，按歌名划分提取/试听集合。排除两条缺失路径，非规范情绪值不用于情绪类筛选。
- 两组转换试听，分别使用 Alto、Tenor 目标参考；每种方向生成 α=2、4、6，共 96 条输出，并与 α=0 基准比较。

报告：`outputs/gtsinger_styles_v1/report.html`。音频与图表内嵌，展开风格后加载播放器。使用 VSCode 的 **Open in Integrated Browser** 打开。

源 F0、输出长度、自然参考提示和种子固定。速度/音区方向不直接触发变速或移调；颤音/滑音也未叠加专门的 F0 编辑。先试听，再分别评价风格强度、换人感与失真。

## 复现

需已有 `data/GTSinger/processed/All/metadata.json` 和 README 中的 SVC 模型缓存。在项目根目录激活 `ymsvc-pitch` 环境：

```bash
python -B -u experiments/style_bank/prepare.py
python -B -u experiments/style_bank/run.py --stage extract --device cuda:0
python -B -u experiments/style_bank/run.py --stage synthesize --device cuda:0
python -B -u experiments/style_bank/report.py
python -B -u experiments/style_bank/check.py
python -B -u experiments/style_bank/score_ssim.py --device cuda:0
```

`style_bank.pt` 保存原始候选方向和类别中心；`manifest.json` 保存数据清单；`spec.json` 保存生成输入指纹；`per_condition.csv` 保存辅助指标；`listening_template.csv` 用于填写人工试听评分。

## α 与 S-SIM

用 CAMPPlus 对原始生成 WAV 和未修改的目标自然参考提取嵌入，计算余弦相似度。同时保存输出相对于 α=0 转换基准的相似度。评分覆盖 16 种风格 × 2 个固定样例 × α={0,2,4,6}，其中 α=0 共用基准。

`ssim_per_pair.csv` 保存逐样例分数；`ssim_summary.csv` 和 `ssim_summary.json` 保存两例的均值与范围；`ssim_provenance.json` 保存音频、模型和脚本指纹；`figures/ssim_vs_alpha.png` 为完整对照图。重新运行评分会复用带指纹的嵌入缓存。

运行 `python demo/prepare_assets.py` 后，Demo 的“S-SIM 分析”页提供风格筛选、参照切换和图表下载。数据随 Demo 资源包保存，克隆后无需原始数据集或重新评分。

本轮气声的目标参考 S-SIM 在 α=0、2、4、6 时约为 0.766、0.733、0.649、0.580。多数方向随 α 增大，音色相似度下降；两例结果仅用于观察本轮趋势。CAMPPlus 也用于方向提取，分数衡量声线相似度，不能替代风格效果试听。

数据与相应变换音频使用 [GTSinger 的 CC BY-NC-SA 4.0 许可](https://huggingface.co/datasets/GTSinger/GTSinger/blob/main/dataset_license.md)。[数据格式](https://github.com/AaronZ345/GTSinger/blob/main/docs/data-format.md) · [论文](https://openreview.net/pdf?id=z64azPC6Nl)
