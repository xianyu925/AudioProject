# Demo assets

`catalog.json` 保存 52 组实验的展示说明、概览指标、音频和图表索引。`media/` 包含按 SHA256 去重的 PCM16 WAV 与 PNG；`energy_adapter.pt` 是最终 disjoint 实验导出的小型 Adapter 权重。`style_bank.pt` 保存 16 个 GTSinger 候选风格方向及提取方法、模型和数据指纹。`breathy_direction.pt` 保留首轮气声方向，供一致性检查。清单记录每个文件的 SHA256 和大小。

清单中的 `style_ssim` 保存 16 种风格在 α=0、2、4、6 时的 CAMPPlus 余弦相似度，分别以目标自然参考和 α=0 转换基准为参照。每点为两个固定样例的均值及范围；完整对照 PNG 也随资源包提供。

音频来自 NUS-48E、M4Singer、GTSinger、原项目 prompts，以及相应实验生成结果。这里只保存 demo 使用的精选片段；原数据和素材沿用各自许可。GTSinger 数据与相应改编音频采用 [CC BY-NC-SA 4.0](https://huggingface.co/datasets/GTSinger/GTSinger/blob/main/dataset_license.md)。

不包含主 SVC、RMVPE、CAMPPlus、Whisper 或 BigVGAN 权重。运行转换功能仍需按项目说明准备这些模型；实验试听库不依赖完整训练数据或本地实验输出目录。

维护者可在具备原始实验结果的机器上运行 `python demo/prepare_assets.py` 更新资源包。普通克隆使用者直接保留本目录即可，无需重建资源包。
