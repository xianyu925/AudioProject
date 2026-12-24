# YingMusic Studio

[课程验收记录、实验数据与现场操作](docs/acceptance/README.md)

## 带伴奏歌曲转换

在转换页一键载入约 36 秒的带伴奏示例，或从“选择演唱示例”载入 JTAN、MPUR、KENN 连续清唱。首次启动使用仓库已有素材，在 `demo/.cache/catalog` 本地缓存长片段，无需联网。额外的《晴天》、OpenCpop 2092 和预转换试听仅在本机有对应 `demo/outputs/local_presets` 文件时显示。

生成基准、应用调整或恢复基准后，页面对齐显示转换前后的人声 F0。带伴奏输入以分离出的主唱为对照。曲线显示实际音高，RMSE 在共同有声帧上扣除设定移调，清浊不一致率按对齐帧计算。该图用于观察换声过程，无法单独量化人声分离误差。

网页与命令行共用 `modules/song_mix.py`。网页勾选“带伴奏歌曲”，上传最长 120 秒的混音和干净的目标音色参考，点击“生成转换基准”。两路试听和下载均含伴奏。更改分离方法、人声增益、动态跟随或混响后重新生成基准。演示原调时关闭自动匹配音区并保持额外移调为零。清唱输入保持默认不勾选。

离线运行前准备好主模型和至少一种分离权重。分离器不会在现场自动下载文件。

- `auto` 优先使用 [YingMusic BS-RoFormer](https://modelscope.cn/models/GiantAILab/YingMusic-SVC/resolve/master/bs_roformer.ckpt)，权重路径为 `checkpoints/bs_roformer.ckpt`。安装 requirements.txt 中的 beartype 和 rotary-embedding-torch。也可用 `roformer` 明确指定。模型以 8 秒窗口分出主唱、和声和乐器，仅将主唱送入转换模型，最后加回原和声与乐器。
- 没有上述权重时，`auto` 使用 TorchAudio HDEMUCS_HIGH_MUSDB_PLUS。将 `hdemucs_high_trained.pt` 放进 `checkpoints/`，或设置环境变量 `SVC_DEMUCS`。此路径以 10 秒窗口估计人声，从混音中减去该人声得到伴奏，和声可能一起被换声。可选原始分离 `raw`、频带校正 `calibrated` 或神经校正 `neural`。自动模式优先采用已通过验证的神经校正。

在项目根目录运行以下命令，替换两条音频路径。主模型和辅助权重按下文准备，离线时使用现有 HF_HUB_CACHE 并设置 HF_HUB_OFFLINE=1。

```shell
python my_inference.py --song --source mix.wav --target reference.wav --semi-tone-shift 0 --vocal-db 0 --separation auto --expname song_demo
```

每次输出位于 `outputs/song_demo/song_<id>/`。source.wav 为分离后送入 SVC 的人声，backing.wav 为伴奏，vocals/ 保存转换人声，song.wav 为 44.1 kHz 回混成品。网页把分轨存到对应的 demo/outputs 会话目录，F0 报告比较独立人声。CLI 默认最多取 25 秒参考，网页最多取 5 秒。两端均保留清唱入口。

两种分离器均按 50% 重叠加权拼接。回混按原人声 RMS 调整转换声电平，保留伴奏声道并为峰值留余量。默认对转换声做 55 Hz 高通，参考分离主唱的响度变化缓慢调节音量并衰减停顿处的声音。加 `--static-mix` 关闭这组处理。可用 `--room 5` 添加少量短混响（0–20，默认 0），用 `--vocal-db -2` 降低主唱 2 dB。若有原声残留，先单听 backing.wav 判断是否来自伴奏。运行 `python test_song_mix.py` 可检查拼接、声道与时长。

### 音准优选（实验功能）

在歌曲模式勾选“音准优选”，或在上面的命令后加 `--pitch-choice --take-seed 42`。需要 pyworld。分离一次后用连续三个随机种子生成完整人声，整段选择一版，显存按单次生成使用，耗时会增加。网页随后编辑沿用选中种子，不重新择优。默认关闭。

用 WORLD DIO 与 StoneMask 每 10 ms 提取音高，比较移调后的分离主唱和转换人声。原主唱有音高且局部 RMS 超过第 95 百分位的 8% 才计分。有效帧不足 50 时只生成一版。每帧以绝对音分误差计分，上限 600，未检测到目标音高记 300，平均分越低越好。该启发式分数只用于筛选，不代表听感。分离主唱仍可能含伴奏，音高检测也会出错。可在 settings.json 的 pitch_choice 下检查每版的分数、漏检帧和偏差超过 100 音分的帧数。

### 伴奏里还能听到原唱时

在“带伴奏歌曲”的分离方法中选择“轻量残声抑制”（命令行 `--separation adaptive`），或“二次残声抑制”（`--separation guarded`，需要同时准备三轨和 Demucs 权重）。默认的自动模式保留原有行为。两种方法都只清理乐器轨，和声原样回混。若原唱残留来自和声轨，改善可能很小。[对照实验和复现步骤](docs/acceptance/bleed.md)

### 对照间奏残声

开启动态跟随后，系统按 20 ms 分帧，对照分离主唱与转换声的短时响度。在原主唱较弱而转换声明显过响时，平滑衰减转换声。计算时保留前后各 80 ms 的余量，减少误伤短停顿与尾音。若原主唱本身被分离器漏掉，弱唱仍可能被压低，可关闭动态跟随对照。

已有命令行生成的歌曲可以复用分轨，无需重新跑模型。将下面的路径替换成实际输出目录，按歌曲长度指定感兴趣的起止秒数。

```shell
python remix_saved_song.py outputs/song_demo/song_abc123 --region 0 4.2 --region 5 10
```

结果在该目录的 `remix/song.wav` 和 `remix/levels.json`，重复运行会更新这两个文件。对比时先还原峰值缩放，再减去同一条伴奏，以 dBFS 记录回混人声的 RMS。这个数值衡量音量变化，不评价音高和音色。

### 分离校正实验

使用已有 104 条同一时轴的 clean.wav、mix.wav、separated.wav 三元组，运行 `python fit_vocal_calibration.py <数据根目录> configs/vocal_calibration.json`。固定种子 2026，片段级随机划分 64/20/20。用训练集拟合 8 个频带 × 12 个人声与背景幅度比区间的正则化增益，验证集选择校正强度。原始分离模型权重冻结。使用 `--separation raw` 可关闭校正。

随后执行 `python train_vocal_mask.py <数据根目录> configs/vocal_mask.json`，用相同划分训练一个 10 → 24 → 1 的小网络，利用主唱与背景的局部频谱特征估计增益。校正仅作用于 Demucs 主唱。BS-RoFormer 独立推理。运行 `python compare_song_separators.py <数据根目录> configs/separator_comparison.json` 可将三轨分离分数与已存的三组 Demucs 分数逐条比较。更换三元组时应从头依次执行三步。

指标为分离主唱相对于干净主唱的 44.1 kHz 全片 SI-SDR，单位 dB，越高越好。数据按片段划分，歌手和曲目可能重叠。此指标不能代替对最终换声的音准、音色和伴奏残留的试听。

| 方法 | 验证集 20 条 | 留出测试集 20 条 |
| --- | ---: | ---: |
| 原始 Demucs | 2.77 | 4.47 |
| Demucs + 频带校正 | 2.93 | 4.72 |
| Demucs + 神经校正 | 3.40 | 5.09 |
| YingMusic BS-RoFormer | 6.85 | 8.80 |

根据验证集结果，自动模式优先选择三轨分离。测试集上，三轨分离有 20 条超过原始 Demucs，18 条超过神经校正版。详见[逐条对照结果](configs/separator_comparison.json)。

本地整合版保留原有 Demo 架构，并接入音高、转音与标注吸气恢复。默认优先使用运行这份代码的电脑上的 CUDA GPU；CUDA 不可用时使用本机 CPU。操作说明见 [整合版使用说明](整合版使用说明.md)。


基于 [YingMusic-SVC](https://github.com/GiantAILab/YingMusic-SVC) 的歌声转换与可控生成实验项目，提供可录音、可上传、可试听的 Web Demo。

- 根据参考音频转换音色，调整音高、音量与 EnergyAdapter 能量。
- 提供 16 种风格特征控制，涵盖唱法、情绪、速度与音区。
- 内置实验对照试听，以及风格强度 α 与音色相似度 S-SIM 的交互图表。

先准备 Git、Python；使用 NVIDIA GPU 时还需安装对应驱动，再克隆项目。已有 Python 环境可以直接使用，Conda 不是必需条件。

```shell
git clone https://github.com/xianyu925/AudioProject.git
cd AudioProject
```

## 环境配置

歌声转换优先使用 NVIDIA CUDA 显卡；无可用 CUDA 时回退到 CPU。试听素材随仓库提供。

**1. 选择 Python 环境**

已有合适的环境可以跳过这一步；需要隔离时可选用原项目的 Conda 配置：

```shell
conda create -n ymsvc-pitch python=3.10 -y
conda activate ymsvc-pitch
python -m pip install --upgrade pip
```

**2. 安装音频依赖**

**Linux（Ubuntu / Debian）**

```bash
sudo apt-get update
sudo apt-get install -y ffmpeg libsndfile1
```

**Windows**

在已激活的 Conda 环境中安装 [FFmpeg](https://anaconda.org/conda-forge/ffmpeg)：

```shell
conda install -c conda-forge ffmpeg -y
```

**安装后检查**

```shell
ffmpeg -version
ffprobe -version
```


**3. 安装 PyTorch 和项目依赖**

```shell
python -m pip install torch==2.7.1 torchvision==0.22.1 torchaudio==2.7.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -m pip check
```

只有 CPU 的电脑，将上面的 PyTorch 安装命令换成以下命令，再安装 `requirements.txt`：

```shell
python -m pip install torch==2.7.1 torchvision==0.22.1 torchaudio==2.7.1 --index-url https://download.pytorch.org/whl/cpu
```


**4. 检查实际计算设备**

```shell
python -c "from demo.runtime import resolve_device; import torch; d=resolve_device(); print('PyTorch:', torch.__version__); print('Device:', d); print('Compute:', (torch.ones(1, device=d) * 2).item())"
```

## 模型准备

Linux 和 Windows 使用相同命令。在运行项目的 Python 环境中联网下载模型：

```shell
hf download GiantAILab/YingMusic-SVC YingMusic-SVC-full.pt --revision da6b73938afeb7ede4c8d93ef007af2abb04ef49 --local-dir checkpoints/YingMusic-SVC
hf download lj1995/VoiceConversionWebUI rmvpe.pt --cache-dir checkpoints
hf download funasr/campplus campplus_cn_common.bin --cache-dir checkpoints
hf download nvidia/bigvgan_v2_44khz_128band_512x config.json bigvgan_generator.pt --cache-dir checkpoints/hf_cache
hf download openai/whisper-small config.json model.safetensors preprocessor_config.json --cache-dir checkpoints/hf_cache
```

模型下载后从本地加载。精选试听音频、EnergyAdapter 权重和风格方向文件随仓库提供。

## 启动 Demo

Linux 和 Windows 均在项目根目录执行：

```shell
python -B -u demo/app.py --port 7861
```

浏览器访问 <http://127.0.0.1:7861>。上传或录制源歌声，选择目标参考，生成转换基准后即可调整音高、风格、能量与音量。风格强度 α 的范围为 0–6，0 表示关闭。

“实验试听室”提供风格与控制效果对照；“S-SIM 分析”展示两个固定样例的平均音色相似度曲线，支持风格筛选、参照切换和图表下载。速度与音区标签控制风格特征；整体移调使用音高滑块。

- `--device cuda:0`：使用第 1 张显卡；第 2 张使用 `cuda:1`。
- 不指定设备或传 `--device auto`：优先本机 CUDA，无可用 CUDA 时使用本机 CPU。
- `--device cpu`：明确使用 CPU；建议先用短清唱、20 步，推理会明显更慢。
- `--port 7861`：设置网页端口。
- 首次转换时加载模型。保持终端运行，按 `Ctrl+C` 停止服务。

Windows 也可以在选好的 Python 环境中双击根目录的 `Start-demo.cmd`。它只在本机启动同一个 `demo/app.py`，不连接任何云服务器。

**远程 VSCode 访问**

1. 打开底部“端口 / Ports”面板，转发端口 `7861`。
2. 点击“在浏览器中打开”，使用面板显示的本地地址。
3. 录音时允许浏览器访问本机麦克风。

## 相关链接

[基线实验报告](docs/pitch-following/README.md) · [多风格实验](experiments/style_bank/README.md) · [试听素材说明](demo/assets/README.md) · [原项目](https://github.com/GiantAILab/YingMusic-SVC) · [代码许可证](LICENSE.txt)
