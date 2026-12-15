# YingMusic Studio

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
