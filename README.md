# YingMusic Studio

基于 [YingMusic-SVC](https://github.com/GiantAILab/YingMusic-SVC) 的歌声转换与可控生成实验项目，提供可录音、可上传、可试听的 Web Demo。

- 根据参考音频转换音色，调整音高、音量与 EnergyAdapter 能量。
- 提供 16 种风格特征控制，涵盖唱法、情绪、速度与音区。
- 内置实验对照试听，以及风格强度 α 与音色相似度 S-SIM 的交互图表。

```bash
git clone https://github.com/xianyu925/AudioProject.git
cd AudioProject
```

## 环境配置

当前验证环境：Linux、Python 3.10、PyTorch 2.7.1（CUDA 12.8）、RTX 5090。新机器按以下步骤配置，命令在项目根目录执行。

歌声转换使用 NVIDIA 显卡；试听素材随仓库提供。

**1. 安装系统依赖（Ubuntu / Debian）**

```bash
sudo apt-get update
sudo apt-get install -y ffmpeg sox libsox-fmt-all libsndfile1
```

**2. 创建 Python 环境**

```bash
conda create -n ymsvc-pitch python=3.10 -y
conda activate ymsvc-pitch
python -m pip install --upgrade pip
```

**3. 安装 PyTorch 和项目依赖**

```bash
python -m pip install torch==2.7.1 torchvision==0.22.1 torchaudio==2.7.1 \
  --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -m pip check
```

PyTorch 安装命令采用[官方版本组合](https://pytorch.org/get-started/previous-versions/#v271)。

**4. 检查 CUDA 计算**

```bash
python - <<'PY'
import torch
print("PyTorch:", torch.__version__)
print("GPU:", torch.cuda.get_device_name(0))
print("CUDA 计算:", (torch.ones(1, device="cuda:0") * 2).item())
PY
```

## 模型准备

激活 `ymsvc-pitch` 环境后，在项目根目录联网下载模型：

```bash
export HF_HUB_OFFLINE=0
export TRANSFORMERS_OFFLINE=0

hf download GiantAILab/YingMusic-SVC YingMusic-SVC-full.pt \
  --revision da6b73938afeb7ede4c8d93ef007af2abb04ef49 \
  --local-dir checkpoints/YingMusic-SVC

hf download lj1995/VoiceConversionWebUI rmvpe.pt \
  --cache-dir checkpoints

hf download funasr/campplus campplus_cn_common.bin \
  --cache-dir checkpoints

hf download nvidia/bigvgan_v2_44khz_128band_512x config.json bigvgan_generator.pt \
  --cache-dir checkpoints/hf_cache

hf download openai/whisper-small config.json model.safetensors preprocessor_config.json \
  --cache-dir checkpoints/hf_cache
```

模型下载后从本地加载。精选试听音频、EnergyAdapter 权重和风格方向文件随仓库提供。

## 启动 Demo

在项目根目录执行：

```bash
conda activate ymsvc-pitch
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
python -B -u demo/app.py --device cuda:0 --port 7861
```

浏览器访问 <http://127.0.0.1:7861>。上传或录制源歌声，选择目标参考，生成转换基准后即可调整音高、风格、能量与音量。风格强度 α 的范围为 0–6，0 表示关闭。

“实验试听室”提供风格与控制效果对照；“S-SIM 分析”展示两个固定样例的平均音色相似度曲线，支持风格筛选、参照切换和图表下载。速度与音区标签控制风格特征；整体移调使用音高滑块。

- `--device cuda:0`：使用第 1 张显卡；第 2 张使用 `cuda:1`。
- `--port 7861`：设置网页端口。
- 首次转换时加载模型。保持终端运行，按 `Ctrl+C` 停止服务。

**远程 VSCode 访问**

1. 打开底部“端口 / Ports”面板，转发端口 `7861`。
2. 点击“在浏览器中打开”，使用面板显示的本地地址。
3. 录音时允许浏览器访问本机麦克风。

## 相关链接

[基线实验报告](docs/pitch-following/README.md) · [多风格实验](experiments/style_bank/README.md) · [试听素材说明](demo/assets/README.md) · [原项目](https://github.com/GiantAILab/YingMusic-SVC) · [代码许可证](LICENSE.txt)
