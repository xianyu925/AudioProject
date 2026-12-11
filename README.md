# YingMusic-SVC: Real-World Robust Zero-Shot Singing Voice Conversion with Flow-GRPO and Singing-Specific Inductive Biases

---

<div align="center">

[![Paper](https://img.shields.io/badge/Paper-YingMusic--SVC-blue)](https://arxiv.org/abs/2512.04793)
[![Hugging Face](https://img.shields.io/badge/🤗%20HuggingFace-YingMusic--SVC-yellow)](https://huggingface.co/GiantAILab/YingMusic-SVC)
[![ModelScope](https://img.shields.io/badge/🔮%20ModelScope-YingMusic--SVC-purple)](https://www.modelscope.cn/models/giantailab/YingMusic-SVC/)
[![Demo Page](https://img.shields.io/badge/🎧%20Demo%20Page-YingMusic--SVC-brightgreen)](https://giantailab.github.io/YingMusic-SVC)



[//]: # ([![Hugging Face]&#40;https://img.shields.io/badge/Demo-YingMusic--SVC-green&#41;]&#40;&#41;)

</div>

---

## Overview ✨

<p align="center">
  <img src="figs/head.jpeg" width="720" alt="pipeline">
</p>

Singing voice conversion (SVC) aims to render the target singer’s timbre while preserving melody and lyrics. However, existing zero-shot SVC systems remain fragile in real songs due to harmony interference, F0 errors, and the lack of inductive biases for singing.
We propose **YingMusic-SVC**, a robust zero-shot framework that unifies continuous pre-training, robust supervised fine-tuning, and Flow-GRPO reinforcement learning. Our model introduces a singing-trained RVC timbre shifter for timbre–content disentanglement, an F0-aware timbre adaptor for dynamic vocal expression, and an energy-balanced rectified flow matching loss to enhance high-frequency fidelity.
Experiments on a graded multi-track benchmark show that YingMusic-SVC achieves consistent improvements over strong open-source baselines in timbre similarity, intelligibility, and perceptual naturalness—especially under accompanied and harmony-contaminated conditions—demonstrating its effectiveness for real-world SVC deployment.

### 🔧 Key Features  
- **Three‑Stage Training Pipeline**  
  - **CPT**: Continuous Pre-Training with singing‑trained modules  
  - **SFT**: Robust Supervised Fine-Tuning with *F0 perturbation* & *harmony augmentation*  
  - **RL (Flow‑GRPO)**: Multi-reward reinforcement learning for perceptual quality  

- **Singing-Specific Inductive Biases**  
  - 🎼 **RVC-based Timbre Shifter** (trained on 120 singers)  
  - 🎚️ **F0‑Aware Fine-Grained Timbre Adaptor**  
  - 🔊 **Energy-balanced Flow Matching Loss** (enhanced high-frequency details)

---


<p align="center">
  <img src="figs/svc_main.jpg" width="720" alt="pipeline">
</p>

---

## News & Updates 🗞️
- **2025-11-26**: Released our accompany separator inference CLI and model ckpt
- **2025-11-26**: Released gradio app for easy try    
- **2025-11-25**: Released technical report
- **2025-11-25**: Initial YingMusic-SVC inference CLI  
- **2025-11-25**: Released model checkpoint  
- **2025-11-25**: Released multi-track benchmark

---

## Installation 🛠️

```bash
git clone https://github.com/GiantAILab/YingMusic-SVC.git
cd YingMusic-SVC

conda create -n ymsvc python=3.10
conda activate ymsvc
pip install -r requirements.txt

# install ffmpeg & sox
sudo apt update
sudo apt install -y sox libsox-fmt-all
sudo apt install -y ffmpeg
```

---

## Quick Start 🚀

### 1. **accompany separation**


```bash

cd accom_separation
bash infer.sh

```

### 2. **SVC Inference**

```bash
bash my_infer.sh
```

### 3. **Gradio APP**

```bash
python gradio_app.py
```

### 4. **Experiment Studio**

```bash
python demo/app.py --device cuda:1 --port 7861
```

The local studio includes the curated experiment listening gallery, microphone
recording, uploaded-audio SVC, extra semitone control, output gain and the trained
EnergyAdapter. See [demo/README.md](demo/README.md) for setup, remote VSCode access
and the distinction between output gain and learned energy editing.

## Repository contents and version control

| Category | Files / directories | Policy |
|---|---|---|
| SVC implementation | `my_inference.py`, `hf_utils.py`, `mm4.py`, `modules/`, `configs/`, `Remix/`, `utils/` | Keep tracked; modules can be imported even when their optional model branch is inactive. |
| Applications | `gradio_app.py`, `demo/*.py`, `demo/style.css`, `demo/vendor/`, CLI shell scripts | Keep tracked. The original app retains the separation/mixing workflow; the studio presents the experiments. |
| Reproducible experiment sources | `experiments/*/*.py`, `*.js`, `*.md`, experiment-local ignore rules | Commit source code and documentation; ignore each experiment's `outputs/` directory. |
| Published assets | `demo/assets/`, `docs/`, `figs/`, `prompts/`, `experiments/pitch_following/report_figures/` | Keep the selected audio, images, manifests and small demo Adapter needed by the UI and reports. |
| Upstream features and documentation | `accom_separation/` sources and YAML config, its published sample, `tech_report/`, `LICENSE.txt`, `requirements.txt` | Retain while the original CLI/app and upstream references remain supported. |
| Local runtime material | `data/`, `checkpoints/`, `.cache/`, `outputs/`, `demo/outputs/`, `experiments/**/outputs/`, separation outputs | Ignore; retain locally as needed. Main pretrained models and full datasets are downloaded separately. |
| Machine / scratch material | `.vscode/`, `work/`, local environment files | Ignore. |
| Generated Python bytecode | `__pycache__/`, `*.pyc`, `*.pyo` | Ignore and remove from the Git index if previously tracked. |

Published report media is intentional: the HTML/Markdown references both MP3
playback copies and original WAV downloads. Removing either requires updating
the report and its media manifest together. Do not blanket-ignore all audio,
images or `.pt` files: `demo/assets/energy_adapter.pt` is a small required
published artifact.

`accom_separation/meta_datas.txt` and `newmeta_datas.txt` currently have no
references in the shipped code; they are optional upstream metadata rather than
runtime dependencies. Keep them until a separate source-pruning change decides
whether to remove or archive them. Model alternatives also use dynamic imports,
so an unused-looking filename alone is not sufficient evidence for removal.

The authoritative experiment helpers remain in `experiments/`; the two copies in
`demo/vendor/` are frozen publication snapshots recorded in `SOURCES.json`.
Update them with `python demo/prepare_assets.py` when updating the published demo.

---

## Benchmark Datasets 📚

We provide a **graded difficulty benchmark**, derived from 100+ multi-track studio songs:

[🤗 Download](https://huggingface.co/datasets/GiantAILab/YingMusic-SVC_Difficulty-Graded_Benchmark)
[🔮 Download](https://www.modelscope.cn/datasets/giantailab/YingMusic-SVC_Difficulty-Graded_Benchmark)

| Level | Description |
|-------|-------------|
| **GT Leading** | Clean studio lead vocals |
| **Mix Vocal** | Lead + harmony contamination |
| **Ours Leading** | Extracted via our Band RoFormer separator |


---

## Pretrained Models 🧪

| Model              | Description                     | Link |
|--------------------|--------------------------------|------|
| **YingMusic-SVC-full** | RL-enhanced final model         | [![Hugging Face](https://img.shields.io/badge/🤗%20HuggingFace-YingMusic--SVC--Full-yellow)](https://huggingface.co/GiantAILab/YingMusic-SVC/blob/main/YingMusic-SVC-full.pt) |
| **our BR separator** | Our accompany separation model | [![Hugging Face](https://img.shields.io/badge/🤗%20HuggingFace-BR--separator-yellow)](https://huggingface.co/GiantAILab/YingMusic-SVC/blob/main/bs_roformer.ckpt) |


---

## Development Roadmap & TODO 🗺️
- [x] our stem-separator inference CLI & model ckpt
- [x] develop gradio app for YingMusic-SVC
- [ ] benchmark one-click eval script

---

## Acknowledgements 🙏  

This project is built upon:

- [Seed-VC](https://github.com/Plachtaa/seed-vc)

[//]: # (- BigVGAN Vocoder  )

[//]: # ()
[//]: # (---)

[//]: # ()
[//]: # ()


## Star 🌟 History

[![Star History Chart](https://api.star-history.com/svg?repos=GiantAILab/YingMusic-SVC&type=date&legend=top-left)](https://www.star-history.com/#GiantAILab/YingMusic-SVC&type=date&legend=top-left)


## Citation 🧾


If you use YingMusic‑SVC for research, please cite:

```

@article{chen2025yingmusicsvc,
  title={YingMusic-SVC: Real-World Robust Zero-Shot Singing Voice Conversion with Flow-GRPO and Singing-Specific Inductive Biases},
  author={Chen, Gongyu and Zhang, Xiaoyu and Weng, Zhenqiang and Zheng, Junjie and Shen, Da and Ding, Chaofan and Zhang, Wei-Qiang and Chen, Zihao},
  journal={arXiv preprint arXiv:2512.04793},
  year={2025}
}

```

---

## License 📝  
Our code is released under MIT License.
