"""Build reproducible figures and a local HTML report with embedded audio."""
import argparse
from collections import defaultdict
import csv
from html import escape
import json
import os
from pathlib import Path

from common import DEFAULT_RUN, save_json, save_torch, digest
from evaluate import bootstrap_singer_ci
os.environ.setdefault("MPLCONFIGDIR", str(DEFAULT_RUN / "matplotlib_cache"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import soundfile as sf
import torch

CONTROL = {"quieter": "整体 −6 dB", "louder": "整体 +6 dB", "crescendo": "渐强 −6 → +6 dB", "contrast": "动态对比 ×1.5"}
METHOD = {"adapter": "EnergyAdapter", "postgain": "输出增益处理", "unchanged": "不作调整"}
DATA = {"M4Singer-test": "M4Singer 独立歌曲测试", "NUS-48E-transfer": "NUS-48E 跨歌手迁移"}


def avg(rows, key):
    value = bootstrap_singer_ci(rows, key)
    return value["singer_macro_mean"] if value else float("nan")


def fmt(value, decimals=2):
    return f"{value:.{decimals}f}" if value is not None and np.isfinite(value) else "—"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, default=DEFAULT_RUN)
    p.add_argument("--tag", default="disjoint")
    a = p.parse_args()
    ev = a.run / "evaluation" / a.tag
    summary = json.loads((ev / "summary.json").read_text())
    if summary["complete_examples"] != summary["planned_examples"]:
        raise ValueError("Evaluation is incomplete")
    rows = list(csv.DictReader((ev / "per_condition.csv").open()))
    numeric = ["energy_response_mae_db", "mean_response_db", "desired_mean_db", "pitch_mae_cent",
               "pitch_acc50", "voicing_error", "speaker_cosine_to_baseline", "peak_abs", "fraction_above_full_scale"]
    for r in rows:
        for key in numeric:
            r[key] = float(r[key]) if r[key] else None
    manifest = json.loads((a.run / "manifest.json").read_text())
    stats = json.loads((a.run / "normalization.json").read_text())
    train = a.run / "training" / a.tag
    train_spec = json.loads((train / "spec.json").read_text())
    history = [json.loads(line) for line in (train / "history.jsonl").read_text().splitlines()]
    baseline_val = json.loads((train / "baseline_validation.json").read_text())["loss"]
    ckpt = torch.load(train / "best.pt", map_location="cpu", weights_only=False)
    save_torch(train / "energy_adapter.pt", {k: ckpt[k] for k in (
        "adapter", "adapter_args", "step", "validation_loss", "manifest_sha256", "base_checkpoint_sha256")})
    assets = a.run / ("report_assets_" + a.tag)
    assets.mkdir(exist_ok=True)
    # Matplotlib registers only the first face of a CJK TTC. Select the actual
    # registered family explicitly; its glyph set includes simplified Chinese.
    font_path = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    font_manager.fontManager.addfont(str(font_path))
    font_name = font_manager.FontProperties(fname=str(font_path)).get_name()
    plt.rcParams.update({"font.family": font_name, "axes.unicode_minus": False,
                         "figure.dpi": 130, "savefig.dpi": 160, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.2})
    def savefig(name):
        plt.tight_layout()
        plt.savefig(assets / (name + ".png"), bbox_inches="tight")
        plt.savefig(assets / (name + ".svg"), bbox_inches="tight")
        plt.close()
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.7))
    step = np.array([r["step"] for r in history])
    loss = np.array([r["loss"] for r in history])
    axes[0].plot(step, loss, alpha=0.25, label="记录批次的训练损失")
    if len(loss) >= 20:
        axes[0].plot(step[19:], np.convolve(loss, np.ones(20)/20, "valid"), label="20 个记录点移动均值")
    axes[0].set(xlabel="训练步数", ylabel="L1 流匹配损失", title="训练损失")
    axes[0].legend()
    val = [r for r in history if "validation_loss" in r]
    axes[1].plot([0]+[r["step"] for r in val], [baseline_val]+[r["validation_loss"] for r in val], marker="o")
    axes[1].axvline(ckpt["step"], color="tab:orange", alpha=0.6, label=f"所选检查点：{ckpt['step']} 步")
    axes[1].set(xlabel="训练步数", ylabel="固定验证目标的总损失", title="验证损失（纵轴局部范围）")
    axes[1].legend()
    savefig("training")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, dataset in zip(axes, DATA):
        x = np.arange(len(CONTROL))
        for offset, method, color in ((-0.25, "unchanged", "#969696"), (0, "adapter", "#3178b8"), (0.25, "postgain", "#d18a2a")):
            means = [avg([r for r in rows if r["dataset"] == dataset and r["control"] == c and r["method"] == method], "energy_response_mae_db") for c in CONTROL]
            ax.bar(x+offset, means, width=0.24, label=METHOD[method], color=color)
        ax.set_xticks(x, ["−6 dB", "+6 dB", "渐强", "对比 ×1.5"])
        ax.set(title=DATA[dataset], ylabel="相对基线的能量响应 MAE（dB，越低越好）")
        ax.legend()
    savefig("energy_error")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, dataset in zip(axes, DATA):
        shown = []
        for method, marker in (("adapter", "o"), ("postgain", "s")):
            desired, measured = [], []
            for control in ("quieter", "louder"):
                subset = [r for r in rows if r["dataset"] == dataset and r["method"] == method and r["control"] == control]
                desired.append(avg(subset, "desired_mean_db"))
                measured.append(avg(subset, "mean_response_db"))
            # The neutral output is the fixed-seed baseline itself. Include
            # its exact zero response rather than interpolating across it.
            desired.insert(1, 0.0)
            measured.insert(1, 0.0)
            ax.plot(desired, measured, marker=marker, label=METHOD[method])
            shown.extend(measured)
        ax.plot([-7, 7], [-7, 7], linestyle="--", color="gray", label="理想响应")
        ax.set(xlim=(-7, 7), ylim=(min(-7, min(shown))-1, max(7, max(shown))+1),
               xlabel="要求的整体变化（dB）", ylabel="实测平均变化（dB）", title=DATA[dataset])
        ax.legend()
    savefig("response")

    # Select a representative median case and two difficult cases deterministically.
    adapter_rows = [r for r in rows if r["method"] == "adapter"]
    ranking = defaultdict(list)
    for r in adapter_rows:
        ranking[(r["dataset"], r["id"])].append(r["energy_response_mae_db"])
    ranked = {dataset: sorted([(float(np.mean(v)), key[1]) for key, v in ranking.items() if key[0] == dataset]) for dataset in DATA}
    selected = []
    if ranked["M4Singer-test"]:
        group = ranked["M4Singer-test"]
        selected.append(("M4Singer 中位数样例", group[len(group)//2][1]))
    if ranked["NUS-48E-transfer"]:
        group = ranked["NUS-48E-transfer"]
        selected.extend([("NUS-48E 中位数样例", group[len(group)//2][1]), ("NUS-48E 能量误差最大样例", group[-1][1])])
    examples = {r["id"]: r for r in json.loads((ev / "examples.json").read_text())}
    audio_html = []
    for num, (label, identifier) in enumerate(selected):
        curves = torch.load(ev / "curves" / (identifier+".pt"), map_location="cpu", weights_only=True)
        fig, axes = plt.subplots(1, 2, figsize=(11, 3.5))
        for ax, control in zip(axes, ("louder", "crescendo")):
            d = curves[control]
            n = min(len(d["desired_db"]), len(d["response_db"]))
            t = np.arange(n)*512/44100
            ax.plot(t, d["desired_db"][:n], label="要求的变化", linestyle="--")
            ax.plot(t, d["response_db"][:n], label="Adapter 实际变化")
            ax.set(xlabel="时间（秒）", ylabel="相对原模型的能量变化（dB）", title=CONTROL[control])
            ax.legend()
        savefig(f"example_{num+1}")
        source_dir = ev / "audio" / identifier
        files = [("源歌声", "source.wav"), ("参考音色片段", "reference.wav"), ("原模型", "baseline.wav"),
                 ("Adapter 整体 +6 dB", "adapter_louder.wav"), ("Adapter 渐强", "adapter_crescendo.wav"),
                 ("直接增益 +6 dB", "postgain_louder.wav")]
        waves = [(name, filename, sf.read(source_dir / filename, dtype="float32")[0]) for name, filename in files]
        scale = min(1, 0.95/max(float(np.max(np.abs(w))) for _, _, w in waves))
        preview = assets / ("audio_" + identifier)
        preview.mkdir(exist_ok=True)
        players = []
        for name, filename, wave in waves:
            dest = preview / filename
            sf.write(dest, wave*scale, 44100, subtype="PCM_16")
            rel = dest.relative_to(a.run).as_posix()
            players.append(f'<div><label>{escape(name)}</label><audio controls preload="none" src="{rel}"></audio></div>')
        sample = examples[identifier]
        detail = escape(sample["source_path"])
        offset = sample.get("source_start_s", 0)
        local_rows = [r for r in adapter_rows if r["id"] == identifier]
        err = avg(local_rows, "energy_response_mae_db")
        audio_html.append(f'<section><h3>{escape(label)}：{escape(identifier)}</h3><p>源文件：{detail}；起点 {offset:.2f} 秒；四种控制的平均能量响应误差 {err:.2f} dB。所有试听文件共同乘以 {scale:.4f}，保留方法间的相对音量差。</p><img src="report_assets/example_{num+1}.png" alt="该样例的要求变化与实测变化"><div class="audio-grid">{"".join(players)}</div></section>')

    table_rows = []
    overall = []
    for dataset in DATA:
        for method in METHOD:
            subset = [r for r in rows if r["dataset"] == dataset and r["method"] == method]
            item = {"dataset": dataset, "method": method}
            for key in ("energy_response_mae_db", "pitch_mae_cent", "pitch_acc50", "voicing_error", "speaker_cosine_to_baseline"):
                item[key] = bootstrap_singer_ci(subset, key)
            overall.append(item)
            error = item["energy_response_mae_db"]
            point = error["singer_macro_mean"]
            ci = error["ci95"]
            table_rows.append(f'<tr><td>{DATA[dataset]}</td><td>{METHOD[method]}</td><td>{point:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]</td><td>{fmt(avg(subset,"pitch_mae_cent"))}</td><td>{fmt(avg(subset,"pitch_acc50")*100)}%</td><td>{fmt(avg(subset,"voicing_error")*100)}%</td><td>{fmt(avg(subset,"speaker_cosine_to_baseline"),4)}</td></tr>')
    save_json(a.run / ("report_metrics_" + a.tag + ".json"), {"overall": overall, "checkpoint_step": ckpt["step"],
              "best_validation_loss": ckpt["best_validation"], "selected_audio_examples": selected})
    controls_table = []
    for dataset in DATA:
        for control in CONTROL:
            subset = [r for r in adapter_rows if r["dataset"] == dataset and r["control"] == control]
            controls_table.append(f'<tr><td>{DATA[dataset]}</td><td>{CONTROL[control]}</td><td>{avg(subset,"desired_mean_db"):.2f}</td><td>{avg(subset,"mean_response_db"):.2f}</td><td>{avg(subset,"energy_response_mae_db"):.3f}</td></tr>')
    above = sum(r["fraction_above_full_scale"] > 0 for r in rows if r["method"] != "unchanged")
    n_controlled = sum(r["method"] != "unchanged" for r in rows)
    sampling_note = (
        "最终实验使用 disjoint 采样：训练参考和目标的梅尔帧区间严格不重叠；短录音会缩短目标以留出参考。首轮 main 实验发现采样重叠，已保留但不作为此报告的最终结果；修正后保持原定模型、数据划分和 5,000 步计划重训。本报告属于探索性实验。"
        if a.tag != "main" else
        "本报告保留首轮 main 实验。最终检查发现训练参考和目标可能重叠，因而另行建立 disjoint 实验修正采样并重训；应以 report_disjoint.html 为最终结论。"
    )
    counts = manifest["counts"]
    conclusion = []
    for dataset in DATA:
        ds = [r for r in rows if r["dataset"] == dataset]
        ad, no, post = [avg([r for r in ds if r["method"] == m], "energy_response_mae_db") for m in ("adapter", "unchanged", "postgain")]
        conclusion.append(f'{DATA[dataset]}：Adapter 误差 {ad:.3f} dB，不作调整 {no:.3f} dB，直接输出增益 {post:.3f} dB。')
    body = f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>EnergyAdapter 实验报告</title>
<style>body{{font:16px/1.7 system-ui,sans-serif;max-width:1120px;margin:auto;padding:24px;color:#222;background:#fff}}h1,h2,h3{{line-height:1.35}}section{{margin:32px 0}}img{{max-width:100%;height:auto}}table{{border-collapse:collapse;width:100%;font-size:14px}}th,td{{border-bottom:1px solid #ddd;text-align:left;padding:9px}}.table-wrap{{overflow:auto}}.audio-grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:16px}}audio{{width:100%;display:block}}code,pre{{background:#f2f2f2}}pre{{padding:12px;overflow:auto}}.note{{background:#f4f7fa;padding:16px}}@media(prefers-color-scheme:dark){{body{{color:#e8e8e8;background:#171717}}th,td{{border-color:#555}}code,pre{{background:#292929}}.note{{background:#242e38}}}}</style>
<h1>EnergyAdapter：歌声转换中的显式能量编辑实验</h1>
<p>{escape(' '.join(conclusion))}</p>
<p class="note">本实验验证生成模型能否响应能量编辑。它没有训练气声、强混声、情绪或真实发声力度标签，也没有证明其优于直接调节输出音量。以下音高与音色分数是相对同一次原模型转换的稳定性指标，不能代替主观音质评价。</p>
<section><h2>数据与训练</h2><ul>
<li>M4Singer：20 位歌手，训练 {counts['train']} 条、验证 {counts['validation']} 条、测试 {counts['test']} 条。每条最多 10 秒；训练音频共 {stats['cached_audio_seconds']['train']/3600:.2f} 小时。</li>
<li>按歌曲名分组，训练、验证、测试歌曲互不重叠；归一化参数只来自训练集合。分组、抽样和训练种子均为 2026。</li>
<li>该独立性只针对本次 Adapter 训练。无法证明预训练 YingMusic-SVC 没见过 M4Singer 或 NUS-48E。</li>
<li>冻结原模型、长度调节器及全部辅助模型，只训练 {train_spec['trainable_parameters']:,} 个 Adapter 参数。Adapter 输出 768 维逐帧残差，加到长度调节后的内容条件；编辑量为零时，残差严格为零。</li>
<li>{sampling_note}</li>
<li>训练目标为平滑的 −6 至 +6 dB 增益编辑。以对数梅尔谱的逐帧偏移构造目标，是平滑波形增益的近似；不是自然强弱唱法的配对数据。</li>
<li>训练 {train_spec['steps']} 步，batch={train_spec['batch_size']}，目标片段最多 {train_spec['frames']} 帧，参考片段 {train_spec['prompt_frames']} 帧，AdamW，初始学习率 {train_spec['lr']}，BF16。损失为有效非参考帧上的 L1 流匹配损失，加 10⁻⁴ 残差平方惩罚。</li>
<li>原仓库训练函数有位置参数不兼容；实验脚本使用相同的流匹配目标，直接以关键字参数调用估计器，不改原模块。训练关闭条件丢弃，保持冻结模型为 eval。</li>
<li>在固定的 {train_spec['val_batches']} 个验证批次上选最优检查点：第 {ckpt['step']} 步，总验证损失由 {baseline_val:.6f} 变为 {ckpt['best_validation']:.6f}。测试集不参与检查点选择。</li>
</ul><img src="report_assets/training.png" alt="训练损失和固定验证损失曲线"></section>
<section><h2>独立评估设置</h2><ul>
<li>M4Singer：全部 80 条独立歌曲样本；同录音中参考和待生成时间段分离，检验自重建下的能量编辑。</li>
<li>NUS-48E：10 位源歌手各选一条录音，转换到 ADIZ、JLEE，共 20 对；使用 8 秒源片段和 4 秒参考，记录原文件与起点。沿用项目的自动八度移调。</li>
<li>共 {summary['complete_examples']} 个样例，每例固定随机噪声，比较原模型、Adapter、直接输出增益；包含四种控制。30 步生成，CFG=0.7。特征缓存用 FP16，生成用 BF16；方法间保持一致。</li>
<li>能量响应误差：在源能量高于本片段峰值 −40 dB 的有效帧，计算“受控输出 log-RMS − 原模型输出 log-RMS”与要求编辑量的 MAE。窗口 2048、步长 512、采样率 44.1 kHz。它是信号能量响应，不是 LUFS。</li>
<li>音高参照是原模型转换输出，使用 RMVPE；不补偿控制前后新增的八度错误。Acc@50 的分母是原模型有声帧，输出无声视为失败；MAE 仅双方有声帧。清浊差异率的分母是全部共同帧。</li>
<li>CAMPPlus 余弦相似度比较受控输出与原模型输出，只反映嵌入稳定性。按源歌手宏平均；能量误差区间来自 2,000 次歌手重采样，NUS 同一源歌手的两个目标不视为独立歌手。</li>
<li>直接增益处理理论上不改变实际音高或归一化谱形；它出现的非零音高、清浊音和音色嵌入差异，反映评分器对幅度的敏感性。Adapter 指标同样包含提取误差，不能直接当作人工确认的唱法变化。</li>
</ul><p><a href="evaluation/{a.tag}/per_condition.csv">逐条件原始结果</a> · <a href="evaluation/{a.tag}/examples.json">测试片段与源文件清单</a> · <a href="manifest.json">完整数据划分</a></p></section>
<section><h2>结果</h2><div class="table-wrap"><table><thead><tr><th>测试集</th><th>方法</th><th>能量响应 MAE，dB [95% CI]</th><th>音高 MAE，cent</th><th>Acc@50</th><th>清浊差异率</th><th>音色余弦相似度</th></tr></thead><tbody>{''.join(table_rows)}</tbody></table></div>
<p>这里的总体结果对四种控制等权平均；“不作调整”的能量误差表示原模型没有响应编辑。“不作调整”的音高与音色分数是自比较。</p><img src="report_assets/energy_error.png" alt="三种方法的能量响应误差对比"><img src="report_assets/response.png" alt="要求增益与实测增益对比">
<div class="table-wrap"><table><thead><tr><th>测试集</th><th>控制</th><th>要求平均变化，dB</th><th>实测平均变化，dB</th><th>逐帧响应 MAE，dB</th></tr></thead><tbody>{''.join(controls_table)}</tbody></table></div><p>渐强和对比控制的平均变化可能接近零，不能只看平均值；逐帧误差和下面的响应曲线更有意义。</p></section>
{''.join(audio_html)}
<section><h2>边界与后续</h2><ul>
<li>这是一轮有限数据、单种子实验，尚无人工盲听、自然力度配对评价或歌词可懂度测量。不能根据上述客观分数宣称唱法或整体音质改善。</li>
<li>本实验仅使用短片段，没有验证整首转换、长时间编辑或超过 ±6 dB 的生成控制。</li>
<li>原始结果用浮点 WAV 保存，无峰值归一化、压缩器或限幅器；{above}/{n_controlled} 条受控波形含超过数字满刻度的样本。超范围信号未在计分前截断，正式输出需要另外设计峰值管理。</li>
<li>试听文件使用每个样例统一的防削波增益和 PCM16 编码；客观指标全部取自原始浮点结果。</li>
<li>如果目标只是成品的音量和渐强，直接增益处理成本更低且控制更精确。Adapter 的研究价值需进一步通过音色、音质、与其他条件联合控制等实验确认。</li>
</ul><p>主模型 SHA256：<code>{manifest['spec']['checkpoint_sha256']}</code><br>Adapter SHA256：<code>{digest(train/'best.pt')}</code></p></section></html>'''
    body = body.replace("report_assets/", f"report_assets_{a.tag}/")
    report_path = a.run / f"report_{a.tag}.html"
    report_path.write_text(body)
    print(f"Report: {report_path}")


if __name__ == "__main__":
    main()
