"""Offline pitch-control report: embedded figures, PCM audio and diagnostics."""
import base64
from collections import defaultdict
import csv
from html import escape
from html.parser import HTMLParser
import io
import json
import os
from pathlib import Path

from pitch_utils import DEFAULT_RUN, HERE, save_json
from run_experiment import name_shift
os.environ.setdefault("MPLCONFIGDIR", str(DEFAULT_RUN / "matplotlib_cache"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import soundfile as sf


def numeric(value):
    return float(value) if value not in ("", None) else None


def show(value, digits=2):
    return f"{value:.{digits}f}" if value is not None else "—"


def data_uri(data, mime):
    return f"data:{mime};base64," + base64.b64encode(data).decode("ascii")


def make_report(run):
    summary = json.loads((run / "summary.json").read_text())
    if summary["complete_outputs"] != summary["planned_outputs"]:
        raise ValueError("Finish all generation before making the report")
    spec = json.loads((run / "spec.json").read_text())
    pairs = {row["id"]: row for row in json.loads((run / "pairs.json").read_text())}
    rows = list(csv.DictReader((run / "per_condition.csv").open()))
    for row in rows:
        for key in ("user_semitones", "relative_mae_cent", "mae_cent", "acc50", "relative_acc50", "achieved_semitones"):
            row[key] = numeric(row[key])
    out_of_range = [r for r in rows if float(r["f0_outside_embedding_range"]) > 0]
    max_outside = max(float(r["f0_outside_embedding_range"]) for r in rows)
    base_offsets = {r["pair_id"]: float(r["auto_semitones"]) for r in rows if r["user_semitones"] == 0}
    assets = run / "report_assets"
    assets.mkdir(exist_ok=True)
    font_path = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
    font_manager.fontManager.addfont(font_path)
    plt.rcParams.update({"font.family": font_manager.FontProperties(fname=font_path).get_name(),
        "axes.unicode_minus": False, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.alpha": 0.2, "figure.dpi": 130, "savefig.dpi": 160})

    def figure(name, alt):
        plt.tight_layout()
        path = assets / (name + ".png")
        plt.savefig(path, bbox_inches="tight")
        plt.savefig(assets / (name + ".svg"), bbox_inches="tight")
        plt.close()
        return f'<img alt="{escape(alt)}" src="{data_uri(path.read_bytes(), "image/png")}">'

    groups = summary["groups"]
    shifts = [g["user_semitones"] for g in groups]
    achieved = [g["achieved_semitones"] for g in groups]
    fig, ax = plt.subplots(figsize=(7.8, 4.2))
    points = [(r["user_semitones"], r["achieved_semitones"]) for r in rows if r["achieved_semitones"] is not None]
    ax.scatter([p[0] for p in points], [p[1] for p in points], alpha=0.25, label="各转换配对")
    ax.plot(shifts, achieved, marker="o", label="按源歌手宏平均")
    ax.plot(shifts, shifts, linestyle="--", color="gray", label="理想响应")
    ax.set(xlabel="相对转换基线要求的移调（半音）", ylabel="相对转换基线的实测变化（半音）", title="转换后歌声的额外移调响应")
    ax.set_xticks(shifts)
    ax.legend()
    response_figure = figure("response", "要求与实测半音变化")

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.7))
    axes[0].plot(shifts, [100*g["relative_acc50"] for g in groups], marker="s", label="主指标：相对转换基线 F0")
    axes[0].plot(shifts, [100*g["acc50"] for g in groups], marker="o", label="辅助：相对总移调后的源 F0")
    axes[0].set(xlabel="额外移调（半音）", ylabel="Acc@50（%）", ylim=(0, 100), title="逐帧音高跟随")
    axes[0].set_xticks(shifts)
    axes[0].legend()
    axes[1].plot(shifts, [g["relative_mae_cent"] for g in groups], marker="s", label="主指标：相对转换基线 F0")
    axes[1].plot(shifts, [g["mae_cent"] for g in groups], marker="o", label="辅助：相对总移调后的源 F0")
    axes[1].set(xlabel="额外移调（半音）", ylabel="双方有声帧 MAE（cent）", title="逐帧误差")
    axes[1].set_xticks(shifts)
    axes[1].legend()
    accuracy_figure = figure("accuracy", "逐帧音高准确率及误差")

    ranks = defaultdict(list)
    for row in rows:
        if row["user_semitones"] != 0 and row["relative_mae_cent"] is not None:
            ranks[row["pair_id"]].append(row["relative_mae_cent"])
    ranking = sorted((float(np.mean(v)), key) for key, v in ranks.items())
    selected, used = [], set()
    for auto in (0, 12):
        group = [(err, key) for err, key in ranking if base_offsets[key] == auto]
        if group:
            key = group[len(group)//2][1]
            selected.append((f"自动移调 {auto:+d} 半音的中位数样例", key))
            used.add(key)
    for _, key in reversed(ranking):
        if key not in used:
            selected.append(("额外移调误差最大的未重复样例", key))
            break
    audio_sections = []
    all_preview_records = []
    for index, (label, identifier) in enumerate(selected):
        pair = pairs[identifier]
        base_shift = base_offsets[identifier]
        values = np.load(run / "contours" / (identifier+".npz"))
        fig, axes = plt.subplots(3, 1, figsize=(10.5, 7.5), sharex=True)
        for ax, shift in zip(axes, (-2, 0, 2)):
            key = name_shift(shift)
            expected = values["baseline_f0"] * 2**(shift/12)
            observed = values[key+"_observed_f0"]
            ax.plot(np.arange(len(expected))*0.01, np.where(expected>1, expected, np.nan),
                    linestyle="--", label="期望 F0：转换基线按额外半音调整")
            ax.plot(np.arange(len(observed))*0.01, np.where(observed>1, observed, np.nan), alpha=0.8, label="输出 RMVPE F0")
            if shift == 0 and base_shift != 0:
                source = values["source_f0"]
                ax.plot(np.arange(len(source))*0.01, np.where(source>1, source, np.nan),
                        color="gray", alpha=0.7, label="原始源歌声 F0（仅供对照）")
            ax.set(ylabel="F0（Hz）", title=f"在转换基线上 {shift:+d} 半音；相对源共 {base_shift+shift:+.0f} 半音")
            ax.legend()
        axes[-1].set_xlabel("片段内时间（秒）")
        curve_figure = figure(f"example_{index+1}", f"{identifier} 的逐帧期望与输出音高")
        audio_dir = run / "audio" / identifier
        audio_files = [("原始源歌声（仅供对照）", "source.wav"), ("目标音色参考", "reference.wav")]
        audio_files += [(("转换基线：额外 +0 半音" if s == 0 else f"在转换基线上 {s:+d} 半音")
                         + f"；相对源共 {base_shift+s:+.0f} 半音", name_shift(s)+".wav") for s in spec["shifts"]]
        audio = [(title, filename, sf.read(audio_dir / filename, dtype="float32")[0]) for title, filename in audio_files]
        scale = min(1, 0.95/max(float(np.max(np.abs(wave))) for _, _, wave in audio))
        players = []
        preview = assets / identifier
        preview.mkdir(exist_ok=True)
        for title, filename, wave in audio:
            path = preview / filename
            sf.write(path, wave*scale, 44100, subtype="PCM_16")
            all_preview_records.append({"pair_id": identifier, "file": str(path.relative_to(run)), "common_gain": scale})
            uri = data_uri(path.read_bytes(), "audio/wav")
            players.append(f'<div><label>{escape(title)}</label><audio controls preload="metadata" src="{uri}"></audio></div>')
        case_audit = run / "case_audits" / identifier / "summary.json"
        audit_note = ""
        if case_audit.is_file():
            result = json.loads(case_audit.read_text())
            audit_note = f'<p>样例核验：额外 +0 输出相对原始源歌声实测 {result["measured_from_original_source_semitones"]:+.4f} 半音。源片段、采样率、报告内嵌音频与原始输出的对应关系均已核验。</p>'
            if "independent_pyin" in result:
                independent = result["independent_pyin"]
                audit_note += f'<p>独立 pYIN 复核得到相对原始源歌声 {independent["median_source_to_output_semitones"]:+.4f} 半音（{independent["joint_voiced_frames"]} 个共同有声帧）。</p>'
        audio_sections.append(f'<section><h2>{escape(label)}</h2><p>{escape(identifier)}；基础转换相对源固定 {base_shift:+.0f} 半音，以下五档均以转换基线为零点。源片段起点 {pair["source_start_s"]:.2f} 秒，参考起点 {pair["reference_start_s"]:.2f} 秒。试听统一乘以 {scale:.4f}，保留各档之间的音量差。</p>{audit_note}{curve_figure}<div class="audio-grid">{"".join(players)}</div></section>')
    save_json(run / "preview_manifest.json", all_preview_records)
    table = []
    for g in groups:
        table.append(f'<tr><td>{g["user_semitones"]:+d}</td><td>{show(g["achieved_semitones"],3)}</td><td>{show(g["relative_acc50"]*100)}%</td><td>{show(g["relative_mae_cent"])}</td><td>{show(g["acc50"]*100)}%</td><td>{show(g["mae_cent"])}</td><td>{show(g["voiced_coverage"]*100)}%</td><td>{show(g["speaker_cosine_to_baseline"],4)}</td><td>{show(g["energy_change_db"])}</td></tr>')
    links = []
    for name, mime, label in (("per_condition.csv", "text/csv", "逐配对逐档评分"), ("pairs.json", "application/json", "源文件与片段清单"), ("spec.json", "application/json", "实验参数与指纹")):
        links.append(f'<a download="{name}" href="{data_uri((run/name).read_bytes(),mime)}">{label}</a>')
    diagnostics = (ROOT_DIAGNOSTICS()).read_text()
    details = f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>YingMusic-SVC 整体移调实验</title>
<style>body{{max-width:1100px;margin:auto;padding:24px;font:16px/1.7 system-ui,sans-serif;color:#222;background:#fff}}img{{max-width:100%;height:auto}}table{{border-collapse:collapse;width:100%;font-size:14px}}td,th{{border-bottom:1px solid #ccc;padding:8px;text-align:left}}.table-wrap{{overflow:auto}}.audio-grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(250px,1fr));gap:14px}}audio{{width:100%;display:block}}section{{margin:28px 0}}code{{overflow-wrap:anywhere}}@media(prefers-color-scheme:dark){{body{{background:#171717;color:#eee}}td,th{{border-color:#555}}}}</style>
<h1>YingMusic-SVC 整体移调控制实验</h1>
<p>固定 20 个 NUS-48E 配对，测试额外 −2、−1、0、+1、+2 半音，共 100 条输出；EnergyAdapter 和输出增益均关闭。本文所有音频与图片已内嵌，可离线打开。播放器下方会显示读取时长或具体错误；尚未核验你的 VSCode 客户端是否能实际播放。</p>
<section><h2>控制含义与实验设置</h2><ul>
<li><strong>移调零点是已完成音色转换和基础移调后的歌声，称为“转换基线”。额外 +0 播放这条基线；+1、−1 分别以它为参照升、降一个半音。</strong></li>
<li>本轮使用原有 F0 条件控制，不训练新模型。基准模式为 <code>{spec['base_mode']}</code>；默认先对每个配对计算一次自动八度移调 k，然后固定它。</li>
<li>用户额外移调为 s，生成条件的总移调量为 k+s：<code>F0_condition = F0_source × 2^((k+s)/12)</code>。例如基础为 −12，额外 +1 的总量为 −11；额外 −1 的总量为 −13。参考歌声的音高不调整。</li>
<li>主要评价目标为 <code>F0_expected = F0_converted_baseline × 2^(s/12)</code>。本实验通过生成前的 F0 条件实现额外移调，实际响应仍由转换后的音频测量，并非对成品波形施加确定性的后处理。</li>
<li>本轮基础模式 auto 按 F0 统计选择基础移调量，不是按歌手性别强制设置升降八度。</li>
<li>仅改变源 F0 条件，内容、目标音色、时长、参考音频、生成步数和随机噪声保持一致；源 F0→音色残差随 F0 重新计算，不能保证音色、能量完全不变。</li>
<li>源歌手 10 位，目标 ADIZ、JLEE；复用此前固定的 8 秒源片段、4 秒参考，不按本轮评分挑选片段。原始文件、偏移与 SHA256 见下载清单。</li>
<li>生成 {spec['steps']} 步，CFG={spec['cfg']}，BF16，种子 {spec['seed']}；特征为 FP32。主模型与辅助模型冻结；未修改已有模型、Gradio 或 EnergyAdapter 实验。</li>
</ul></section>
<section><h2>评分与结果</h2><p><strong>主指标以转换基线为参照</strong>：比较额外移调输出与按额外半音调整后的转换基线 F0。另保留“总移调源参考”辅助指标，检查模型对输入 F0 条件的跟随。两种 F0 都使用 RMVPE，10 ms 帧距，时间原位比较，不使用 DTW，也不消除额外八度错误。缺失输出帧按无声处理。</p>
<p>额外 +0 的相对准确率为 100% 是基线与自身比较，不能据此认为转换基线与原始源歌声音高相同。误差样例的排名只使用非零额外移调档位。</p>
<p>Acc@50 的分母为参考有声帧，输出无声计为失败；MAE 只在双方有声帧上计算。实测半音是每个配对双方有声帧音分差的中位数，再按源歌手宏平均；它可能掩盖局部错误，所以同时给出逐帧指标。每位源歌手的两个目标不作为两个独立歌手。</p>
<div class="table-wrap"><table><thead><tr><th>相对转换基线要求的半音</th><th>相对转换基线实测的半音</th><th>主指标：基线 Acc@50</th><th>主指标：基线 MAE，cent</th><th>辅助：总移调源参考 Acc@50</th><th>辅助：源参考 MAE，cent</th><th>源参考浊音覆盖率</th><th>音色余弦相似度</th><th>相对基线能量变化，dB</th></tr></thead><tbody>{''.join(table)}</tbody></table></div>
{response_figure}{accuracy_figure}<p>{' · '.join(links)}</p></section>
{''.join(audio_sections)}
<section><h2>解释范围</h2><ul><li>这些结果只验证当前短片段与 ±2 半音范围，不能推出任意移调、整首转换或主观音质均可靠。</li><li>参考和输出均使用 RMVPE，评分受到提取误差影响。歌词、节奏作为输入条件保留，但本轮没有人工听测或 ASR 可懂度评分。</li><li>{len(out_of_range)}/{len(rows)} 个条件含少量超出模型 F0 嵌入 50–1100 Hz 范围的有声参考帧，单条件最大比例 {max_outside*100:.3f}%。这些帧仍计入评分，没有另行裁剪期望 F0 或删除难帧。</li><li>音色余弦相似度来自 CAMPPlus，只能反映嵌入稳定性；音高变化本身也可能改变该嵌入。</li><li>原始结果为无归一化、无限幅的浮点 WAV。试听用每个样例共同的防削波系数与 PCM16 编码；客观指标均在原始输出上计算。</li><li>本轮仅研究移调；与 EnergyAdapter 联合控制尚未测试。本次也不构成新的模型训练或结构创新。</li></ul></section>
<script>{diagnostics}</script></html>'''
    (run / "report.html").write_text(details)
    return run / "report.html"


def ROOT_DIAGNOSTICS():
    path = HERE / "media_diagnostics.js"
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


class AssetAudit(HTMLParser):
    def __init__(self):
        super().__init__()
        self.images, self.audio, self.links = 0, 0, 0
    def handle_starttag(self, tag, attrs):
        attr = dict(attrs)
        if tag not in ("img", "audio", "a"):
            return
        src = attr["href"] if tag == "a" else attr["src"]
        if not src.startswith("data:"):
            raise AssertionError("Report contains an external resource")
        payload = base64.b64decode(src.split(",",1)[1], validate=True)
        if tag == "img":
            assert payload.startswith(b"\x89PNG")
            self.images += 1
        elif tag == "audio":
            wave, rate = sf.read(io.BytesIO(payload), dtype="float32")
            assert rate == 44100 and np.isfinite(wave).all() and np.any(wave != 0)
            assert np.max(np.abs(wave)) <= 0.951
            self.audio += 1
        else:
            self.links += 1


def main():
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, default=DEFAULT_RUN)
    args = p.parse_args()
    path = make_report(args.run)
    audit = AssetAudit()
    audit.feed(path.read_text())
    summary = json.loads((args.run / "summary.json").read_text())
    rows = list(csv.DictReader((args.run / "per_condition.csv").open()))
    assert len(rows) == summary["planned_outputs"]
    assert len({(r["pair_id"],r["user_semitones"]) for r in rows}) == len(rows)
    for r in rows:
        if int(r["user_semitones"]) == 0:
            assert abs(float(r["achieved_semitones"])) < 1e-8 and float(r["relative_acc50"]) == 1
        assert abs(float(r["duration_delta_s"])) < 1e-8
    save_json(args.run / "report_audit.json", {"images": audit.images, "audio": audit.audio,
        "embedded_downloads": audit.links, "complete_condition_rows": len(rows),
        "status": "passed", "checks": ["media decode", "preview peak bounds", "unique scores", "neutral identity", "equal durations"],
        "client_browser_playback": "not observed"})
    print(f"Report: {path}; {audit.images} figures, {audit.audio} embedded audio players", flush=True)


if __name__ == "__main__":
    main()
