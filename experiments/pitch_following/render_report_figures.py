"""从已冻结的评分与 F0 缓存绘制报告插图，不运行任何推理模型。"""

import csv
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/ymsvc-report-matplotlib")

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent
RUN = ROOT / "outputs/nus48e_full/conversion/seed_2026"
PITCH = RUN / "scores/rmvpe_v1"
LYRICS = RUN / "lyrics/whisper_large_v3_turbo_v1/scores/asr_consistency_wer"
DESTINATION = ROOT / "report_figures"
BLUE, ORANGE, DARK = "#2563eb", "#ea580c", "#334155"


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def save(fig, name):
    DESTINATION.mkdir(parents=True, exist_ok=True)
    fig.savefig(DESTINATION / f"{name}.png", dpi=180, facecolor="white")
    fig.savefig(DESTINATION / f"{name}.svg", facecolor="white")
    plt.close(fig)
    print(f"已生成：{name}.png / .svg")


def style(axis):
    axis.grid(axis="y", alpha=0.18)
    axis.set_axisbelow(True)
    axis.spines[["top", "right"]].set_visible(False)


def flow():
    fig, axis = plt.subplots(figsize=(12, 5.7), layout="constrained")
    axis.set(xlim=(0, 12), ylim=(0, 6))
    axis.axis("off")

    def box(x, y, w, h, text, color="#eff6ff", border=BLUE):
        axis.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.1",
                                     facecolor=color, edgecolor=border, linewidth=1.3))
        axis.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=11, color=DARK)

    def arrow(start, end):
        axis.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=14,
                                      color="#64748b", linewidth=1.3))

    box(0.1, 4.6, 3.0, 1.0, "10 位源歌手 × 4 条完整录音\n40 条源录音，约 94.02 分钟")
    box(0.1, 2.9, 3.0, 1.0, "2 位目标歌手：ADIZ / JLEE\n各固定 1 条参考，使用前 25 秒")
    box(4.05, 3.7, 3.5, 1.25, "YingMusic-SVC：80 个转换配对\n固定模型、参数和种子\n生成前记录全局八度移调量 k")
    box(8.5, 4.55, 3.25, 1.0, "源与输出：统一 RMVPE 提取\n参考 F0 = 源 F0 × 2^(k/12)")
    box(4.05, 1.55, 3.5, 1.15, "源与输出：完整 Whisper ASR\n40 条源 + 80 条输出，共 120 条")
    box(8.5, 0.85, 3.25, 1.15, "ASR 转写差异：已测\n真实歌词 WER、听者可懂度\n待人工参考 / 盲听测试", color="#fff7ed", border=ORANGE)
    box(8.5, 2.8, 3.25, 1.15, "音高：Acc@50、F0 MAE\n清浊音：漏检率、误报率\n均已完成 80 对评分")
    arrow((3.2, 5.0), (3.96, 4.55))
    arrow((3.2, 3.45), (3.96, 4.0))
    arrow((7.65, 4.55), (8.41, 4.95))
    arrow((10.1, 4.45), (10.1, 4.04))
    arrow((5.8, 3.6), (5.8, 2.8))
    arrow((7.65, 1.95), (8.41, 1.55))
    axis.text(0.15, 1.45, "统一口径：每对先评分\n→ 同源歌手内平均\n→ 10 位源歌手等权平均",
              fontsize=11, color=DARK, va="center", linespacing=1.8)
    axis.set_title("实验流程与当前完成范围", fontsize=15, pad=10)
    save(fig, "01_experiment_flow")


def pitch_distribution(rows, summary):
    singers = sorted({row["source_singer"] for row in rows})
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.9), layout="constrained")
    for axis, metric, scale, title, ylabel in (
        (axes[0], "acc50", 100, "音高准确率：越高越好", "Acc@50（%）"),
        (axes[1], "f0_mae_cents", 1, "双方有声时的音高误差：越低越好", "F0 MAE（cent）"),
    ):
        values = [[float(row[metric]) * scale for row in rows if row["source_singer"] == singer] for singer in singers]
        axis.boxplot(values, positions=np.arange(len(singers)), widths=0.55, whis=(0, 100),
                     patch_artist=True, showfliers=False,
                     boxprops={"facecolor": "#f1f5f9", "edgecolor": "#94a3b8"},
                     medianprops={"color": DARK}, whiskerprops={"color": "#94a3b8"},
                     capprops={"color": "#94a3b8"})
        for target, color, offset in (("ADIZ", BLUE, -0.12), ("JLEE", ORANGE, 0.12)):
            for index, singer in enumerate(singers):
                group = [float(row[metric]) * scale for row in rows if row["source_singer"] == singer and row["target_singer"] == target]
                axis.scatter(index + offset + np.linspace(-0.055, 0.055, len(group)), group,
                             s=26, color=color, alpha=0.85, zorder=3)
        mean = summary["primary_singer_macro"][metric] * scale
        axis.axhline(mean, color=DARK, linestyle="--", linewidth=1.2)
        axis.set_title(title, fontsize=12)
        axis.set_xticks(range(len(singers)), singers, rotation=40)
        axis.set_ylabel(ylabel)
        axis.set_ylim((85, 100) if metric == "acc50" else (0, 26))
        axis.text(0.025, 0.04, f"总体宏平均：{mean:.2f}{'%' if scale == 100 else ' cent'}",
                  transform=axis.transAxes, fontsize=10, color=DARK,
                  bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85})
        style(axis)
    handles = [Line2D([], [], marker="o", linestyle="", color=BLUE, label="目标 ADIZ"),
               Line2D([], [], marker="o", linestyle="", color=ORANGE, label="目标 JLEE"),
               Line2D([], [], linestyle="--", color=DARK, label="总体宏平均")]
    fig.legend(handles=handles, loc="outside upper center", ncol=3, frameon=False)
    save(fig, "02_pitch_distribution")


def voicing(rows, summary):
    singers = [row["source_singer"] for row in rows]
    miss = [(1 - float(row["voiced_coverage"])) * 100 for row in rows]
    false_alarm = [float(row["voicing_false_alarm"]) * 100 for row in rows]
    x = np.arange(len(rows))
    fig, axis = plt.subplots(figsize=(12, 4.8), layout="constrained")
    for offset, values, color, label in ((-0.19, miss, BLUE, "浊音漏检率"),
                                         (0.19, false_alarm, ORANGE, "清音误报率")):
        bars = axis.bar(x + offset, values, width=0.36, color=color, label=label)
        axis.bar_label(bars, fmt="%.2f", fontsize=9, padding=3,
                       bbox={"facecolor": "white", "edgecolor": "none", "pad": .3})
    macro = summary["primary_singer_macro"]
    axis.axhline((1 - macro["voiced_coverage"]) * 100, color=BLUE, linestyle="--", linewidth=1,
                 label=f"总体漏检率 {(1 - macro['voiced_coverage']) * 100:.2f}%")
    axis.axhline(macro["voicing_false_alarm"] * 100, color=ORANGE, linestyle=":", linewidth=1.4,
                 label=f"总体误报率 {macro['voicing_false_alarm'] * 100:.2f}%")
    axis.set_xticks(x, singers)
    axis.set(ylabel="错误率（%）", ylim=(0, 4.6), title="各源歌手的清浊音错误：均为 8 个配对的平均值，越低越好",
             xlabel="漏检分母：参考有声帧；误报分母：参考无声帧")
    axis.legend(ncol=2, loc="upper left", frameon=False, fontsize=10)
    style(axis)
    save(fig, "03_voicing_errors")


def load_track(path):
    with np.load(path, allow_pickle=False) as data:
        return {"time": data["time_s"].copy(), "f0": data["f0_hz"].copy(),
                "metadata": json.loads(str(data["metadata_json"].item()))}


def pitch_example(rows):
    row = min(rows, key=lambda item: float(item["acc50"]))
    source, output = load_track(row["source_f0_path"]), load_track(row["output_f0_path"])
    times = source["time"]
    reference = source["f0"] * 2 ** (int(row["shift_semitones"]) / 12)
    aligned = np.zeros_like(reference)
    length = min(len(reference), len(output["f0"]))
    aligned[:length] = output["f0"][:length]
    both = (reference > 0) & (aligned > 0)
    mismatch = (reference > 0) != (aligned > 0)
    cost = np.where(mismatch, 50., 0.)
    cost[both] = np.abs(1200 * np.log2(aligned[both] / reference[both]))
    width = min(len(times), 1200)
    cumulative = np.r_[0., np.cumsum(cost)]
    start = int(np.argmax(cumulative[width:] - cumulative[:-width]))
    end_time = min(source["metadata"]["duration_s"], times[start] + 12)
    fig, axes = plt.subplots(2, 1, figsize=(12.5, 6.2), layout="constrained")
    positive = np.r_[reference[reference > 0], output["f0"][output["f0"] > 0]]
    low, high = positive.min() / 1.15, positive.max() * 1.15
    ticks = [tick for tick in (55, 110, 220, 440, 880, 1760, 3520) if low <= tick <= high]
    for axis in axes:
        axis.plot(times, np.where(reference > 0, reference, np.nan), color=BLUE, lw=1.25, label="源 F0 经记录中的移调量调整")
        axis.plot(output["time"], np.where(output["f0"] > 0, output["f0"], np.nan), color=ORANGE, lw=.85, label="转换输出 F0")
        axis.fill_between(times, 0, 1, where=mismatch, transform=axis.get_xaxis_transform(),
                           color="#cbd5e1", alpha=.55, linewidth=0, label="清浊音不一致")
        axis.set_yscale("log", base=2)
        axis.set(ylim=(low, high), ylabel="F0（Hz，倍频程刻度）")
        axis.set_yticks(ticks, [str(tick) for tick in ticks])
        style(axis)
    axes[0].set_xlim(0, source["metadata"]["duration_s"])
    axes[0].set_title(f"{row['pair_id']}：最低 Acc@50 的诊断样例\nk = {int(row['shift_semitones']):+d} 半音；Acc@50 = {float(row['acc50']):.2%}；MAE = {float(row['f0_mae_cents']):.2f} cent", fontsize=12)
    axes[0].legend(loc="upper left", ncol=3, fontsize=9, framealpha=.9)
    axes[1].set(xlim=(times[start], end_time), xlabel="原始时间轴（秒）",
                title="误差最大的 12 秒窗口：仅用于诊断展示，评分使用完整录音")
    save(fig, "04_pitch_example")


def lyric_comparison(rows, pairs, summary):
    x = np.arange(len(rows))
    fig, (axis, edits_axis) = plt.subplots(1, 2, figsize=(13.5, 4.9), width_ratios=(2, 1), layout="constrained")
    bars = axis.bar(x, [float(row["asr_disagreement_wer"]) * 100 for row in rows], .6, color=BLUE, label="词级差异（WER）")
    axis.bar_label(bars, fmt="%.2f", fontsize=9, padding=3)
    macro = summary["primary_singer_macro"]
    axis.axhline(macro["asr_disagreement_wer"] * 100, color=BLUE, linestyle="--", lw=1,
                 label=f"总体词级差异 {macro['asr_disagreement_wer']:.2%}")
    axis.set_xticks(x, [row["source_singer"] for row in rows], rotation=35)
    axis.set(ylabel="词级 ASR 转写差异率（%）", ylim=(0, 10.4), title="每位源歌手的 8 个配对均值")
    axis.legend(fontsize=9, frameon=False, ncol=2)
    style(axis)
    totals = [sum(int(row[field]) for row in pairs) for field in ("substitutions", "deletions", "insertions")]
    bars = edits_axis.barh(["替换", "删除", "插入"], totals, color=[BLUE, "#64748b", ORANGE], height=.55)
    edits_axis.invert_yaxis()
    for bar, value in zip(bars, totals):
        edits_axis.text(value + 6, bar.get_y() + bar.get_height() / 2,
                        f"{value} 次\n占编辑项 {value / sum(totals):.1%}", va="center", fontsize=10)
    edits_axis.set(xlabel="源与输出转写之间的编辑次数", xlim=(0, max(totals) * 1.5), title=f"80 对累计：{sum(totals)} 次词级编辑")
    edits_axis.spines[["top", "right"]].set_visible(False)
    edits_axis.grid(axis="x", alpha=.15)
    edits_axis.set_axisbelow(True)
    fig.suptitle("仅词级 WER：参考为源自动转写，结果表示 ASR 转写差异", fontsize=12)
    save(fig, "05_asr_consistency")


def main():
    font = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    font_manager.fontManager.addfont(str(font))
    plt.rcParams.update({"font.family": font_manager.FontProperties(fname=font).get_name(),
                         "font.size": 10, "axes.unicode_minus": False, "svg.fonttype": "path"})
    pitch = json.loads((PITCH / "summary.json").read_text())
    lyrics = json.loads((LYRICS / "summary.json").read_text())
    if not pitch["complete"] or not lyrics["complete"]:
        raise ValueError("报告插图需要完整的两组评分")
    pitch_pairs, lyric_pairs = read_csv(PITCH / "per_pair.csv"), read_csv(LYRICS / "per_pair.csv")
    if {row["pair_id"] for row in pitch_pairs} != {row["pair_id"] for row in lyric_pairs}:
        raise ValueError("音高与 ASR 评分的配对不一致")
    if len(pitch_pairs) != 80 or len(lyric_pairs) != 80:
        raise ValueError("配对数不是预定的 80 对")
    flow()
    pitch_distribution(pitch_pairs, pitch)
    voicing(read_csv(PITCH / "by_source_singer.csv"), pitch)
    pitch_example(pitch_pairs)
    lyric_comparison(read_csv(LYRICS / "by_source_singer.csv"), lyric_pairs, lyrics)


if __name__ == "__main__":
    main()
