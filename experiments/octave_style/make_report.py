"""LUFS-matched listening reports; no automatic falsetto classification."""
import argparse
import base64
import csv
from html import escape
from html.parser import HTMLParser
import io
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "experiments/pitch_shift"))
from pitch_utils import save_json, sha256
DEFAULT_RUN = HERE / "outputs/male_octave_v1"
os.environ.setdefault("MPLCONFIGDIR", str(DEFAULT_RUN / "matplotlib_cache"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pyloudnorm as pyln
import soundfile as sf

LABELS = {"source": "原始男声（先确认起点声质）", "reference": "同一男声的音色参考片段",
          "baseline": "转换后男声基线：额外 +0", "up6": "在男声基线上 +6 半音",
          "up12": "在男声基线上 +12 半音（升八度）",
          "up12_fixed_residual": "+12 对照：保持原来的 F0 关联动态音色残差"}


def uri(data, mime):
    return f"data:{mime};base64," + base64.b64encode(data).decode("ascii")


def fmt(value, digits=2):
    return f"{value:.{digits}f}" if value is not None else "—"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, default=DEFAULT_RUN)
    a = p.parse_args()
    run = a.run
    spec = json.loads((run/"spec.json").read_text())
    summary = json.loads((run/"summary.json").read_text())
    if summary["completed_conditions"] != summary["planned_conditions"]:
        raise ValueError("Finish generation first")
    rows = list(csv.DictReader((run/"per_condition.csv").open()))
    assert len(rows) == 24 and len({(r["case_id"], r["condition"]) for r in rows}) == 24
    # Keep paths to avoid collisions between the two run_experiment.py files.
    for relative, expected_sha in spec["code_sha256"].items():
        source = ROOT/relative
        if sha256(source) != expected_sha:
            raise ValueError(f"Generation source changed: {relative}")
        snapshot = run/"provenance"/relative
        snapshot.parent.mkdir(parents=True, exist_ok=True)
        snapshot.write_bytes(source.read_bytes())
    for row in rows:
        path = run/"audio"/row["case_id"]/(row["condition"]+".wav")
        assert sha256(path) == row["audio_sha256"]
    independent = {}
    for path in sorted((run/"independent_pitch").glob("*/summary.json")):
        result = json.loads(path.read_text())
        case_id = result["case_id"]
        assert case_id in {c["case_id"] for c in spec["cases"]}
        for condition, expected_sha in result["audio_sha256"].items():
            assert sha256(run/"audio"/case_id/(condition+".wav")) == expected_sha
        independent[case_id] = result
    by = {(r["case_id"],r["condition"]): r for r in rows}
    assets = run/"report_assets"
    assets.mkdir(exist_ok=True)
    font = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
    font_manager.fontManager.addfont(font)
    plt.rcParams.update({"font.family":font_manager.FontProperties(fname=font).get_name(),
        "axes.unicode_minus":False,"axes.spines.top":False,"axes.spines.right":False,
        "axes.grid":True,"grid.alpha":0.2,"savefig.dpi":150})
    figures = []
    def image(name, alt):
        plt.tight_layout()
        path = assets/(name+".png")
        plt.savefig(path,bbox_inches="tight")
        plt.savefig(assets/(name+".svg"),bbox_inches="tight")
        plt.close()
        figures.append(str(path.relative_to(run)))
        return f'<img alt="{escape(alt)}" src="{uri(path.read_bytes(),"image/png")}">'

    fig, ax = plt.subplots(figsize=(8.4,4))
    for case in spec["cases"]:
        points = [by[(case["case_id"],k)] for k in ("baseline","up6","up12")]
        ax.plot([0,6,12],[float(r["achieved_semitones"]) for r in points],marker="o",alpha=0.7,label=case["case_id"])
    ax.plot([0,6,12],[0,6,12],linestyle="--",color="gray",label="要求的变化")
    ax.set(xlabel="相对转换后男声要求的半音",ylabel="实测半音（共同有声帧差的中位数）",title="先确认是否真的升了八度")
    ax.set_xticks([0,6,12]); ax.legend(fontsize=9,ncol=2)
    response = image("response","要求的移调与实测结果")

    meter = pyln.Meter(44100)
    normalizations, primary_sections, ablation_sections, templates = [], [], [], []
    for case in spec["cases"]:
        case_id = case["case_id"]
        raw_dir = run/"audio"/case_id
        waves = {}
        loudness = {}
        for name in LABELS:
            wave,sr = sf.read(raw_dir/(name+".wav"),dtype="float64")
            assert sr == 44100 and wave.ndim == 1 and np.isfinite(wave).all()
            waves[name] = wave
            loudness[name] = float(meter.integrated_loudness(wave))
            if not np.isfinite(loudness[name]):
                raise ValueError(f"Cannot measure loudness: {case_id}/{name}")
        desired = -23.0
        balanced = {name:wave*10**((desired-loudness[name])/20) for name,wave in waves.items()}
        common = min(1.0,0.95/max(float(np.max(np.abs(w))) for w in balanced.values()))
        preview_dir = assets/"audio"/case_id
        preview_dir.mkdir(parents=True,exist_ok=True)
        players = {}
        for name,wave in balanced.items():
            path = preview_dir/(name+".wav")
            sf.write(path,wave*common,44100,subtype="PCM_16")
            decoded,_ = sf.read(path,dtype="float64")
            measured = float(meter.integrated_loudness(decoded))
            normalizations.append({"case_id":case_id,"condition":name,"raw_lufs":loudness[name],
                "preview_lufs":measured,"requested_lufs":desired,"common_peak_gain":common,
                "scalar_gain":10**((desired-loudness[name])/20)*common,
                "preview_file":str(path.relative_to(run)),"sha256":sha256(path)})
            players[name] = f'<div><label>{escape(LABELS[name])}</label><audio controls preload="metadata" src="{uri(path.read_bytes(),"audio/wav")}"></audio></div>'
        contours = np.load(run/"contours"/(case_id+".npz"))
        fig,ax = plt.subplots(figsize=(9.3,3))
        for key,label in (("baseline_f0","转换基线 F0"),("up12_expected_f0","基线 F0 × 2"),("up12_f0","+12 实测 F0")):
            f0 = contours[key]
            ax.plot(np.arange(len(f0))*0.01,np.where(f0>1,f0,np.nan),
                    linestyle="--" if "expected" in key else "-",label=label,alpha=0.85)
        independent_note = ""
        if case_id in independent:
            result = independent[case_id]
            with np.load(run/"independent_pitch"/case_id/"pyin.npz") as checked:
                f0 = checked["up12"]
                ax.plot(np.arange(len(f0))*result["hop_samples"]/result["sample_rate"],
                    np.where(f0>1,f0,np.nan),linestyle=":",label="+12 pYIN 独立复核",alpha=0.8)
            independent_note = f'''<p><strong>独立音高复核：</strong>pYIN 对同一对音频测得整体移调 {result['achieved_semitones']:.2f} 半音、Acc@50 {result['relative']['acc50']*100:.2f}%。两种提取方法均提示较多帧偏离目标；这增加了移调不稳定的证据，但不是人工核验的真实 F0，更不是假声标签。</p>'''
        ax.set(xlabel="片段内时间（秒）",ylabel="F0（Hz）",title=case_id)
        ax.legend()
        contour_image = image(case_id,"转换后男声和升八度输出的 F0")
        shifted = by[(case_id,"up12")]
        stratum = "所选片段中较低音区" if case["stratum"]=="lower" else "所选片段中较高音区"
        review = f'''<div class="review" data-case="{case_id}"><label>听完 +12 后的主要感受（可选）：
<select><option value="">未评</option><option value="falsetto_like">更有假声感</option><option value="similar_quality">仍像原声质的高音</option><option value="changed_identity">更像换了一个人或女性化</option><option value="artifact">失真或不自然</option><option value="uncertain">不确定</option></select></label>
<input type="text" aria-label="试听备注" placeholder="可补充气息感、轻薄感、原片段是否已有假声感等"></div>'''
        primary_sections.append(f'''<section><h2>{escape(case_id)} · {stratum}</h2>
<p>源片段：{escape(case['source_item'])}；参考：{escape(case['reference_item'])}。歌词：{escape(case['lyrics'])}。</p>
<p>+0 与 +12 输出各自有声帧的 F0 中位数：{float(by[(case_id,'baseline')]['output_median_f0_hz']):.1f} → {float(shifted['output_median_f0_hz']):.1f} Hz。+12 实测整体移调 {float(shifted['achieved_semitones']):.3f} 半音；相对转换基线目标 F0 的 Acc@50 为 {float(shifted['relative_acc50'])*100:.2f}%；CAMPPlus 对基线相似度 {float(shifted['speaker_cosine_to_baseline']):.4f}。以上均不是假声判定。</p>
{contour_image}{independent_note}<div class="audio-grid">{''.join(players[k] for k in ('source','reference','baseline','up6','up12'))}</div>{review}</section>''')
        ablation_sections.append(f'<section><h2>{escape(case_id)}</h2><div class="audio-grid">{players["up12"]}{players["up12_fixed_residual"]}</div></section>')
        templates.append({"case_id":case_id,"condition":"up12","baseline_voice_quality":"",
                          "falsetto_like":"","identity_changed":"","artifacts":"","notes":""})
    save_json(run/"preview_manifest.json",normalizations)
    if not (run/"listening_template.csv").exists():
        with (run/"listening_template.csv").open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(templates[0]));w.writeheader();w.writerows(templates)
    table=[]
    for g in summary["groups"]:
        table.append(f'<tr><td>{escape(LABELS[g["condition"]])}</td><td>{fmt(g["achieved_semitones"],3)}</td><td>{fmt(g["relative_acc50"]*100)}%</td><td>{fmt(g["relative_mae_cent"])}</td><td>{fmt(g["speaker_cosine_to_baseline"],4)}</td></tr>')
    css='''<style>body{max-width:1100px;margin:auto;padding:24px;font:16px/1.7 system-ui,sans-serif;background:#fff;color:#222}img{max-width:100%;height:auto}section{margin:32px 0}.audio-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(250px,1fr));gap:16px}audio{width:100%;display:block}table{border-collapse:collapse;width:100%}td,th{padding:9px;border-bottom:1px solid #ccc;text-align:left}.table-wrap{overflow:auto}.review{margin:16px 0}.review input{display:block;width:95%;margin-top:8px}select,input,button{font:inherit;padding:6px}code{overflow-wrap:anywhere}@media(prefers-color-scheme:dark){body{background:#171717;color:#eee}td,th{border-color:#555}input,select,button{background:#292929;color:#eee}}</style>'''
    diagnostics=(ROOT/"experiments/pitch_shift/media_diagnostics.js").read_text()
    export='''<script>document.getElementById("export-listening").addEventListener("click",()=>{const data=Array.from(document.querySelectorAll(".review")).map(row=>({case_id:row.dataset.case,condition:"up12",judgment:row.querySelector("select").value,notes:row.querySelector("input").value}));const url=URL.createObjectURL(new Blob([JSON.stringify({experiment:"male_octave_v1",ratings:data},null,2)],{type:"application/json"}));const a=document.createElement("a");a.href=url;a.download="male_octave_listening.json";a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);});</script>'''
    up12_group = next(g for g in summary["groups"] if g["condition"] == "up12")
    worst = min((r for r in rows if r["condition"] == "up12"), key=lambda r: float(r["relative_acc50"]))
    body=f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>男声升八度与假声感探索</title>{css}
<h1>固定男声音色：整体升八度是否带来假声感？</h1>
<p><strong>客观阶段已完成；是否有假声感仍待人工试听。音高翻倍、音色相似度变化都不能单独证明产生了假声唱法。</strong></p>
<p>+12 的平均实测移调为 {up12_group['achieved_semitones']:.3f} 半音，Acc@50 为 {up12_group['relative_acc50']*100:.2f}%。其中 {escape(worst['case_id'])} 的 Acc@50 为 {float(worst['relative_acc50'])*100:.2f}%，存在较多偏离目标的帧，需结合下方 F0 图和试听检查，不能把这些偏差当成假声证据。</p>
<p>采用 M4Singer 的 Bass-1、Tenor-1、Tenor-2，同一歌手的另一段作为音色参考。每位两段，共六例。自动升降八度关闭，EnergyAdapter 关闭，基础 F0 移调为 0；所有 +6、+12 都相对转换后的男声基线解释，没有叠加旧实验的自动八度。</p>
<p>沿用已有模型，把有声 F0 条件乘以 2 后重新合成。没有新增或训练移调 MLP，也没有对生成后的波形执行变调处理。</p>
<p>固定参考、内容、随机噪声、{spec['steps']} 步生成、CFG={spec['cfg']}。常规 +12 会重新计算原模型的 F0 关联动态音色残差；另有固定该残差的 +12 对照，见<a href="residual_ablation.html">动态音色分支对照页</a>。</p>
<p>试听按片段分别进行 BS.1770 响度测量和纯标量增益对齐，再为同一组加共同防削波增益。没有压缩器或限幅器；各档的试听响度一致，原始浮点音频用于所有客观评分。</p>
<section><h2>先检查移调是否实现</h2>{response}<div class="table-wrap"><table><thead><tr><th>条件</th><th>实测半音</th><th>转换基线 Acc@50</th><th>基线 MAE，cent</th><th>音色嵌入相似度</th></tr></thead><tbody>{''.join(table)}</tbody></table></div><p>先在每位歌手内部平均两个片段，再对三位歌手平均。原调指标是自比较；相对 F0 目标为转换基线 F0 × 2^(半音/12)。RMVPE 误差会影响评分，不补偿额外八度错误。</p></section>
<section><h2>如何听这组对照</h2><ol><li>先听原始男声与 +0：原录音没有真声/假声标签，起点也可能已经混有假声。</li><li>比较等响度的 +0、+6、+12，留意声质是否更轻薄或气息感变化；同时分别记录换人感、女性化和失真。</li><li>低音区升八度不一定进入很高音区。Bass 与 Tenor 的绝对音高不同，不能把“升了八度”视为统一的声区阈值。</li><li>可在下方选择主要听感并导出记录。这是有标签的探索性试听，不是正式盲听实验；未填写的项目保持未评。</li></ol></section>
{''.join(primary_sections)}<button id="export-listening" type="button">导出我的试听记录</button>
<section><h2>解释边界</h2><ul><li>没有训练假声分类器，也没有人工确认标签；本轮不自动输出“产生假声”的结论。</li><li>部分升八度目标超出该歌手在数据中的原音域，可能出现模型外推、音色漂移或失真。目标男声条件固定不等于输出一定保持男性身份。</li><li>“固定动态残差”对照只冻结 F0→音色残差这一条分支；内容条件中的 F0 仍改变，不表示冻结了所有声质因素。</li><li>本轮是同一歌手的重合成与移调，不是陌生歌手泛化或真实生理声区测试；也没有排除预训练模型对数据集的重叠。</li><li>所有图片和当前页音频已内嵌；文件解码核验不等于已经确认你的 VSCode 客户端能够播放。</li></ul>
<p>来源：<a href="https://proceedings.neurips.cc/paper_files/paper/2022/file/2de60892dd329683ec21877a4e7c3091-Paper-Datasets_and_Benchmarks.pdf">M4Singer 原论文（歌手性别与声部）</a>；<a href="https://pmc.ncbi.nlm.nih.gov/articles/PMC9822708/">声质研究（频率与声质不是同一个量）</a>；<a href="https://github.com/csteinmetz1/pyloudnorm">pyloudnorm</a>。</p></section><script>{diagnostics}</script>{export}</html>'''
    (run/"report.html").write_text(body)
    advanced=f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>F0 动态音色残差对照</title>{css}<h1>同为 +12 半音：动态音色残差是否影响声质？</h1><p>左侧为正常重算残差，右侧沿用 +0 的源动态音色残差。目标歌手、F0 音高条件、内容、随机噪声和生成参数相同；同一例的试听已对齐响度。这里只比较这条分支的作用，不直接判定假声。</p><a href="report.html">返回主报告</a>{''.join(ablation_sections)}<script>{diagnostics}</script></html>'''
    (run/"residual_ablation.html").write_text(advanced)

    class Audit(HTMLParser):
        def __init__(self):super().__init__();self.audio=0;self.images=0
        def handle_starttag(self,tag,attrs):
            d=dict(attrs)
            if tag not in ("audio","img"):return
            src=d["src"];assert src.startswith("data:")
            payload=base64.b64decode(src.split(",",1)[1],validate=True)
            if tag=="audio":
                wave,sr=sf.read(io.BytesIO(payload),dtype="float32")
                assert sr==44100 and np.isfinite(wave).all() and np.any(wave!=0) and np.max(np.abs(wave))<=0.951
                self.audio+=1
            else:assert payload.startswith(b"\x89PNG");self.images+=1
    counts={}
    for filename in ("report.html","residual_ablation.html"):
        audit=Audit();audit.feed((run/filename).read_text());counts[filename]={"audio":audit.audio,"images":audit.images}
    max_spread=0
    for case in spec["cases"]:
        values=[r["preview_lufs"] for r in normalizations if r["case_id"]==case["case_id"]]
        spread=max(values)-min(values);assert spread<0.02;max_spread=max(max_spread,spread)
    assert len(rows)==24 and len({(r["case_id"],r["condition"]) for r in rows})==24
    save_json(run/"report_audit.json",{"status":"passed","pages":counts,"conditions":len(rows),
        "max_preview_lufs_spread":max_spread,"normalization":"scalar gain only; common peak attenuation",
        "generation_code_snapshots":"provenance/ (paths preserved; hashes match spec.json)",
        "report_script_sha256":sha256(Path(__file__)),
        "independent_pitch_cases":list(independent),
        "human_style_judgment":"pending","client_playback":"not observed"})
    print(json.dumps({"report":str(run/"report.html"),"pages":counts,"max_lufs_spread":max_spread}),flush=True)


if __name__=="__main__":main()
