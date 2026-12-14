"""Build a Chinese standalone audition page with embedded PCM16 audio."""
import base64
import csv
import html
import io
import json
from pathlib import Path

from style_utils import RUN, acoustic, save_json, sha256
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pyloudnorm as pyln
import soundfile as sf

LABELS = {"baseline": "转换基准 · 不注入", "reverse": "反向注入 α = −1", "weak": "气声方向 α = 0.5",
    "normal": "气声方向 α = 1", "strong": "气声方向 α = 2", "leave_singer_out": "跨歌手方向 α = 1",
    "random": "等范数随机方向", "breathy_reference": "替换为气声参考（向量 + 梅尔提示）"}


def image(path):
    return '<img src="data:image/png;base64,'+base64.b64encode(path.read_bytes()).decode()+'">'


def previews(case):
    paths = list((RUN / "audio" / case).glob("*.wav"))
    waves, gains, before = {}, {}, {}
    meter = pyln.Meter(44100)
    for path in paths:
        wave, sr = sf.read(path)
        assert sr == 44100 and wave.ndim == 1 and np.isfinite(wave).all()
        loudness = meter.integrated_loudness(wave)
        gain = 10 ** ((-23-loudness)/20)
        waves[path.stem] = wave * gain
        gains[path.stem] = gain
        before[path.stem] = loudness
    common = min(1, 0.95/max(np.max(np.abs(w)) for w in waves.values()))
    result, manifest = {}, []
    for name, wave in waves.items():
        wave = wave * common
        path = RUN / "preview_audio" / case / (name+".wav")
        path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(path, wave, 44100, subtype="PCM_16")
        data = path.read_bytes()
        result[name] = '<audio controls preload="metadata" src="data:audio/wav;base64,'+base64.b64encode(data).decode()+'"></audio>'
        manifest.append({"case_id": case, "name": name, "source_lufs": before[name],
            "gain_db": float(20*np.log10(gains[name]*common)), "preview_lufs": float(meter.integrated_loudness(wave)),
            "peak": float(np.abs(wave).max()), "sha256": sha256(path), "sample_rate": 44100,
            "subtype": "PCM_16", "duration_s": len(wave)/44100})
    return result, manifest


def figures(summary, vectors, spec):
    available = {f.name for f in font_manager.fontManager.ttflist}
    for name in ("Noto Sans CJK SC", "Noto Sans CJK JP", "WenQuanYi Micro Hei", "DejaVu Sans"):
        if name in available:
            plt.rcParams["font.family"] = name
            break
    plt.rcParams["axes.unicode_minus"] = False
    directory = RUN / "figures"
    directory.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(9, 3.7), constrained_layout=True)
    alignment = vectors["song_direction_cosine_to_global"]
    ax.bar(range(1,len(alignment)+1), alignment, color="#1e8875")
    ax.axhline(0,color="#555",lw=.8); ax.set_ylim(-1,1)
    ax.set(xlabel="提取歌曲编号",ylabel="与总体方向的余弦相似度",title="不同歌曲提取的候选方向是否一致")
    fig.savefig(directory/"direction_consistency.png",dpi=160); plt.close(fig)
    groups = summary["groups"]
    fig, axes = plt.subplots(1,2,figsize=(11,4.8),constrained_layout=True)
    labels = [LABELS[g["condition"]] for g in groups]
    for ax, key, title, limits in ((axes[0],"relative_acc50","相对转换基准的 F0 Acc@50",(0,1.02)),
                                    (axes[1],"embedding_cosine_to_baseline","与基准的 CAMPPlus 相似度",(0,1.02))):
        ax.barh(labels,[g[key] for g in groups],color="#1e8875")
        ax.invert_yaxis(); ax.set_xlim(*limits); ax.set_title(title)
    fig.savefig(directory/"stability.png",dpi=160); plt.close(fig)
    fig, ax = plt.subplots(figsize=(8,3.8),constrained_layout=True)
    for case in spec["cases"]:
        records = json.loads((RUN/"records"/(case["case_id"]+".json")).read_text())["records"]
        points=sorted([r for r in records if r["condition"] in ("reverse","baseline","weak","normal","strong")], key=lambda r:r["alpha"])
        ax.plot([r["alpha"] for r in points],[r["output_direction_projection"] for r in points],marker="o",label=case["target_singer"]+" · "+case["reference_song"])
    ax.set(xlabel="注入强度 α",ylabel="输出嵌入沿候选方向的投影",title="内部嵌入响应（不能单独证明气声增强）")
    ax.legend(fontsize=8); fig.savefig(directory/"embedding_response.png",dpi=160); plt.close(fig)
    references = list(csv.DictReader((RUN/"reference_features.csv").open()))
    reference_by_pair = {}
    for row in references:
        reference_by_pair.setdefault(row["pair_id"], {})[row["role"]] = row
    generated = list(csv.DictReader((RUN/"per_condition.csv").open()))
    fig, axes = plt.subplots(1,2,figsize=(12,5.7),constrained_layout=True)
    for ax, field, title in ((axes[0],"highband_flatness","高频谱平坦度变化"),
                              (axes[1],"spectral_slope_db_oct","谱倾斜变化（dB / 八度）")):
        values = [[float(pair["breathy"][field])-float(pair["control"][field]) for pair in reference_by_pair.values()]]
        values += [[float(r[field+"_change"]) for r in generated if r["condition"]==g["condition"]] for g in groups]
        labels = ["真实配对（全片）"]+[LABELS[g["condition"]] for g in groups]
        means = [np.mean(v) for v in values]
        ax.bar(range(len(values)),means,color=["#bb7930"]+["#1e8875"]*len(groups),alpha=.7)
        for index, points in enumerate(values):
            offsets=np.linspace(-.12,.12,len(points))
            ax.scatter(index+offsets,points,color="#253a32",s=12,zorder=3)
        ax.axhline(0,color="#555",lw=.8); ax.set_xticks(range(len(labels)),labels,rotation=60,ha="right",fontsize=8)
        ax.set_title(title)
    fig.savefig(directory/"acoustic_response.png",dpi=160); plt.close(fig)
    return directory


def main():
    spec = json.loads((RUN/"spec.json").read_text())
    summary = json.loads((RUN/"summary.json").read_text())
    vectors = json.loads((RUN/"vector_summary.json").read_text())
    manifest = json.loads((RUN/"manifest.json").read_text())
    assert summary["completed_conditions"] == summary["planned_conditions"]
    directory = figures(summary,vectors,spec)
    groups = {r["condition"]: r for r in summary["groups"]}
    normal = groups["normal"]
    body = ['<h1>气声风格向量实验</h1>', '<p class="lead">GTSinger 配对参考 → 差向量提取 → YingMusic-SVC 注入试听</p>',
        '<p>数据集采用 <a href="https://huggingface.co/datasets/GTSinger/GTSinger">GTSinger</a>，利用同歌手、同歌词的自然演唱与气声演唱做配对；组织方式见<a href="https://github.com/AaronZ345/GTSinger/blob/main/docs/data-format.md">官方数据说明</a>。</p>',
        f'<p>本轮使用 {len(manifest["rows"])} 对录音：{vectors["extraction_pairs"]} 对用于提取，{vectors["test_pairs"]} 对来自保留歌曲，用作试听参考。2 位参考歌手，6 首提取歌曲与 4 首试听歌曲按歌名全局分开。下载源为 AI-ModelScope/GTSinger，版本标记 {html.escape(manifest["revision"])}，每条文件核验 SHA256。</p>',
        '<h2>做了什么</h2><p>使用项目已有的 192 维 CAMPPlus 编码器，逐对计算 <code>d = E(气声) − E(自然)</code>，先在歌曲内平均，再按歌手等权平均。注入为 <code>s′ = norm(s) × normalize(s + αd)</code>；α = 0 严格返回原向量。没有新增训练。</p>',
        '<p>源歌词来自已有 M4Singer 测试片段。所有分支使用同一源 F0、种子、30 步和 CFG 0.7，关闭自动八度移调。向量分支固定自然参考的梅尔提示；“气声参考替换”同时改变参考向量与梅尔提示，是另一种方法对照。</p>',
        f'<p>两个歌手各自提取方向的余弦为 <b>{vectors["between_singer_direction_cosine"]:.3f}</b>。α = 1 的平均 F0 Acc@50 为 <b>{normal["relative_acc50"]:.1%}</b>，与基准嵌入相似度为 <b>{normal["embedding_cosine_to_baseline"]:.3f}</b>。这些数据说明输入及输出响应；气声感、换人感和失真需要分别试听判断。</p>',
        '<p>两位歌手的方向接近正交，共享方向仍弱。CAMPPlus 原本用于说话人表征，差向量仍可能混有音色、音区和录音差异。本页称其为“候选风格方向”。同歌词配对的乐谱音高也有差异，详见 <code>pair_score_audit.json</code>。4 组试听属于首轮验证，不能代表所有歌手。</p>',
        '<h2>图表</h2>', image(directory/"direction_consistency.png"), image(directory/"stability.png"), image(directory/"embedding_response.png"), image(directory/"acoustic_response.png"),
        '<p>最后一图的柱为均值，点为逐条结果。真实录音使用完整的配对片段，生成音频与转换基准比较。高频平坦度和谱倾斜用于描述声学变化，不能单独作为气声识别结果。</p>',
        '<h2>试听</h2><p>先听自然/气声参考，再比较转换基准、α = 1、跨歌手方向与参考替换。反向和随机方向用于检查变化是否具有方向性。所有试听文件以标量增益对齐至 −23 LUFS，再施加组内共同防削波增益；不改变音高、不加压缩或混响。评分使用未经响度对齐的浮点输出。</p>']
    all_previews=[]
    listening=[]
    for index, case in enumerate(spec["cases"],1):
        audio, preview_manifest = previews(case["case_id"])
        all_previews.extend(preview_manifest)
        body.append(f'<section><h3>{index}. {html.escape(case["source_singer"])} → {html.escape(case["target_singer"])}</h3><p>参考歌曲：{html.escape(case["reference_song"])}；源歌词：{html.escape(case["lyrics"])}</p><div class="grid">')
        for key,label in [("source","源歌声"),("natural_reference","自然演唱参考"),("breathy_reference","真实气声参考")]:
            body.append('<div class="card"><b>'+label+'</b>'+audio[key]+'</div>')
        body.append('</div><div class="grid">')
        for key,label in LABELS.items():
            # The natural breathy recording and the generated comparison use distinct filenames.
            preview_key = "generated_breathy_reference" if key=="breathy_reference" else key
            body.append('<div class="card"><b>'+html.escape(label)+'</b>'+audio[preview_key]+'</div>')
            listening.append({"case_id":case["case_id"],"condition":key,"breathiness_1_to_5":"", "identity_similarity_1_to_5":"", "quality_1_to_5":"", "comment":""})
        body.append('</div></section>')
    body.extend(['<h2>文件与复现</h2><p>本目录包含 <code>manifest.json</code>、<code>style_vectors.pt</code>、<code>spec.json</code>、逐条指标 <code>per_condition.csv</code> 和试听评分表 <code>listening_template.csv</code>。全部音频和图片已内嵌，可离线浏览。</p>',
        '<p>数据与音频来源：GTSinger、M4Singer；本页包含裁剪、歌声转换和响度调整后的版本。GTSinger 采用 <a href="https://huggingface.co/datasets/GTSinger/GTSinger/blob/main/dataset_license.md">CC BY-NC-SA 4.0</a>。主模型：YingMusic-SVC。人工风格评分尚未填写。</p>'])
    css='body{max-width:1100px;margin:36px auto;padding:0 20px;font:16px/1.7 system-ui;color:#19352f;background:#f7faf8}h1,h2{color:#126b59}h1{margin-bottom:0}.lead{font-size:20px}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:12px;margin:16px 0}.card{background:white;border:1px solid #cfded7;border-radius:10px;padding:14px}audio{display:block;width:100%;margin-top:12px}img{display:block;width:100%;margin:20px 0;background:white}section{margin:30px 0;padding-top:10px;border-top:2px solid #bfd5ca}code{background:#e7efe9;padding:2px 4px}a{color:#166d9a}'
    script='''<script>
for (const audio of document.querySelectorAll('audio')) {
  const status=document.createElement('small'); audio.after(status);
  const ready=()=>{status.textContent=Number.isFinite(audio.duration)?'时长 '+audio.duration.toFixed(2)+' 秒':'音频已加载';};
  audio.addEventListener('loadedmetadata',ready);
  audio.addEventListener('error',()=>{status.textContent='媒体错误 '+(audio.error?.code||'')+'：请使用浏览器打开本页';});
  if(audio.readyState>=1)ready();
}
</script>'''
    document='<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>气声风格向量实验</title><style>'+css+'</style><body>'+''.join(body)+script+'</body></html>'
    (RUN/"report.html").write_text(document)
    save_json(RUN/"preview_manifest.json", {"files":all_previews})
    with (RUN/"listening_template.csv").open("w",newline="") as file:
        writer=csv.DictWriter(file,fieldnames=list(listening[0]));writer.writeheader();writer.writerows(listening)
    save_json(RUN/"report_audit.json", {"audio_players": document.count('<audio '), "figures": document.count('<img '),
        "all_audio_embedded": True, "all_figures_embedded": True, "conditions":len(listening),
        "completed":True,"report_sha256":sha256(RUN/"report.html")})
    print(RUN/"report.html")


if __name__ == "__main__":
    main()
