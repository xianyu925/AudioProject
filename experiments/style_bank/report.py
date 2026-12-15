"""Standalone, lazily loaded audition report for all GTSinger style labels."""
import base64
import csv
import hashlib
import html
import io
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from experiments.style_bank.prepare import RUN,FAMILIES
from experiments.style_vector.style_utils import read_excerpt,save_json,sha256
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pyloudnorm as pyln
import soundfile as sf
import torch

KINDS={"paired":"同歌手、同歌词配对","within_singer_unpaired":"同歌手、跨歌曲分组",
       "between_singer_confounded":"跨歌手类别差（含身份差异）"}


def picture(path):
    return '<img src="data:image/png;base64,'+base64.b64encode(path.read_bytes()).decode()+'">'


def font():
    available={f.name for f in font_manager.fontManager.ttflist}
    for name in ("Noto Sans CJK SC","Noto Sans CJK JP","WenQuanYi Micro Hei","DejaVu Sans"):
        if name in available:plt.rcParams["font.family"]=name;break
    plt.rcParams["axes.unicode_minus"]=False


def overview_figures(manifest,bank,summary):
    directory=RUN/"figures";directory.mkdir(exist_ok=True)
    ids=list(manifest["styles"]);labels=[manifest["styles"][i]["label"] for i in ids]
    matrix=torch.stack([bank["directions"][i] for i in ids])
    matrix=torch.nn.functional.normalize(matrix,dim=-1)
    cosine=(matrix@matrix.T).numpy()
    fig,ax=plt.subplots(figsize=(9,8),constrained_layout=True)
    artist=ax.imshow(cosine,vmin=-1,vmax=1,cmap="RdBu_r")
    ax.set_xticks(range(len(ids)),labels,rotation=55,ha="right")
    ax.set_yticks(range(len(ids)),labels);ax.set_title("16 个候选方向之间的余弦相似度")
    fig.colorbar(artist,ax=ax,shrink=.7);fig.savefig(directory/"direction_similarity.png",dpi=150);plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(13,6),constrained_layout=True)
    groups={r["style_id"]:r for r in summary["groups"] if r["alpha"]==6}
    colors=["#318472" if manifest["styles"][i]["kind"]=="paired" else "#bb873c" for i in ids]
    values=[[bank["details"][i]["direction_norm"] for i in ids],
            [groups[i]["relative_acc50"] for i in ids],
            [groups[i]["embedding_cosine_to_baseline"] for i in ids]]
    titles=["原始方向范数","α=6：F0 Acc@50（辅助）","α=6：CAMPPlus 相似度"]
    for ax,vs,title in zip(axes,values,titles):
        ax.barh(labels,vs,color=colors);ax.invert_yaxis();ax.set_title(title,fontsize=11)
    fig.savefig(directory/"overview.png",dpi=150);plt.close(fig)
    return directory


def contour_figure(style_id,spec):
    fig,axes=plt.subplots(2,1,figsize=(10,5.6),constrained_layout=True)
    for ax,case in zip(axes,spec["cases"]):
        data=np.load(RUN/"contours"/style_id/(case["case_id"]+".npz"))
        for name,label in (("baseline","基准"),("alpha_2","α=2"),("alpha_4","α=4"),("alpha_6","α=6")):
            values=data[name].astype(float);values[values<=1]=np.nan
            ax.plot(np.arange(len(values))*.01,values,label=label,alpha=.8,lw=1)
        ax.set(xlabel="秒",ylabel="F0 / Hz",title=case["target_singer"]+" · "+case["reference_song"])
        ax.legend(ncol=4,fontsize=8);ax.grid(alpha=.2)
    path=RUN/"figures"/(style_id+"_f0.png");fig.savefig(path,dpi=130);plt.close(fig)
    return path


class Media:
    def __init__(self):
        self.data={};self.records=[];self.meter=pyln.Meter(44100)

    def group(self,group_id,clips):
        # A scalar gain on each clip aligns listening loudness; no EQ or noise is added.
        waves=[];metadata=[]
        for label,path,seconds in clips:
            path=Path(path)
            duration=min(seconds,sf.info(path).duration) if seconds else sf.info(path).duration
            wave=read_excerpt(path,0,duration).numpy().astype(np.float64)
            loudness=self.meter.integrated_loudness(wave)
            gain=10**((-23-loudness)/20)
            waves.append(wave*gain);metadata.append((label,path,gain,loudness))
        common=min(1,0.95/max(np.max(np.abs(w)) for w in waves))
        players=[]
        for index,(wave,(label,path,gain,loudness)) in enumerate(zip(waves,metadata)):
            preview=wave*common;dest=RUN/"preview_audio"/group_id/f"{index}.wav"
            dest.parent.mkdir(parents=True,exist_ok=True);sf.write(dest,preview,44100,subtype="PCM_16")
            key=sha256(dest)
            self.data[key]="data:audio/wav;base64,"+base64.b64encode(dest.read_bytes()).decode()
            players.append('<div class="card"><b>'+html.escape(label)+'</b><audio controls preload="none" data-media="'+key+'"></audio><small class="media-status"></small></div>')
            self.records.append({"group":group_id,"label":label,"original_sha256":sha256(path),
                "preview":str(dest.relative_to(RUN)),"sha256":key,"gain_db":float(20*np.log10(gain*common)),
                "original_lufs":loudness,"preview_lufs":self.meter.integrated_loudness(preview),
                "peak":float(np.max(np.abs(preview)))})
        return '<div class="grid">'+''.join(players)+'</div>'


def build_report():
    manifest=json.loads((RUN/"manifest.json").read_text())
    spec=json.loads((RUN/"spec.json").read_text())
    summary=json.loads((RUN/"summary.json").read_text())
    assert summary["completed"]==summary["planned"]==96
    bank=torch.load(RUN/"style_bank.pt",map_location="cpu",weights_only=True)
    support={}
    for family,definition in manifest["families"].items():
        per_label={value:{manifest["clips"][i]["singer"] for i in ids} for value,ids in definition["pools"].items()}
        common=set.intersection(*per_label.values()) if definition["kind"]=="within_singer_unpaired" else set.union(*per_label.values())
        support[family]={"direction_singers":sorted(common),"per_label_pool_singers":{k:sorted(v) for k,v in per_label.items()}}
    save_json(RUN/"direction_support.json",support)
    font();directory=overview_figures(manifest,bank,summary)
    media=Media();groups={(r["style_id"],r["alpha"]):r for r in summary["groups"]}
    extraction_clips=sum(c["used_for_extraction"] for c in manifest["clips"].values())
    body=['<h1>GTSinger 全风格候选向量与试听</h1>',
        '<p class="lead">6 种演唱技巧 + 10 个全局标签，共 16 个候选方向。</p>',
        f'<p>沿用前轮的小子集方法：使用 {len(manifest["clips"])} 条可用录音，其中 {extraction_clips} 条参与提取；其余用于真实风格试听参考。六种技巧各 18 对，来自两位中文歌手。流行/美声对照另外使用两位德语歌手。原始音频按 SHA256 核验，未下载整库。</p>',
        '<p>所有方向均由冻结的 192 维 CAMPPlus 编码器提取。技巧方向为同歌手、同歌词的 <code>E(技巧) − E(自然)</code>，先按歌曲、再按歌手平均。情绪、速度、音区按同一歌手的类别中心与均衡中心之差提取；流行与美声是跨歌手类别差。</p>',
        '<p class="notice"><b>比较条件：</b>试听固定源 F0、自然参考提示、输出长度和随机种子，关闭自动八度移调，使用 30 步、CFG 0.7。这里检验的是向量注入；速度/音区标签不会直接触发变速或移调，颤音/滑音也未加入专门的 F0 编辑。</p>',
        '<p class="notice"><b>全局标签的限制：</b>情绪等样例来自不同歌曲；流行与美声在全量标注中对应不同歌手，因此其差向量含歌手及语言差异。快乐/悲伤等双类别相对同一均衡中心定义，方向互为相反。本次音区子集中，训练歌曲同时覆盖低/中/高标签的只有 ZH-Alto-1，三个音区方向均由该歌手估计。</p>',
        '<p>全量标注中存在 48 条非规范情绪值（hapsadpy / hsadappy），未用于情绪类筛选；两条缺失的德语音频引用已剔除。详细路径保存在 <code>manifest.json</code>。人工风格评分尚未填写；F0 和嵌入指标用于辅助检查。</p>',
        '<p>数据标签与组织方式见 <a href="https://github.com/AaronZ345/GTSinger/blob/main/docs/data-format.md">GTSinger 官方说明</a>；全局标签定义见<a href="https://openreview.net/pdf?id=z64azPC6Nl">原论文附录 A.3</a>。</p>',
        '<h2>方向与生成响应</h2>',picture(directory/"direction_similarity.png"),picture(directory/"overview.png"),
        '<h2>逐风格试听</h2><p>点击风格展开音频，先听真实录音，再按 <b>α=0 → 2 → 4 → 6</b> 比较。每个方向使用原始范数，α 在不同风格间不代表相同的感知强度。试听统一响度，评分使用原始浮点 WAV。</p>']
    ratings=[]
    markdown=['# GTSinger 全风格向量实验','',f'16 个标签，{len(manifest["clips"])} 条子集录音，96 条转换输出。音频和图表内嵌于 `report.html`。','',
        '| 风格 | 数据比较 | 提取样例 | 方向范数 | α=6 F0 Acc@50 | α=6 嵌入相似度 |','|---|---|---:|---:|---:|---:|']
    for index,(style_id,style) in enumerate(manifest["styles"].items()):
        details=bank["details"][style_id]
        effective_count=details["target_clips"]
        actual_singers=details["singers"]
        if style["family"] in support and style["kind"]=="within_singer_unpaired":
            actual_singers=support[style["family"]]["direction_singers"]
            ids=manifest["families"][style["family"]]["pools"][style["value"]]
            effective_count=sum(manifest["clips"][i]["singer"] in actual_singers for i in ids)
        rows=[groups[style_id,alpha] for alpha in (2,4,6)]
        body.append('<details'+(' open' if index==0 else '')+'><summary>'+html.escape(style["label"])+' · '+KINDS[style["kind"]]+'</summary>')
        body.append(f'<p>方向范数 {details["direction_norm"]:.3f}；提取样例 {effective_count}'+(' 对' if style["kind"]=='paired' else ' 条该类别录音')+'。方向贡献歌手：'+html.escape('、'.join(actual_singers))+'。参考中心：'+html.escape(style["baseline"])+'。</p>')
        if style["family"]=="singing_method":body.append('<p class="notice">本项包含身份差异；请单独记录换人感，不将声线变化视为唱法转换成功。</p>')
        pos=manifest["clips"][style["example_positive"]];neg=manifest["clips"][style["example_negative"]]
        body.append(media.group(style_id+"/real",[("该风格真实录音 · "+pos["singer"],ROOT/pos["path"],8),
            ("自然/另一类别真实录音 · "+neg["singer"],ROOT/neg["path"],8)]))
        body.append('<table><tr><th>α</th><th>F0 Acc@50</th><th>音色嵌入相似度</th><th>高频平坦度变化</th></tr>')
        for row in rows:
            body.append(f'<tr><td>{row["alpha"]}</td><td>{row["relative_acc50"]:.2%}</td><td>{row["embedding_cosine_to_baseline"]:.3f}</td><td>{row["highband_flatness_change"]:+.4f}</td></tr>')
        body.append('</table>')
        for case in spec["cases"]:
            identifier=case["case_id"];common=RUN/"audio/common"/identifier
            clips=[("源歌声",common/"source.wav",None),("目标自然参考",common/"natural_reference.wav",None),
                   ("转换基准 · α=0",common/"baseline.wav",None)]
            clips.extend((f"{style['label']} · α={alpha}",RUN/"audio"/style_id/identifier/f"alpha_{alpha}.wav",None) for alpha in (2,4,6))
            body.append('<h3>'+html.escape(case["target_singer"])+" · "+html.escape(case["reference_song"])+'</h3><p>源歌词：'+html.escape(case["lyrics"])+'</p>')
            body.append(media.group(style_id+"/"+identifier,clips))
            for alpha in (2,4,6):ratings.append({"style_id":style_id,"case_id":identifier,"alpha":alpha,
                "style_strength_1_to_5":"","identity_similarity_1_to_5":"","quality_1_to_5":"","notes":""})
        body.append(picture(contour_figure(style_id,spec)));body.append('</details>')
        end=rows[-1]
        markdown.append(f'| {style["label"]} | {KINDS[style["kind"]]} | {effective_count} | {details["direction_norm"]:.3f} | {end["relative_acc50"]:.2%} | {end["embedding_cosine_to_baseline"]:.3f} |')
    body.append('<p>本报告的音频、图表已内嵌，展开所选风格后才加载播放器。下载的 GTSinger 数据与变换后音频按 <a href="https://huggingface.co/datasets/GTSinger/GTSinger/blob/main/dataset_license.md">CC BY-NC-SA 4.0</a> 使用。生成源片段来自 M4Singer。主模型为 YingMusic-SVC。</p>')
    css='body{max-width:1100px;margin:32px auto;padding:0 20px;font:16px/1.7 system-ui;background:#f7faf8;color:#19352f}h1,h2,summary{color:#126b59}.lead{font-size:20px}.notice{padding:12px;background:#fff3d9;border-left:4px solid #bb873c}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(270px,1fr));gap:12px;margin:16px 0}.card{background:white;border:1px solid #cfded7;border-radius:10px;padding:14px}audio{width:100%;display:block;margin-top:12px}img{width:100%;margin:16px 0}details{border:1px solid #bcd2c8;border-radius:10px;margin:18px 0;padding:16px}summary{cursor:pointer;font-weight:700;font-size:20px}table{width:100%;border-collapse:collapse;background:white}td,th{text-align:left;padding:8px;border-bottom:1px solid #cfded7}code{background:#e3ece5}'
    script='''<script>
const media=JSON.parse(document.getElementById('media').textContent);
function loadSection(section){
 for(const audio of section.querySelectorAll('audio')){
  if(section.open){
   if(!audio.src){audio.src=media[audio.dataset.media];audio.preload='metadata';}
  }else{audio.pause();audio.removeAttribute('src');audio.load();}
 }
}
for(const audio of document.querySelectorAll('audio')){
 const status=audio.parentElement.querySelector('.media-status');
 audio.addEventListener('loadedmetadata',()=>status.textContent='时长 '+audio.duration.toFixed(2)+' 秒');
 audio.addEventListener('error',()=>{if(audio.hasAttribute('src'))status.textContent='媒体加载失败，请使用浏览器打开本页';});
}
for(const section of document.querySelectorAll('details')){section.addEventListener('toggle',()=>loadSection(section));if(section.open)loadSection(section);}
</script>'''
    document='<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>GTSinger 全风格向量试听</title><style>'+css+'</style><body>'+''.join(body)+'<script id="media" type="application/json">'+json.dumps(media.data,separators=(',',':'))+'</script>'+script+'</body></html>'
    (RUN/"report.html").write_text(document)
    (RUN/"report.md").write_text('\n'.join(markdown)+'\n\n全局标签分组含歌曲差异；流行与美声还含身份与语言差异。固定源 F0/长度的向量实验不等同于直接变速、移调或新增颤音。\n')
    save_json(RUN/"preview_manifest.json",{"files":media.records})
    with (RUN/"listening_template.csv").open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(ratings[0]));w.writeheader();w.writerows(ratings)
    save_json(RUN/"report_meta.json",{"styles":16,"audio_players":len(media.records),"unique_audio":len(media.data),
        "figures":18,"html_bytes":(RUN/"report.html").stat().st_size,"human_ratings":"pending"})
    print(RUN/"report.html",flush=True)


if __name__=="__main__":build_report()
