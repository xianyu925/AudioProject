"""Extend the original audition with alpha=3,4,6, preserving its results."""
import argparse
import csv
import html
import importlib.util
import json
from pathlib import Path
import shutil

from style_utils import (ROOT, RUN as PARENT, CHECKPOINT, CONFIG, acoustic, extract,
    generate, inject, load_bundle, pitch, pitch_metrics, read_excerpt, save_json,
    sha256, speaker_embedding)
import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F

DEFAULT_RUN = PARENT.parent / "gtsinger_breathy_alpha_v1"
ALPHAS = (0, 1, 2, 3, 4, 6)
REUSED = {0: "baseline", 1: "normal", 2: "strong"}


def sibling_module(filename):
    path = Path(__file__).with_name(filename)
    spec = importlib.util.spec_from_file_location("style_vector_"+path.stem,path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def parent_records(case):
    path = PARENT / "records" / (case["case_id"]+".json")
    return {r["condition"]: r for r in json.loads(path.read_text())["records"]}


def prepare(run):
    parent_spec = json.loads((PARENT/"spec.json").read_text())
    for relative, expected in parent_spec["code_sha256"].items():
        if sha256(ROOT/relative) != expected:
            raise ValueError("Original generation code changed: " + relative)
    assert sha256(CHECKPOINT) == parent_spec["checkpoint_sha256"]
    assert sha256(CONFIG) == parent_spec["config_sha256"]
    assert sha256(PARENT/"style_vectors.pt") == parent_spec["vectors_sha256"]
    for relative, expected in parent_spec["input_sha256"].items():
        assert sha256(ROOT/relative) == expected, relative
    old_audio = {}
    for case in parent_spec["cases"]:
        old = parent_records(case)
        for alpha, name in REUSED.items():
            path = PARENT/"audio"/case["case_id"]/(name+".wav")
            assert sha256(path) == old[name]["sha256"]
        for path in (PARENT/"audio"/case["case_id"]).glob("*.wav"):
            old_audio[str(path.relative_to(PARENT))] = sha256(path)
    spec = {"version": 1, "parent": str(PARENT.relative_to(ROOT)),
        "parent_spec_sha256": sha256(PARENT/"spec.json"),
        "alphas": list(ALPHAS), "new_alphas": [3,4,6], "cases": parent_spec["cases"],
        "steps": parent_spec["steps"], "cfg": parent_spec["cfg"], "seed": parent_spec["seed"],
        "auto_octave": False, "pitch_shift_semitones": 0,
        "embedding_edit": parent_spec["embedding_edit"],
        "fixed_reference_prompt": True, "new_training": False,
        "parent_audio_sha256": old_audio, "parent_report_sha256": sha256(PARENT/"report.html"),
        "code_sha256": {str(Path(__file__).relative_to(ROOT)): sha256(__file__)},
        "helper_code_sha256": parent_spec["code_sha256"]}
    run.mkdir(parents=True, exist_ok=True)
    path = run/"spec.json"
    snapshot = run/"code"/Path(__file__).name
    if path.exists():
        previous=json.loads(path.read_text())
        settings=lambda item:{k:v for k,v in item.items() if k!="code_sha256"}
        if settings(previous)!=settings(spec):
            raise ValueError("Sweep settings changed; choose another --run directory")
        if previous["code_sha256"]!=spec["code_sha256"]:
            complete=all((run/"records"/(c["case_id"]+".json")).exists() for c in spec["cases"])
            if not complete:
                raise ValueError("Generation code changed during an incomplete run; choose another --run directory")
            # Completed generation keeps the exact source snapshot used at that time.
            assert sha256(snapshot)==next(iter(previous["code_sha256"].values()))
            spec=previous
    else:
        save_json(path, spec)
        snapshot.parent.mkdir(exist_ok=True)
        snapshot.write_bytes(Path(__file__).read_bytes())
    for case in spec["cases"]:
        target = run/"audio"/case["case_id"]
        target.mkdir(parents=True, exist_ok=True)
        for alpha, name in REUSED.items():
            shutil.copyfile(PARENT/"audio"/case["case_id"]/(name+".wav"), target/f"alpha_{alpha}.wav")
        for name in ("source", "natural_reference", "breathy_reference", "generated_breathy_reference"):
            shutil.copyfile(PARENT/"audio"/case["case_id"]/(name+".wav"), target/(name+".wav"))
    return spec


@torch.no_grad()
def run_case(case, bundle, vectors, spec, run, device):
    records_path = run/"records"/(case["case_id"]+".json")
    if records_path.exists():
        rows = json.loads(records_path.read_text())["records"]
        assert len(rows)==len(ALPHAS)
        for row in rows:
            assert sha256(run/"audio"/case["case_id"]/f"alpha_{row['alpha']}.wav") == row["sha256"]
        return
    source = extract(read_excerpt(ROOT/case["source"],0,case["source_seconds"]),bundle,device)
    reference = extract(read_excerpt(ROOT/case["natural_reference"],0,case["reference_seconds"]),bundle,device)
    original_f0 = source["f0"].clone()
    direction = vectors["direction"].reshape(1,-1).to(reference["style"])
    base_wave = torch.from_numpy(sf.read(run/"audio"/case["case_id"]/"alpha_0.wav",dtype="float32")[0]).to(device)
    baseline_pitch = pitch(base_wave,bundle)
    baseline_embedding = speaker_embedding(base_wave,bundle)
    base_acoustic = acoustic(base_wave.cpu().numpy())
    old = parent_records(case)
    seed = old["baseline"]["seed"]
    if not (run/"baseline_audit.json").exists():
        reproduced = generate(source,reference,inject(reference["style"],direction,0),bundle,device,seed,spec["steps"],spec["cfg"])
        assert reproduced.shape==base_wave.shape
        maximum = (reproduced-base_wave).abs().max().item()
        save_json(run/"baseline_audit.json",{"max_abs_error":maximum,"tolerance":1e-5,"passed":maximum<=1e-5,
            "case_id":case["case_id"],"device":str(device)})
        if maximum>1e-5:
            raise AssertionError(f"Original baseline reproduction failed: {maximum}")
    rows = []
    contours = {"baseline_f0":baseline_pitch}
    for alpha in ALPHAS:
        edited = inject(reference["style"],direction,alpha)
        angle = float(torch.rad2deg(torch.acos(F.cosine_similarity(edited,reference["style"]).clamp(-1,1))).item())
        if alpha in REUSED:
            row = dict(old[REUSED[alpha]])
            row.update(alpha=alpha,condition=f"alpha_{alpha}",reused=True,input_angle_degrees=angle)
            path = run/"audio"/case["case_id"]/f"alpha_{alpha}.wav"
            assert sha256(path)==row["sha256"]
        else:
            wave = generate(source,reference,edited,bundle,device,seed,spec["steps"],spec["cfg"])
            assert torch.equal(source["f0"],original_f0)
            observed = pitch(wave,bundle)
            relative = pitch_metrics(baseline_pitch,observed)
            absolute = pitch_metrics(source["f0"].cpu().numpy(),observed)
            vector = speaker_embedding(wave,bundle)
            stats = acoustic(wave.cpu().numpy())
            path = run/"audio"/case["case_id"]/f"alpha_{alpha}.wav"
            sf.write(path,wave.cpu().numpy(),44100,subtype="FLOAT")
            row = {"case_id":case["case_id"],"target_singer":case["target_singer"],"condition":f"alpha_{alpha}",
                "alpha":alpha,"reused":False,"duration_s":wave.numel()/44100,"requested_pitch_shift":0,
                "relative_acc50":relative["acc50"],"relative_mae_cent":relative["mae_cent"],
                "voiced_coverage":relative["voiced_coverage"],"source_acc50":absolute["acc50"],
                "median_pitch_change_cent":relative["median_bias_cent"],
                "embedding_cosine_to_baseline":F.cosine_similarity(vector,baseline_embedding).item(),
                "output_direction_projection":((vector-baseline_embedding)*direction).sum().item()/direction.square().sum().item(),
                "input_cosine_to_baseline":F.cosine_similarity(edited,reference["style"]).item(),
                "input_norm_ratio":edited.norm().item()/reference["style"].norm().item(),
                "input_angle_degrees":angle,**stats,**{k+"_change":stats[k]-base_acoustic[k] for k in stats},
                "seed":seed,"sha256":sha256(path),"perceived_breathy":"pending human listening"}
            contours[f"alpha_{alpha}_f0"] = observed
            print(f"{case['case_id']} α={alpha}: Acc@50={relative['acc50']:.3f}, cosine={row['embedding_cosine_to_baseline']:.3f}",flush=True)
        rows.append(row)
    np.savez_compressed(run/"contours"/(case["case_id"]+".npz"),**contours)
    save_json(records_path,{"records":rows})


def summarize(spec, run):
    rows=[]
    for case in spec["cases"]:
        path = run/"records"/(case["case_id"]+".json")
        if path.exists():
            rows.extend(json.loads(path.read_text())["records"])
    if rows:
        fields=list(rows[0])
        with (run/"per_condition.csv").open("w",newline="") as file:
            writer=csv.DictWriter(file,fieldnames=fields);writer.writeheader();writer.writerows(rows)
    groups=[]
    metrics=("relative_acc50","relative_mae_cent","embedding_cosine_to_baseline","highband_flatness_change",
             "spectral_slope_db_oct_change","output_direction_projection","input_angle_degrees")
    for alpha in ALPHAS:
        subset=[r for r in rows if r["alpha"]==alpha]
        if subset:
            groups.append({"alpha":alpha,"cases":len(subset),**{k:float(np.mean([r[k] for r in subset])) for k in metrics}})
    summary={"completed_conditions":len(rows),"planned_conditions":len(spec["cases"])*len(ALPHAS),
        "new_audio":sum(not r["reused"] for r in rows),"groups":groups}
    save_json(run/"summary.json",summary)
    return rows,summary


def make_report(run,spec,rows,summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    original_report=sibling_module("make_report.py")
    original_report.RUN=run
    available={f.name for f in font_manager.fontManager.ttflist}
    for name in ("Noto Sans CJK SC","Noto Sans CJK JP","WenQuanYi Micro Hei","DejaVu Sans"):
        if name in available:
            plt.rcParams["font.family"]=name;break
    plt.rcParams["axes.unicode_minus"]=False
    directory=run/"figures";directory.mkdir(exist_ok=True)
    graphs=[]
    for filename,pairs,title in [
        ("acoustic_response",[("highband_flatness_change","高频谱平坦度变化"),("spectral_slope_db_oct_change","谱倾斜变化（dB / 八度）")],"声学响应"),
        ("stability",[("relative_acc50","相对基准的 F0 Acc@50"),("embedding_cosine_to_baseline","与基准的 CAMPPlus 相似度")],"音高与音色变化")]:
        fig,axes=plt.subplots(1,2,figsize=(10,4.3),constrained_layout=True)
        for ax,(metric,label) in zip(axes,pairs):
            for case in spec["cases"]:
                subset=sorted([r for r in rows if r["case_id"]==case["case_id"]],key=lambda r:r["alpha"])
                ax.plot([r["alpha"] for r in subset],[r[metric] for r in subset],marker="o",label=case["target_singer"]+" · "+case["reference_song"])
            ax.set(xlabel="α",ylabel=label,xticks=ALPHAS);ax.grid(alpha=.2)
        axes[0].legend(fontsize=7);fig.suptitle(title)
        path=directory/(filename+".png");fig.savefig(path,dpi=160);plt.close(fig);graphs.append(path)
    body=['<h1>增大 α：气声候选方向试听</h1>',
        '<p>新增 α = 3、4、6，与原 α = 0、1、2 对比。使用相同源音频、参考、候选方向、随机种子、30 步和 CFG 0.7。自动八度移调关闭，自然参考的梅尔提示固定。</p>',
        '<p>每组先按 <b>α=0 → 2 → 4 → 6</b> 试听，再与真实气声参考比较。α 放大的是 CAMPPlus 差向量，保留原向量范数；它不是气声程度的物理单位。注意同时判断气声感、换人感和失真。</p>',
        '<p>α=0、1、2 复用原始浮点结果；本轮新增 12 条生成音频。所有试听音频以 −23 LUFS 为目标做标量增益对齐，随后施加组内共同防削波增益。原始结果保留在上一轮目录。</p>',
        '<h2>平均指标（4 组）</h2><table><tr><th>α</th><th>F0 Acc@50</th><th>F0 MAE / cent</th><th>音色嵌入相似度</th><th>高频平坦度变化</th></tr>']
    for group in summary["groups"]:
        body.append(f'<tr><td>{group["alpha"]}</td><td>{group["relative_acc50"]:.2%}</td><td>{group["relative_mae_cent"]:.2f}</td><td>{group["embedding_cosine_to_baseline"]:.3f}</td><td>{group["highband_flatness_change"]:+.4f}</td></tr>')
    body.append('</table><p>高频平坦度是声学描述，气声听感由试听判断；音色相似度使用 CAMPPlus，与提取方向的编码器相同。</p>')
    body.extend(original_report.image(path) for path in graphs)
    previews=[]
    for index,case in enumerate(spec["cases"],1):
        players,preview=original_report.previews(case["case_id"]);previews.extend(preview)
        body.append(f'<section><h2>{index}. {html.escape(case["target_singer"])} · {html.escape(case["reference_song"])}</h2><p>源歌词：{html.escape(case["lyrics"])}</p><div class="grid">')
        for name,label in [("source","源歌声"),("natural_reference","自然参考"),("breathy_reference","真实气声参考"),("generated_breathy_reference","气声参考转换（上一轮）")]:
            body.append('<div class="card"><b>'+label+'</b>'+players[name]+'</div>')
        body.append('</div><div class="grid">')
        for alpha in ALPHAS:
            body.append(f'<div class="card"><b>α = {alpha}'+(' · 基准' if alpha==0 else '')+'</b>'+players[f'alpha_{alpha}']+'</div>')
        body.append('</div></section>')
    body.append('<p>数据来源：<a href="https://huggingface.co/datasets/GTSinger/GTSinger">GTSinger</a> 与 M4Singer。GTSinger 采用 CC BY-NC-SA 4.0。音频包含裁剪、SVC 转换和试听响度调整。</p>')
    css='body{max-width:1100px;margin:32px auto;padding:0 20px;font:16px/1.7 system-ui;background:#f7faf8;color:#19352f}h1,h2{color:#126b59}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:12px;margin:16px 0}.card{background:white;border:1px solid #cfded7;border-radius:10px;padding:14px}audio{display:block;width:100%;margin-top:12px}img{width:100%;margin:20px 0}section{margin-top:30px;border-top:2px solid #bfd5ca}table{width:100%;border-collapse:collapse;background:white}td,th{text-align:left;padding:8px;border-bottom:1px solid #cfded7}'
    script="""<script>for(const audio of document.querySelectorAll('audio')){const s=document.createElement('small');audio.after(s);const ready=()=>s.textContent=Number.isFinite(audio.duration)?'时长 '+audio.duration.toFixed(2)+' 秒':'';audio.addEventListener('loadedmetadata',ready);audio.addEventListener('error',()=>s.textContent='媒体加载失败，请使用浏览器打开本页');if(audio.readyState>=1)ready();}</script>"""
    (run/"report.html").write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>气声 α 强度试听</title><style>'+css+'</style><body>'+''.join(body)+script+'</body></html>')
    save_json(run/"preview_manifest.json",{"files":previews})


def audit(run,spec,rows):
    MediaParser=sibling_module("check_experiment.py").MediaParser
    import base64,io
    parser=MediaParser();parser.feed((run/"report.html").read_text())
    assert len(parser.audio)==40 and len(parser.images)==2
    for source in parser.audio:
        assert source.startswith('data:audio/wav;base64,')
        info=sf.info(io.BytesIO(base64.b64decode(source.split(',',1)[1])))
        assert info.samplerate==44100 and info.channels==1 and info.subtype=='PCM_16' and info.duration>1
    for relative,expected in spec["parent_audio_sha256"].items():
        assert sha256(PARENT/relative)==expected
    assert sha256(PARENT/"report.html")==spec["parent_report_sha256"]
    for row in rows:
        assert abs(row["input_norm_ratio"]-1)<1e-5
        audio=run/"audio"/row["case_id"]/f"alpha_{row['alpha']}.wav"
        assert sha256(audio)==row["sha256"]
        wave,sr=sf.read(audio);assert sr==44100 and np.isfinite(wave).all()
    assert json.loads((run/"baseline_audit.json").read_text())["passed"]
    assert sha256(run/"code"/Path(__file__).name)==next(iter(spec["code_sha256"].values()))
    save_json(run/"audit.json",{"passed":True,"conditions":len(rows),"new_audio":12,
        "embedded_audio_players":len(parser.audio),"embedded_figures":len(parser.images),
        "original_audio_and_report_unchanged":True,"decoded_audio_format":"44.1 kHz mono PCM16 WAV",
        "generation_snapshot_verified":True,"report_code_sha256":sha256(__file__),
        "human_style_ratings":"pending"})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device',default='cuda:5')
    parser.add_argument('--run',type=Path,default=DEFAULT_RUN)
    parser.add_argument('--limit',type=int)
    args=parser.parse_args();torch.set_num_threads(3)
    spec=prepare(args.run)
    for name in ('records','contours'):
        (args.run/name).mkdir(exist_ok=True)
    vectors=torch.load(PARENT/'style_vectors.pt',map_location='cpu',weights_only=True)
    cases=spec['cases'][:args.limit] if args.limit else spec['cases']
    pending=[c for c in cases if not (args.run/'records'/(c['case_id']+'.json')).exists()]
    if pending:
        device=torch.device(args.device);bundle=load_bundle(device)
        for case in pending:
            run_case(case,bundle,vectors,spec,args.run,device)
    rows,summary=summarize(spec,args.run)
    if summary['completed_conditions']==summary['planned_conditions']:
        make_report(args.run,spec,rows,summary);audit(args.run,spec,rows)
        print('试听报告：',args.run/'report.html',flush=True)
    else:
        print(f"已完成 {summary['completed_conditions']}/{summary['planned_conditions']} 条",flush=True)


if __name__=='__main__':
    main()
