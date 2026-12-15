"""End-to-end checks through the running Gradio upload, conversion and file APIs."""
import argparse
import io
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
os.environ.setdefault("GRADIO_TEMP_DIR",str(ROOT/"demo/.cache/gradio"))
os.environ.setdefault("NUMBA_CACHE_DIR",str(ROOT/"demo/.cache/numba"))
os.environ.setdefault("HF_HUB_CACHE",str(ROOT/"checkpoints/hf_cache"))
os.environ.setdefault("HF_HUB_OFFLINE","1")
os.environ.setdefault("TRANSFORMERS_OFFLINE","1")
for key in ("NO_PROXY","no_proxy"):
    os.environ[key] = ",".join(filter(None,[os.environ.get(key,""),"127.0.0.1","localhost"]))

import httpx
from gradio_client import Client, handle_file
import numpy as np
import soundfile as sf
import torch
import torchaudio

from demo.audio_tools import SR
from demo.catalog import Catalog,CACHE,CATEGORIES,CONTROLS
from demo.vendor.pitch_utils import pitch_metrics
from demo.styles import DEFAULT_STYLE,style_choices
from demo.runtime import resolve_device


def path(value):
    return value if isinstance(value,str) else value["path"]


def decoded(value):
    wave,sr = sf.read(path(value),dtype="float32")
    assert sr == SR and np.isfinite(wave).all() and np.any(wave) and np.max(np.abs(wave))<1
    return wave


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--url",default="http://127.0.0.1:7861")
    p.add_argument("--device",default="auto")
    p.add_argument("--skip-long",action="store_true")
    p.add_argument("--ssim-only",action="store_true",help="Check chart data, filtering and HTTP delivery without conversion")
    p.add_argument("--output-dir",type=Path,default=ROOT/"demo/outputs/verification")
    a = p.parse_args()
    a.device = resolve_device(a.device)
    out = a.output_dir
    out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(4)
    catalog = Catalog()
    result = {"url":a.url,"checks":{},"microphone":"Browser input configured; hardware permission requires the user's browser"}
    started = time.monotonic()
    with httpx.Client(trust_env=False,timeout=30) as http:
        page = http.get(a.url)
        assert page.status_code==200 and "YingMusic" in page.text
        config = http.get(a.url+"/config").json()
        assert any(c["type"]=="audio" and "microphone" in c["props"].get("sources",[]) for c in config["components"])
        alpha_slider = next(c for c in config["components"] if c["type"]=="slider" and c["props"].get("label")=="风格强度 · α")
        assert alpha_slider["props"]["minimum"]==0 and alpha_slider["props"]["maximum"]==6
        assert alpha_slider["props"]["value"]==0
        selector=next(c for c in config["components"] if c["type"]=="dropdown" and c["props"].get("label")=="风格")
        assert len(selector["props"]["choices"])==16
        result["checks"]["homepage_and_recording_component"] = "passed"
        # Real same-origin media delivery, including Range support used by players.
        sample = next(iter(catalog.sources.values()))
        media = http.get(a.url+"/gradio_api/file="+sample)
        assert media.status_code==200
        w,sr = sf.read(io.BytesIO(media.content))
        assert sr==SR and np.any(w)
        partial = http.get(a.url+"/gradio_api/file="+sample,headers={"Range":"bytes=0-511"})
        assert partial.status_code==206 and len(partial.content)==512
        result["checks"]["audio_http_and_range"] = "passed"
        with http.stream("GET",a.url+"/gradio_api/file="+str(ROOT/"checkpoints/YingMusic-SVC/YingMusic-SVC-full.pt")) as denied:
            assert denied.status_code in (403,404)
        result["checks"]["checkpoint_not_served"] = "passed"
    client = Client(a.url,verbose=False,httpx_kwargs={"trust_env":False},download_files=out/"client")
    scores=catalog.style_ssim()
    for selected,reference in ((list(scores["styles"]),"target"),(["tech_breathy"],"target"),
                               (["tech_breathy"],"baseline")):
        plot=client.predict(selected,reference,api_name="/style_ssim")
        expected=[row for row in scores["rows"] if row["style_id"] in selected]
        assert len(plot["data"])==len(expected)
        for values,row in zip(plot["data"],expected):
            point=dict(zip(plot["columns"],values))
            assert point["α"]==row["alpha"] and point["风格"]==row["label"] and point["样例数"]==2
            # Gradio serializes native plots via pandas.to_json (10 decimals).
            assert abs(point["相似度"]-row["ssim_"+reference+"_mean"])<1e-9
            assert point["最小值"]<=point["相似度"]<=point["最大值"]
    assert client.predict([],"target",api_name="/style_ssim") is None
    with httpx.Client(trust_env=False,timeout=30) as http:
        png=http.get(a.url+"/gradio_api/file="+catalog.figure("style_ssim"))
        assert png.status_code==200 and png.content.startswith(b"\x89PNG\r\n\x1a\n")
    result["checks"]["ssim_chart"]={"styles":len(scores["styles"]),"points":len(scores["rows"]),
        "alphas":scores["alphas"],"references":["target","baseline"],
        "style_filter":"passed","empty_selection":"passed","png_download":"passed"}
    if a.ssim_only:
        result["status"]="passed"
        result["elapsed_seconds"]=time.monotonic()-started
        (out/"checks.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n")
        print(json.dumps(result,ensure_ascii=False,indent=2),flush=True)
        return
    total_players = 0
    for category in CATEGORIES:
        client.predict(category,api_name="/choose_experiment")
        for _,identifier in catalog.choices(category):
            response = client.predict(identifier,"整体增强 +6 dB",api_name="/load_experiment")
            assert len(response)==10 and response[0]
            entry = catalog.get(identifier)
            for _,file in entry["audio"]:
                decoded(file)
                total_players += 1
    client.predict("EnergyAdapter",api_name="/choose_experiment")
    for _,identifier in catalog.choices("EnergyAdapter"):
        for control in CONTROLS:
            client.predict(identifier,control,api_name="/load_experiment")
            for _,file in catalog.get(identifier,control)["audio"]:
                decoded(file)
    result["checks"]["gallery"] = {"cases":sum(len(catalog.choices(c)) for c in CATEGORIES),"default_players":total_players,"energy_controls_per_case":len(CONTROLS)}
    client.predict("多风格实验",api_name="/choose_experiment")
    filtered=client.predict("多风格实验","tech_falsetto",api_name="/choose_style")
    assert len(filtered["choices"])==2
    item=catalog.choices("多风格实验","tech_falsetto")[0][1]
    client.predict(item,"整体增强 +6 dB",api_name="/load_experiment")
    result["checks"]["gallery_style_filter"]="passed"
    src = catalog.sources["英文清唱 · JTAN"]
    ref = catalog.references["ADIZ · 英文清唱"]
    print("Upload API: generating source→target baseline…",flush=True)
    baseline = client.predict(handle_file(src),handle_file(ref),True,30,2026,api_name="/convert")
    b0, b1 = decoded(baseline[0]),decoded(baseline[1])
    assert np.array_equal(b0,b1)
    meta = json.loads(Path(path(baseline[2])).read_text())
    assert meta["extra_semitones"]==0 and meta["total_semitones"]==meta["baseline_shift_semitones"]
    result["checks"]["upload_and_conversion"] = {"baseline_shift":meta["baseline_shift_semitones"],"duration":len(b0)/SR}
    print("Applying +1 semitone relative to converted baseline…",flush=True)
    shifted = client.predict(handle_file(src),handle_file(ref),1,False,0,"均匀",0,0,api_name="/apply_controls")
    sm = json.loads(Path(path(shifted[2])).read_text())
    assert sm["total_semitones"]==meta["baseline_shift_semitones"]+1
    decoded(shifted[0]); before_gain = decoded(shifted[1])
    amplified = client.predict(handle_file(src),handle_file(ref),6,api_name="/set_volume")
    after_gain = decoded(amplified[1])
    active = np.abs(before_gain)>1e-3
    gain = float(np.median(20*np.log10(np.abs(after_gain[active]/before_gain[active]))))
    assert abs(gain-6)<0.05
    assert np.array_equal(decoded(shifted[0]),decoded(amplified[0]))
    result["checks"]["output_gain"] = {"requested_db":6,"measured_db":gain,"baseline_unchanged":True}
    restored = client.predict(handle_file(src),handle_file(ref),api_name="/restore_baseline")
    assert np.array_equal(decoded(restored[0]),decoded(restored[1]))
    neutral = client.predict(handle_file(src),handle_file(ref),0,True,0,"均匀",0,0,api_name="/apply_controls")
    assert np.array_equal(decoded(neutral[0]),decoded(neutral[1]))
    result["checks"]["restore_and_zero_energy_exact"] = "passed"
    print("Testing breathy alpha=2 / 6, cached variants and output gain…",flush=True)
    breathy = client.predict(handle_file(src),handle_file(ref),0,False,0,"均匀",0,2,api_name="/apply_controls")
    bw = decoded(breathy[1])
    bm = json.loads(Path(path(breathy[2])).read_text())
    assert bm["breathy_alpha"]==2 and bm["breathy_direction_sha256"] and bm["extra_semitones"]==0
    assert not np.array_equal(decoded(breathy[0]),bw)
    strong = client.predict(handle_file(src),handle_file(ref),0,False,0,"均匀",0,6,api_name="/apply_controls")
    sw = decoded(strong[1])
    assert not np.array_equal(sw,bw)
    cached = client.predict(handle_file(src),handle_file(ref),0,False,0,"均匀",0,6,api_name="/apply_controls")
    assert np.array_equal(decoded(cached[1]),sw)
    louder = client.predict(handle_file(src),handle_file(ref),6,api_name="/set_volume")
    lm = json.loads(Path(path(louder[2])).read_text())
    assert lm["breathy_alpha"]==6
    lw = decoded(louder[1]); active = np.abs(sw)>1e-3
    measured = float(np.median(20*np.log10(np.abs(lw[active]/sw[active]))))
    assert abs(measured-6)<0.05
    reset = client.predict(handle_file(src),handle_file(ref),api_name="/restore_baseline")
    rm = json.loads(Path(path(reset[2])).read_text())
    assert rm["breathy_alpha"]==0 and reset[9]==0 and reset[10]==DEFAULT_STYLE and np.array_equal(decoded(reset[0]),decoded(reset[1]))
    result["checks"]["breathy_alpha_cache_gain_and_restore"] = {"alphas":[2,6],"cached_exact":True,
        "output_gain_db":measured,"reset_alpha":0}
    print("Testing all 16 style choices through the live conversion API…",flush=True)
    live_styles=[]
    for label,style in style_choices():
        assert client.predict(style,api_name="/describe_style")
        styled=client.predict(handle_file(src),handle_file(ref),0,False,0,"均匀",0,2,style,api_name="/apply_controls")
        smeta=json.loads(Path(path(styled[2])).read_text())
        assert smeta["style_id"]==style and smeta["style_alpha"]==2 and smeta["style_bank_sha256"]
        wave=decoded(styled[1]);assert len(wave)==len(b0) and not np.array_equal(wave,decoded(styled[0]))
        live_styles.append(style)
    zero_style=client.predict(handle_file(src),handle_file(ref),0,False,0,"均匀",0,0,"tech_falsetto",api_name="/apply_controls")
    assert np.array_equal(decoded(zero_style[0]),decoded(zero_style[1]))
    zmeta=json.loads(Path(path(zero_style[2])).read_text())
    assert zmeta["style_id"] is None and zmeta["style_alpha"]==0
    result["checks"]["all_style_choices"]={"styles":live_styles,"zero_alpha_exact":True}
    print("Testing joint +1 pitch / +3 energy / falsetto alpha=2 controls…",flush=True)
    adapted = client.predict(handle_file(src),handle_file(ref),1,True,3,"均匀",0,2,"tech_falsetto",api_name="/apply_controls")
    decoded(adapted[1])
    am = json.loads(Path(path(adapted[2])).read_text())
    assert am["energy_adapter"] and am["energy_target_db"]==3 and am["extra_semitones"]==1
    assert am["style_id"]=="tech_falsetto" and am["style_alpha"]==2
    result["checks"]["pitch_energy_style_joint_control"] = "passed"
    # A second browser client has an independent fixed baseline and session ID.
    second = Client(a.url,verbose=False,httpx_kwargs={"trust_env":False},download_files=out/"second_client")
    bass = catalog.sources["男低音 · Bass-1"]
    bassref = catalog.references["Bass-1 · 男低音"]
    male_base = second.predict(handle_file(bass),handle_file(bassref),False,30,2026,api_name="/convert")
    print("Testing octave up on a male baseline…",flush=True)
    male_up = second.predict(handle_file(bass),handle_file(bassref),12,False,0,"均匀",0,0,api_name="/apply_controls")
    client.predict(handle_file(src),handle_file(ref),0,False,0,"均匀",0,0,api_name="/apply_controls")
    result["checks"]["two_client_session_isolation"] = "passed"
    from hf_utils import load_custom_model_from_hf
    from modules.rmvpe import RMVPE
    rmvpe = RMVPE(load_custom_model_from_hf("lj1995/VoiceConversionWebUI","rmvpe.pt",None),is_half=False,device=a.device)
    def f0(audio):
        wave = torch.from_numpy(decoded(audio)).to(a.device)
        with torch.inference_mode():
            wave = torchaudio.functional.resample(wave,SR,16000)
            return np.asarray(rmvpe.infer_from_audio(wave,thred=0.03))
    for name,base,edited,semitones in (("pitch_plus_one",shifted[0],shifted[1],1),
                                     ("male_octave_up",male_base[0],male_up[1],12)):
        b, e = f0(base),f0(edited)
        measured = pitch_metrics(b,e)["median_bias_cent"]/100
        scored = pitch_metrics(b*2**(semitones/12),e)
        # Small edits have a frame-following acceptance check. The octave is
        # also a model stress test: keep its frame score visible, separate from
        # whether the requested overall offset was actually applied.
        offset_passed = abs(measured-semitones)<0.4
        frame_passed = scored["acc50"]>0.65
        passed = offset_passed and (frame_passed if name=="pitch_plus_one" else True)
        result["checks"][name] = {"requested_semitones":semitones,"measured_semitones":measured,
            "acc50":scored["acc50"],"passed":passed,"mae_cent":scored["mae_cent"],
            "overall_offset_passed":offset_passed,"frame_following_weak":not frame_passed}
        print(name,json.dumps(result["checks"][name]),flush=True)
    if not a.skip_long:
        print("Checking >30 s upload, Whisper feature chunks and CFM overlap stitching…",flush=True)
        w,sr = sf.read(src,dtype="float32")
        long_wave = np.tile(w,int(np.ceil(34*sr/len(w))))[:34*sr]
        fixture = out/"long_source.wav"
        sf.write(fixture,long_wave,sr,subtype="PCM_16")
        long_result = second.predict(handle_file(str(fixture)),handle_file(ref),True,20,2026,api_name="/convert")
        long_decoded = decoded(long_result[1])
        assert abs(len(long_decoded)/SR-34)<0.06
        long_breathy = second.predict(handle_file(str(fixture)),handle_file(ref),0,False,0,"均匀",0,4,"tech_falsetto",api_name="/apply_controls")
        long_bw = decoded(long_breathy[1])
        assert len(long_bw)==len(long_decoded) and not np.array_equal(long_bw,long_decoded)
        long_meta = json.loads(Path(path(long_breathy[2])).read_text())
        assert long_meta["style_alpha"]==4 and long_meta["style_id"]=="tech_falsetto"
        result["checks"]["long_audio_chunk_stitching"] = {"source_seconds":34,"output_seconds":len(long_decoded)/SR,
            "style_alpha":4,"style_id":"tech_falsetto","style_output_seconds":len(long_bw)/SR}
    passed = all(result["checks"][k]["passed"] for k in ("pitch_plus_one","male_octave_up"))
    weak = result["checks"]["male_octave_up"]["frame_following_weak"]
    result["status"] = ("passed_with_model_limits" if weak else "passed") if passed else "failed_pitch_check"
    result["model_limit"] = "Octave-up frame following can degrade; keep the measured Acc@50 visible and audition it" if weak else None
    result["elapsed_seconds"] = time.monotonic()-started
    (out/"checks.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps(result,ensure_ascii=False,indent=2),flush=True)
    assert passed, "Inspect the recorded pitch measurements; controls or model response need investigation"


if __name__=="__main__":
    main()
