"""Curate existing experiments into small, browser-playable listening groups."""
import csv
import json
import logging
from pathlib import Path
import shutil

import numpy as np
import soundfile as sf

from demo.audio_tools import SR, read_audio, write_pcm

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT/"demo/.cache/catalog"
ASSETS = ROOT/"demo/assets"
ENERGY = ROOT/"experiments/energy_adapter/outputs/m4_energy_v1"
PITCH = ROOT/"experiments/pitch_shift/outputs/nus20_v1"
OCTAVE = ROOT/"experiments/octave_style/outputs/male_octave_v1"
FOLLOW = ROOT/"experiments/pitch_following/outputs/nus48e_full"
BREATHY = ROOT/"experiments/style_vector/outputs/gtsinger_breathy_alpha_v1"
STYLE_RUN = ROOT/"experiments/style_bank/outputs/gtsinger_styles_v1"
CONVERSION = FOLLOW/"conversion/seed_2026"
CATEGORIES = ["音高跟随与歌词", "EnergyAdapter", "小幅移调", "男声升八度", "气声风格", "多风格实验"]
CONTROLS = {"整体变轻 −6 dB":"quieter", "整体增强 +6 dB":"louder", "由轻到强":"crescendo", "增强起伏":"contrast"}


def bundled_presets(catalog, root=ROOT, cache=CACHE):
    """Resolve continuous clips from shipped files without any model or network."""
    paths = {}
    clips = catalog.items.get("JTAN_07_to_ADIZ", {}).get("audio")
    if clips:
        paths["JTAN"] = Path(clips[0][1])
    vocals = root / "docs/pitch-following/audio/wav"
    for key, src, start, stop in (
        ("christmas", root / "accom_separation/samples/raw/All I Want For Christmas Is You01.MP3", 0, None),
        ("MPUR", vocals / "MPUR_02_source.wav", 3, 36),
        ("KENN", vocals / "KENN_12_source.wav", 2, 53),
    ):
        if not src.is_file():
            continue
        dest = cache / "long" / f"{key}.wav"
        try:
            if not dest.exists() or dest.stat().st_mtime_ns < src.stat().st_mtime_ns:
                with sf.SoundFile(src) as f:
                    sr = f.samplerate
                    f.seek(start * sr)
                    wave = f.read(-1 if stop is None else (stop-start)*sr, dtype="float32")
                if stop:
                    if len(wave) < (stop-start)*sr:
                        continue
                    if wave.ndim == 2:
                        wave = wave.mean(axis=1)
                    ramp = np.linspace(0, 1, sr//100)
                    wave[:len(ramp)] *= ramp
                    wave[-len(ramp):] *= ramp[::-1]
                wave /= max(1, np.max(np.abs(wave)) / .97)
                dest.parent.mkdir(parents=True, exist_ok=True)
                sf.write(dest, wave, sr, subtype="PCM_24")
            paths[key] = dest
        except (OSError, RuntimeError, ValueError) as exc:
            logging.getLogger(__name__).warning("跳过示例 %s: %s", key, exc)
    return paths


def load(path):
    return json.loads(Path(path).read_text())


def csv_rows(path):
    with Path(path).open() as f:
        return list(csv.DictReader(f))


def resolve(path):
    path = Path(path)
    return path if path.is_absolute() else ROOT/path


def listening_group(key, clips):
    """Shared gain preserves relative amplitude, and no browser normalizer runs."""
    dest = CACHE/key
    paths = [str(dest/f"{i}.wav") for i in range(len(clips))]
    stamp = [{"label":label,"file":str(resolve(path)),"bytes":resolve(path).stat().st_size,
        "mtime_ns":resolve(path).stat().st_mtime_ns,"start":start,"seconds":seconds}
        for label,path,start,seconds in clips]
    manifest = dest/"manifest.json"
    if manifest.is_file() and load(manifest).get("inputs") == stamp and all(Path(p).is_file() for p in paths):
        return [(c[0],p) for c,p in zip(clips,paths)]
    waves = [read_audio(resolve(path),start=start,seconds=seconds) for _,path,start,seconds in clips]
    scale = min(1.0,0.95/max(float(np.max(np.abs(w))) for w in waves))
    for path,wave in zip(paths,waves):
        write_pcm(path,wave*scale)
    manifest.write_text(json.dumps({"inputs":stamp,"shared_gain":scale,"files":paths},ensure_ascii=False,indent=2))
    return [(c[0],p) for c,p in zip(clips,paths)]


def image(path):
    path = Path(path)
    if not path.is_file():
        return None
    out = CACHE/"figures"/path.relative_to(ROOT)
    out.parent.mkdir(parents=True,exist_ok=True)
    if not out.exists() or out.stat().st_mtime_ns != path.stat().st_mtime_ns:
        shutil.copy2(path,out)
    return str(out)


def active_start(path, seconds=18):
    """Choose by source activity only; conversion score never selects the window."""
    wave,sr = sf.read(path,dtype="float32",always_2d=True)
    wave = wave.mean(1)
    powers = np.array([np.mean(x*x) for x in np.array_split(wave,max(1,int(len(wave)/sr*2)))])
    width = min(len(powers),int(seconds*2))
    activity = powers > max(float(powers.max())*1e-3,1e-8)
    score = np.convolve(activity,np.ones(width),"valid")
    return float(np.argmax(score))*0.5


class Catalog:
    def __init__(self, prefer_bundled=True):
        self.items = {}
        self.sources = {}
        self.references = {}
        self._overview = None
        self._figures = {}
        self._style_ssim = None
        if prefer_bundled and (ASSETS/"catalog.json").is_file():
            self._load_bundle()
            return
        CACHE.mkdir(parents=True,exist_ok=True)
        self._build()
        self._figures = {"energy_response":image(ENERGY/"report_assets_disjoint/response.png"),
            "energy_error":image(ENERGY/"report_assets_disjoint/energy_error.png"),
            "pitch_response":image(PITCH/"report_assets/response.png"),
            "style_ssim":image(STYLE_RUN/"figures/ssim_vs_alpha.png")}
        self._style_ssim = load(STYLE_RUN/"ssim_summary.json")

    def _load_bundle(self):
        data = load(ASSETS/"catalog.json")
        if data["schema"] != 1:
            raise ValueError("Unsupported demo asset bundle")
        def file(relative):
            if relative is None:
                return None
            path = (ASSETS/relative).resolve()
            path.relative_to(ASSETS.resolve())
            if not path.is_file():
                raise FileNotFoundError(f"Missing demo asset: {relative}; include demo/assets when cloning")
            return str(path)
        self.items = data["items"]
        for item in self.items.values():
            if "audio" in item:
                item["audio"] = [(label,file(path)) for label,path in item["audio"]]
            if "figure" in item:
                item["figure"] = file(item["figure"])
        self.sources = {label:file(path) for label,path in data["sources"].items()}
        self.references = {label:file(path) for label,path in data["references"].items()}
        self.energy_examples = dict.fromkeys(data["energy_examples"],True)
        self._overview = data["overview"]
        self._figures = {name:file(path) for name,path in data["figures"].items()}
        self._style_ssim = data["style_ssim"]

    def figure(self,name):
        return self._figures[name]

    def style_ssim(self):
        return self._style_ssim

    def _build(self):
        pairs = {p["pair_id"]:p for p in csv_rows(FOLLOW/"pairs.csv")}
        scored = {p["pair_id"]:p for p in csv_rows(CONVERSION/"scores/rmvpe_v1/per_pair.csv")}
        wers = {p["pair_id"]:p for p in csv_rows(CONVERSION/"lyrics/whisper_large_v3_turbo_v1/scores/asr_consistency_wer/per_pair.csv")}
        for identifier,label in (("JTAN_07_to_ADIZ","JTAN → ADIZ · 基线示例"),
                ("KENN_12_to_ADIZ","KENN → ADIZ · 音高低分样例"),
                ("MPUR_14_to_ADIZ","MPUR → ADIZ · 音高误差较大"),
                ("MPUR_02_to_JLEE","MPUR → JLEE · 词级转写差异较大")):
            row,pair = scored[identifier],pairs[identifier]
            offset = active_start(row["source_wav"])
            clips = [("源歌声",row["source_wav"],offset,18),
                     ("目标音色参考",pair["reference_wav"],0,5),
                     ("转换后歌声",row["output_wav"],offset,18)]
            self.items[identifier] = {"category":CATEGORIES[0],"label":label,
                "audio":listening_group(identifier,clips),
                "note":f"片段起点 {offset:.1f} 秒。完整录音：Acc@50 {float(row['acc50'])*100:.2f}%，F0 MAE {float(row['f0_mae_cents']):.2f} cent，实际自动移调 {float(row['shift_semitones']):+.0f} 半音。词级 ASR 转写差异 WER {float(wers[identifier]['asr_disagreement_wer'])*100:.2f}%；参考是源录音自动转写，未人工核验。",
                "figure":image(ROOT/"experiments/pitch_following/report_figures/04_pitch_example.png") if identifier=="KENN_12_to_ADIZ" else None}
        selected = load(ENERGY/"report_metrics_disjoint.json")["selected_audio_examples"]
        self.energy_examples = {}
        for label,identifier in selected:
            self.items[identifier] = {"category":CATEGORIES[1],"label":label,"note":"", "figure":None}
            self.energy_examples[identifier] = True
            for control in CONTROLS.values():
                d = ENERGY/"evaluation/disjoint/audio"/identifier
                names = [("源歌声","source"),("目标参考","reference"),("原模型转换","baseline"),
                         ("EnergyAdapter","adapter_"+control),("直接增益","postgain_"+control)]
                self.items[identifier+"/"+control] = {"audio":listening_group(identifier+"_"+control,
                    [(name,d/(file+".wav"),0,None) for name,file in names])}
        for identifier in ("nus_KENN_04_to_JLEE","nus_JTAN_07_to_JLEE","nus_MPUR_02_to_ADIZ"):
            d = PITCH/"report_assets"/identifier
            records = load(PITCH/"records"/(identifier+".json"))["records"]
            base = records[0]["auto_semitones"]
            names = [("源歌声","source"),("目标参考","reference"),("基准：额外 +0","shift_p00"),
                ("额外 −2 半音","shift_m02"),("额外 −1 半音","shift_m01"),
                ("额外 +1 半音","shift_p01"),("额外 +2 半音","shift_p02")]
            self.items[identifier] = {"category":CATEGORIES[2],"label":identifier.removeprefix("nus_"),
                "audio":listening_group(identifier+"_pitch",[(name,d/(file+".wav"),0,None) for name,file in names]),
                "note":f"本例基准自动移调 {base:+.0f} 半音。所有额外移调均相对转换后基准；额外 +0 与源音频可能相差一个八度。",
                "figure":image(PITCH/"report_assets/response.png")}
        for case in load(OCTAVE/"spec.json")["cases"]:
            identifier = case["case_id"]
            d = OCTAVE/"report_assets/audio"/identifier
            names = [("原始男声","source"),("同一男声参考","reference"),("转换基准 +0","baseline"),
                ("额外 +6 半音","up6"),("额外 +12：升八度","up12"),("+12：固定动态残差对照","up12_fixed_residual")]
            self.items[identifier] = {"category":CATEGORIES[3],"label":identifier,
                "audio":listening_group(identifier+"_octave",[(name,d/(file+".wav"),0,None) for name,file in names]),
                "note":"这些试听音频已对齐响度。比较轻薄感、气息感、换人感和失真；尚无人工假声标签，音高翻倍本身不能判定假声。"+
                    (" Tenor-2_higher 的 RMVPE 与 pYIN 均提示较多帧未跟随目标。" if identifier=="Tenor-2_higher" else ""),
                "figure":image(OCTAVE/"report_assets"/(identifier+".png"))}
        for case in load(BREATHY/"spec.json")["cases"]:
            identifier = "breathy_"+case["case_id"]
            d = BREATHY/"preview_audio"/case["case_id"]
            names = [("源歌声","source"),("自然参考","natural_reference"),("真实气声参考","breathy_reference"),
                ("转换基准 · α=0","alpha_0"),("气声 · α=2","alpha_2"),
                ("气声 · α=4","alpha_4"),("气声 · α=6","alpha_6"),
                ("替换为气声参考","generated_breathy_reference")]
            self.items[identifier] = {"category":CATEGORIES[4],
                "label":case["target_singer"]+" · "+case["reference_song"],
                "audio":listening_group(identifier,[(label,d/(name+".wav"),0,None) for label,name in names]),
                "note":"各例使用同一个总体气声方向，源 F0、自然参考提示和随机种子固定。按 α=0 → 2 → 4 → 6 比较气声感与声线变化；试听已对齐响度。",
                "figure":image(BREATHY/"figures/acoustic_response.png")}
        style_manifest=load(STYLE_RUN/"manifest.json")
        for style_id,style in style_manifest["styles"].items():
            real=STYLE_RUN/"preview_audio"/style_id/"real"
            for case in load(STYLE_RUN/"spec.json")["cases"]:
                identifier="bank_"+style_id+"_"+case["case_id"]
                d=STYLE_RUN/"preview_audio"/style_id/case["case_id"]
                clips=[("源歌声",d/"0.wav",0,None),("目标自然参考",d/"1.wav",0,None),
                    ("该风格真实录音",real/"0.wav",0,None),("自然/另一类别真实录音",real/"1.wav",0,None),
                    ("转换基准 · α=0",d/"2.wav",0,None),("风格 · α=2",d/"3.wav",0,None),
                    ("风格 · α=4",d/"4.wav",0,None),("风格 · α=6",d/"5.wav",0,None)]
                note="固定旋律与自然参考，按 α=0 → 2 → 4 → 6 试听；音频已对齐响度。"
                if style["family"] in ("pace","range"):
                    note+=" 本项是速度/音区特征对照，音频时长与源音高条件保持不变。"
                if style["kind"]=="between_singer_confounded":
                    note+=" 流行/美声类别差含歌手及语言差异，请同时比较声线变化。"
                if style["kind"]=="within_singer_unpaired":
                    note+=" 方向来自同歌手、不同歌曲的类别中心对比。"
                self.items[identifier]={"category":CATEGORIES[5],"style_id":style_id,
                    "label":style["label"]+" · "+case["target_singer"]+" · "+case["reference_song"],
                    "audio":listening_group(identifier,clips),"note":note,
                    "figure":image(STYLE_RUN/"figures"/(style_id+"_f0.png"))}
        # Fast, short inputs for live conversion, physically copied into the cache.
        for label,src in (("英文清唱 · JTAN",PITCH/"audio/nus_JTAN_07_to_JLEE/source.wav"),
                          ("男低音 · Bass-1",OCTAVE/"audio/Bass-1_lower/source.wav"),
                          ("男高音 · Tenor-1",OCTAVE/"audio/Tenor-1_lower/source.wav")):
            self.sources[label] = listening_group("preset_source_"+str(len(self.sources)),[(label,src,0,10)])[0][1]
        for label,src in (("ADIZ · 英文清唱",PITCH/"audio/nus_JTAN_07_to_ADIZ/reference.wav"),
                          ("JLEE · 英文清唱",PITCH/"audio/nus_JTAN_07_to_JLEE/reference.wav"),
                          ("Bass-1 · 男低音",OCTAVE/"audio/Bass-1_lower/reference.wav"),
                          ("Tenor-1 · 男高音",OCTAVE/"audio/Tenor-1_lower/reference.wav"),
                          ("项目示例 · syz",ROOT/"prompts/syz.wav"),
                          ("项目示例 · tp",ROOT/"prompts/tp.wav")):
            self.references[label] = listening_group("preset_ref_"+str(len(self.references)),[(label,src,0,5)])[0][1]

    def choices(self, category, style_id=None):
        return [(v["label"],k) for k,v in self.items.items() if v.get("category")==category
                and (not style_id or v.get("style_id")==style_id)]

    def get(self, identifier, control="整体增强 +6 dB"):
        entry = dict(self.items[identifier])
        if identifier in self.energy_examples:
            mode = CONTROLS[control]
            entry["audio"] = self.items[identifier+"/"+mode]["audio"]
            entry["note"] = f"控制：{control}。使用最终 disjoint 实验权重；组内采用共同增益，保留方法间的音量差。EnergyAdapter 的设定是能量目标，实际增益可能偏离；它没有假声或真实发声力度标签。"
            entry["figure"] = self.figure("energy_response")
        return entry

    def overview(self):
        if self._overview is not None:
            return dict(self._overview)
        follow = load(CONVERSION/"scores/rmvpe_v1/summary.json")["primary_singer_macro"]
        wer = load(CONVERSION/"lyrics/whisper_large_v3_turbo_v1/scores/asr_consistency_wer/summary.json")["primary_singer_macro"]["asr_disagreement_wer"]
        energy = load(ENERGY/"report_metrics_disjoint.json")["overall"]
        errors = {g["dataset"]:g["energy_response_mae_db"]["singer_macro_mean"] for g in energy if g["method"]=="adapter"}
        octave = next(g for g in load(OCTAVE/"summary.json")["groups"] if g["condition"]=="up12")
        return {"acc50":follow["acc50"]*100,"f0_mae":follow["f0_mae_cents"],"wer":wer*100,
            "energy_m4":errors["M4Singer-test"],"energy_nus":errors["NUS-48E-transfer"],
            "octave_shift":octave["achieved_semitones"],"octave_acc50":octave["relative_acc50"]*100}
