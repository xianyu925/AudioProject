"""Launch a local listening gallery and microphone/upload SVC workbench."""
import argparse
import logging
import os
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
os.environ.setdefault("GRADIO_TEMP_DIR",str(ROOT/"demo/.cache/gradio"))
# Gradio 5.23 falls back to a background copy when large uploaded temp files
# cross filesystems. Keep both locations together so rename is atomic before
# the upload response is returned and inference can read the completed file.
upload_tmp = Path(os.environ["GRADIO_TEMP_DIR"])/"upload_tmp"
upload_tmp.mkdir(parents=True,exist_ok=True)
tempfile.tempdir = str(upload_tmp.resolve())
os.environ.setdefault("NUMBA_CACHE_DIR",str(ROOT/"demo/.cache/numba"))
os.environ.setdefault("MPLCONFIGDIR",str(ROOT/"demo/.cache/matplotlib"))
os.environ.setdefault("HF_HUB_CACHE",str(ROOT/"checkpoints/hf_cache"))
os.environ.setdefault("HF_HUB_OFFLINE","1")
os.environ.setdefault("TRANSFORMERS_OFFLINE","1")
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED","False")
os.environ.setdefault("DO_NOT_TRACK","1")
# Gradio probes its own local HTTP server during launch. Preserve any existing
# proxy exclusions while ensuring loopback never goes through a remote proxy.
for proxy_key in ("NO_PROXY","no_proxy"):
    exclusions = [v.strip() for v in os.environ.get(proxy_key,"").split(",") if v.strip()]
    os.environ[proxy_key] = ",".join(dict.fromkeys([*exclusions,"127.0.0.1","localhost","::1"]))

import gradio as gr
import pandas as pd
import torch

from demo.backend import StudioEngine
from demo.styles import DEFAULT_STYLE,style_choices,style_note
from demo.catalog import Catalog, CACHE, ASSETS, CATEGORIES, CONTROLS, ROOT as PROJECT_ROOT, bundled_presets

LOG = logging.getLogger("yingmusic-demo")


def invoke(fn,*args):
    try:
        return fn(*args)
    except (ValueError,FileNotFoundError) as exc:
        raise gr.Error(str(exc)) from exc
    except torch.cuda.OutOfMemoryError as exc:
        torch.cuda.empty_cache()
        raise gr.Error("显存不足，请等待其他任务结束，或用更短的源音频。") from exc
    except Exception as exc:
        LOG.exception("SVC request failed")
        raise gr.Error("处理失败，详细原因已写入 demo 日志；请检查清唱输入与模型环境。") from exc


def build_app(device="auto"):
    catalog = Catalog()
    engine = StudioEngine(device=device)
    stats = catalog.overview()
    bundled = bundled_presets(catalog)
    christmas = PROJECT_ROOT / "demo/outputs/local_presets/christmas"
    christmas_name = "All I Want for Christmas Is You · 带伴奏 · 35.76 秒"
    christmas_ref = "JLEE · 英文清唱"
    mix = christmas / "mix.wav"
    if not mix.is_file():
        mix = bundled.get("christmas", mix)
    has_christmas = mix.is_file() and christmas_ref in catalog.references
    if has_christmas:
        catalog.sources[christmas_name] = str(mix)
    qt = PROJECT_ROOT / "demo/outputs/local_presets/qingtian"
    qt_name = "《晴天》012 · 带伴奏 · 4.65 秒"
    qt_ref = "OpenCpop 2093 · 晴天示例"
    has_qt = all((qt / name).is_file() for name in ("mix012.wav", "reference.wav"))
    if has_qt:
        catalog.sources[qt_name] = str(qt / "mix012.wav")
        catalog.references[qt_ref] = str(qt / "reference.wav")
    long_dir = PROJECT_ROOT / "demo/outputs/local_presets/long"
    long_presets = {}
    for key, label, target in [
        ("2092","中文清唱 · OpenCpop 2092 · 50 秒","Tenor-1 · 男高音"),
        ("JTAN","英文清唱 · JTAN · 18 秒","ADIZ · 英文清唱"),
        ("MPUR","英文清唱 · MPUR · 33 秒","JLEE · 英文清唱"),
        ("KENN","英文清唱 · KENN · 51 秒","ADIZ · 英文清唱"),
    ]:
        path = long_dir / f"{key}.wav"
        if not path.is_file():
            path = bundled.get(key, path)
        if path.is_file() and target in catalog.references:
            catalog.sources[label] = str(path)
            long_presets[label] = (key,target)
    source_names = list(long_presets) + [s for s in catalog.sources if s not in long_presets]
    reference_names = list(catalog.references)
    default_ref = long_presets[source_names[0]][1] if long_presets else reference_names[0]
    first_category = CATEGORIES[0]
    first_case = catalog.choices(first_category)[0][1]
    first = catalog.get(first_case)
    styles=style_choices()
    ssim=catalog.style_ssim()

    def ssim_frame(selected,reference):
        if reference not in ("target","baseline"):
            raise gr.Error("请选择目标参考或转换基准。")
        if not selected:
            return None
        key="ssim_"+reference
        return pd.DataFrame([{"α":row["alpha"],"相似度":row[key+"_mean"],
            "风格":row["label"],"样例数":row["cases"],
            "最小值":row[key+"_min"],"最大值":row[key+"_max"]}
            for row in ssim["rows"] if row["style_id"] in selected])

    empty_plot = "<b>转换前后 F0 对齐</b>　生成转换基准后自动显示两条音高曲线。"

    def invalidate():
        return None,None,None,None,"输入已更改，请点击“生成转换基准”。",empty_plot

    def create(source,reference,auto,steps,seed,song=False,vocal_db=0,calibrate=True,
               separator="auto",dynamic=True,room=0,pitch_choice=False,progress=gr.Progress()):
        progress(0.05,desc="分离歌曲人声、转换音色并回混伴奏…" if song else "提取音高与音色，生成转换基准…")
        result = invoke(engine.create,source,reference,auto,int(steps),int(seed),song,vocal_db,
                        separator if calibrate else "raw",dynamic,float(room)/100,pitch_choice)
        progress(1,desc="完成")
        return (*result,invoke(engine.pitch_view,result[0]),0,0,False,0,"均匀",0,DEFAULT_STYLE,False,False,None)

    def apply(identifier,source,reference,semitones,enabled,energy,pattern,gain,style_alpha=0,style_id=DEFAULT_STYLE,
              repair_high=False,repair_breath=False,breath_labels=None,progress=gr.Progress()):
        progress(0.1,desc="按当前音高、风格与能量设置重新合成…")
        result = invoke(engine.apply,identifier,source,reference,semitones,enabled,energy,pattern,gain,style_alpha,style_id,
                        repair_high,repair_breath,breath_labels)
        progress(1,desc="完成")
        return (*result,invoke(engine.pitch_view,identifier))

    def volume(identifier,source,reference,gain):
        if not identifier:
            return (gr.skip(),)*4
        return invoke(engine.volume,identifier,source,reference,gain)

    def pitch_report(identifier,source,reference,reference_f0):
        return invoke(engine.pitch_report,identifier,source,reference,reference_f0)

    def restore(identifier,source,reference):
        result = invoke(engine.apply,identifier,source,reference,0,False,0,"均匀",0)
        return (*result,invoke(engine.pitch_view,identifier),0,0,False,0,"均匀",0,DEFAULT_STYLE,False,False,None)

    def preset_source(name):
        if name == christmas_name:
            return (catalog.sources[name],True,gr.update(visible=True),False,
                    christmas_ref,catalog.references[christmas_ref],"adaptive",True,5,0,20,42,False,*invalidate())
        if name in long_presets:
            target = long_presets[name][1]
            return (catalog.sources[name],False,gr.update(visible=False),False,
                    target,catalog.references[target],"auto",True,0,0,20,42,False,*invalidate())
        if name == qt_name:
            return (catalog.sources[name],True,gr.update(visible=True),False,
                    qt_ref,catalog.references[qt_ref],"roformer",True,5,0,20,42,False,*invalidate())
        return (catalog.sources[name],False,gr.update(visible=False),True,
                *(gr.skip() for _ in range(9)),*invalidate())

    def preset_reference(name):
        return catalog.references[name],*invalidate()

    def gallery_case(identifier,control):
        entry = catalog.get(identifier,control)
        players = [gr.update(value=p,label=label,visible=True) for label,p in entry["audio"]]
        players += [gr.update(value=None,visible=False)]*(8-len(players))
        return entry["note"],gr.update(value=entry["figure"],visible=entry["figure"] is not None),*players

    def category_changed(category):
        choices = catalog.choices(category)
        return (gr.update(choices=choices,value=choices[0][1]),gr.update(visible=category==CATEGORIES[1]),
            gr.update(visible=category==CATEGORIES[5],value=""))

    def gallery_style_changed(category,style_id):
        choices=catalog.choices(category,style_id if category==CATEGORIES[5] else None)
        return gr.update(choices=choices,value=choices[0][1])

    theme = gr.themes.Base(primary_hue=gr.themes.colors.green,neutral_hue=gr.themes.colors.stone,
        font=["Inter","Noto Sans CJK SC","system-ui","sans-serif"],
        font_mono=["ui-monospace","monospace"]).set(
        body_background_fill="#f5f4ef",block_background_fill="#fffefa",
        block_border_color="#e2e5da",button_primary_background_fill="#235e45",
        button_primary_background_fill_hover="#184b35",button_primary_text_color="#ffffff")
    with gr.Blocks(title="YingMusic Studio · 歌声实验室",theme=theme,
        css=(ROOT/"demo/style.css").read_text(),analytics_enabled=False) as app:
        identifier = gr.State(value=None,time_to_live=3600)
        gr.Markdown(f"运行设备：**{engine.device}**" + (" · CPU 推理较慢，建议先用短音频、20 步。" if engine.device.type == "cpu" else " · 使用本机 GPU 推理。"))
        bars = "".join(f'<i style="height:{n}px"></i>' for n in (18,35,56,43,83,115,72,103,134,85,60,97,68,42,57,29,16))
        gr.HTML(f'''<header class="studio-hero"><div><div class="studio-brand">YINGMUSIC / SINGING VOICE LAB</div>
<h1>一段歌声，更多可能。</h1><p>录下你的旋律，换一种声线。试听实验对照，再探索音高、风格与强弱。</p>
<div class="studio-badges"><span>现场录音 / 音频上传</span><span>参考音色转换</span><span>音高 / 风格 / 音量</span></div></div>
<div class="wave-art" aria-hidden="true">{bars}</div></header>''')
        with gr.Tabs():
            with gr.Tab("转换工作台"):
                with gr.Row(equal_height=False):
                    with gr.Column(scale=1,min_width=340,elem_classes="studio-panel"):
                        gr.HTML('<div class="studio-section">01 / YOUR VOICE</div>')
                        gr.Markdown("### 放入清唱或带伴奏歌曲")
                        gr.Markdown("支持最长 120 秒。上传原曲时勾选下方选项，转换后可下载带伴奏的歌曲。")
                        song = gr.Checkbox(label="带伴奏歌曲 · 自动分离人声并回混伴奏", value=False)
                        with gr.Group(visible=False) as mix_options:
                            vocal_db = gr.Slider(-12,12,value=0,step=1,label="人声相对伴奏 · dB")
                            separator = gr.Dropdown([("自动选择","auto"),("三轨分离 · 保留和声","roformer"),
                                ("三轨分离 + 轻量残声抑制","adaptive"),
                                ("三轨分离 + 二次残声抑制（实验）","guarded"),
                                ("Demucs + 神经校正","neural"),("Demucs + 频带校正","calibrated"),
                                ("Demucs 原始","raw")],value="auto",label="分离方法")
                            calibrate = gr.Checkbox(value=True,visible=False)
                            dynamic = gr.Checkbox(value=True,label="跟随原唱强弱，抑制间奏残声")
                            room = gr.Slider(0,20,value=0,step=1,label="人声短混响 · %")
                            pitch_choice = gr.Checkbox(value=False,label="音准优选 · 生成三版，按演唱段择优（较慢）")
                            gr.Markdown("保留原伴奏调性。建议原调演示，额外移调只作用于人声。")
                        source = gr.Audio(value=catalog.sources[source_names[0]],sources=["upload","microphone"],
                            type="filepath",format="wav",label="源歌声",show_download_button=True)
                        with gr.Row():
                            source_preset = gr.Dropdown(source_names,value=source_names[0],label="选择演唱示例",scale=3)
                            use_source = gr.Button("载入示例",scale=1)
                        if has_christmas:
                            christmas_button = gr.Button("一键载入 · " + christmas_name)
                            if (christmas/"converted.wav").is_file() and mix.parent == christmas:
                                with gr.Accordion("试听带伴奏长版 · 原曲与换声",open=False):
                                    for filename, title in [("mix.wav","原曲"),("converted.wav","换声后 · JLEE")]:
                                        gr.Audio(value=str(christmas/filename),label=title,
                                                 interactive=False,show_share_button=False)
                        if any((long_dir / f"{key}_converted.wav").is_file()
                               for key, _ in long_presets.values()):
                            with gr.Accordion("长段清唱 · 直接试听换声成品",open=False):
                                for label,(key,target) in long_presets.items():
                                    example = long_dir / f"{key}_converted.wav"
                                    if example.is_file():
                                        gr.Audio(value=str(example), label=f"{label} → {target}",
                                                 interactive=False,show_share_button=False)
                        if has_qt:
                            qt_button = gr.Button("一键载入" + qt_name + " · OpenCpop 2093")
                            if (qt/"previous012.wav").is_file():
                                with gr.Accordion("试听《晴天》012 短版成品",open=False):
                                    gr.Audio(value=str(qt/"previous012.wav"),interactive=False,
                                             label="《晴天》012 · 三轨分离换声成品",show_share_button=False)
                        gr.HTML('<div class="studio-section">02 / TARGET VOICE</div>')
                        gr.Markdown("### 选择目标音色")
                        reference_preset = gr.Dropdown(reference_names,value=default_ref,label="快捷音色")
                        reference = gr.Audio(value=catalog.references[default_ref],sources=["upload","microphone"],
                            type="filepath",format="wav",label="目标参考：也可上传或录音替换",show_download_button=True)
                        gr.HTML('<div class="studio-note">参考音频使用前 5 秒，建议清晰、无伴奏、单人演唱。手动上传后，以播放器中的参考音频为准。</div>')
                        with gr.Accordion("转换设置",open=False):
                            auto = gr.Checkbox(value=not long_presets,label="自动匹配目标音区（按八度）")
                            steps = gr.Dropdown([20,30,50,80],value=20 if long_presets else 30,label="生成步数",info="越多通常越慢；更改后需重新生成基准。")
                            seed = gr.Number(value=42 if long_presets else 2026,precision=0,minimum=0,maximum=2147483647,label="随机种子")
                        generate = gr.Button("生成转换基准",variant="primary",size="lg")
                    with gr.Column(scale=1,min_width=340,elem_classes="studio-panel"):
                        gr.HTML('<div class="studio-section">03 / SHAPE & LISTEN</div>')
                        gr.Markdown("### 调出你想要的声音")
                        base_audio = gr.Audio(label="转换后基准 · 音高 0 点",type="filepath",interactive=False,
                            show_download_button=True,show_share_button=False)
                        edited_audio = gr.Audio(label="当前效果 · 可下载",type="filepath",interactive=False,
                            show_download_button=True,show_share_button=False)
                        status = gr.Markdown("先生成转换基准，再调整音高、风格或音量。",elem_classes="studio-status")
                        live_pitch = gr.HTML(value=empty_plot)
                        semitones = gr.Slider(-12,12,value=0,step=1,label="额外音高 · 半音",
                            info="相对转换后基准：+12 升八度，−12 降八度。点击下方“应用”后生效。")
                        with gr.Row():
                            octave_down = gr.Button("−12",size="sm",min_width=45)
                            one_down = gr.Button("−1",size="sm",min_width=45)
                            zero = gr.Button("0",size="sm",min_width=45)
                            one_up = gr.Button("+1",size="sm",min_width=45)
                            octave_up = gr.Button("+12",size="sm",min_width=45)
                        gain = gr.Slider(-12,12,value=0,step=0.5,label="输出音量 · dB",
                            info="松开滑块即更新，无需重新生成。为保留增益差异，两条试听使用共同防削波余量。")
                        with gr.Accordion("风格控制",open=True):
                            style_id=gr.Dropdown(styles,value=DEFAULT_STYLE,label="风格")
                            style_description=gr.Markdown(style_note(DEFAULT_STYLE))
                            style_alpha = gr.Slider(0,6,value=0,step=0.5,label="风格强度 · α",
                                info="0 关闭；逐步增加 α，比较风格与声线变化。点击“应用当前设置”后生效。")
                            with gr.Row():
                                style_buttons = [(gr.Button(label,size="sm",min_width=50),value)
                                    for label,value in (("关闭",0),("α = 2",2),("α = 4",4),("α = 6",6))]
                        with gr.Accordion("EnergyAdapter · 能量控制实验",open=False):
                            enabled = gr.Checkbox(value=False,label="启用已训练的 EnergyAdapter")
                            energy = gr.Slider(-6,6,value=0,step=0.5,label="能量变化目标 · dB")
                            pattern = gr.Radio(["均匀","渐强","渐弱"],value="均匀",label="变化方式")
                            gr.Markdown("这是生成模型的能量编辑，实际响度变化可能偏离目标；它不等于真实唱法或发声力度控制。")
                        with gr.Accordion("音高、转音与呼吸声修复",open=True):
                            repair_high = gr.Checkbox(value=False,label="启用音高与转音修复（较慢）")
                            repair_breath = gr.Checkbox(value=False,label="恢复标注区间内偏弱的吸气声")
                            breath_labels = gr.File(file_types=[".json"],type="filepath",label="已核对的 <AP> 呼吸区间 JSON（仅恢复呼吸声时需要）")
                            gr.Markdown("音高修复可与风格、能量控制同时使用。呼吸声仅恢复已存在的弱吸气，不会重建完全丢失的声音；没有可靠标注时请关闭。")
                        with gr.Row():
                            apply_button = gr.Button("应用当前设置",variant="primary")
                            restore_button = gr.Button("恢复转换基准")
                        settings = gr.File(label="下载本次参数",interactive=False,visible=True)
                        with gr.Accordion("逐帧音高对比报告",open=False):
                            reference_f0 = gr.File(file_types=[".csv"],type="filepath",label="原唱人工 F0 CSV（可选，时间/Hz）")
                            gr.Markdown("比较原唱、转换基线和当前效果，不会重新转换。没有人工标注时，参照是原唱 RMVPE 估计值，不能当作音高真值。报告为点击时的快照。")
                            report_button = gr.Button("生成逐帧音高报告")
                            report_zip = gr.File(label="下载报告 ZIP（解压后打开 report.html）",interactive=False)
                            report_csv = gr.File(label="下载逐帧 CSV",interactive=False)
                            report_status = gr.Markdown("")
                gr.HTML('<div class="studio-note">麦克风由本机浏览器采集；请允许浏览器使用麦克风。转换时请保留当前输入。</div>')
            with gr.Tab("实验试听室"):
                gr.HTML('<div class="gallery-intro"><h2>先听对照，再看结论。</h2><p>来自已完成实验的真实输出。切换样例即可试听，无需等待模型生成。</p></div>')
                category = gr.Radio(CATEGORIES,value=first_category,label="实验")
                with gr.Row():
                    case = gr.Dropdown(catalog.choices(first_category),value=first_case,label="试听样例",scale=2)
                    control = gr.Dropdown(list(CONTROLS),value="整体增强 +6 dB",label="能量控制方式",visible=False,scale=1)
                    gallery_style=gr.Dropdown([("全部风格",""),*styles],value="",label="风格筛选",visible=False,scale=1)
                gallery_note = gr.Markdown(first["note"],elem_classes="studio-status")
                players = []
                for row in range(2):
                    with gr.Row():
                        for column in range(4):
                            n = row*4+column
                            label,path = first["audio"][n] if n<len(first["audio"]) else ("",None)
                            players.append(gr.Audio(value=path,label=label,type="filepath",interactive=False,
                                visible=n<len(first["audio"]),show_download_button=True,show_share_button=False,min_width=230))
                gallery_figure = gr.Image(value=first["figure"],visible=first["figure"] is not None,
                    label="对应实验图表",interactive=False,show_download_button=True)
            with gr.Tab("S-SIM 分析"):
                gr.Markdown("## 风格增强后，声线保留了多少？\n"
                    "使用实验试听室中的 Alto、Tenor 两个固定转换样例，统计 16 种风格在 **α = 0、2、4、6** 时的表现。"
                    "这里展示预先计算的实验结果，与工作台当前上传的音频无关。")
                ssim_reference=gr.Radio([("目标参考（S-SIM）","target"),
                    ("α=0 转换基准（音色保持）","baseline")],value="target",label="比较参照")
                ssim_styles=gr.CheckboxGroup(styles,value=list(ssim["styles"]),label="展示风格")
                ssim_plot=gr.LinePlot(value=ssim_frame(list(ssim["styles"]),"target"),
                    x="α",y="相似度",color="风格",title="风格强度与音色相似度",
                    x_title="风格强度 α",y_title="CAMPPlus 余弦相似度",color_title="风格",
                    x_lim=[0,6],y_lim=[min(0,min(r["ssim_target_min"] for r in ssim["rows"])),1],
                    tooltip=["α","风格","相似度","样例数","最小值","最大值"],height=460,
                    label="α–S-SIM 曲线")
                gr.Markdown("**S-SIM**：输出与未修改的目标自然参考的 CAMPPlus 嵌入余弦相似度；"
                    "切换为转换基准后，α=0 的分数为 1。每个点为两个样例的均值，悬停可查看数值和范围，连线仅连接实测点。\n\n"
                    "CAMPPlus 同时用于风格向量提取。这一指标描述声线相似度，风格是否成功仍需结合试听判断。")
                gr.File(value=catalog.figure("style_ssim"),label="下载完整对照图 · PNG",interactive=False)
            with gr.Tab("实验概览"):
                gr.HTML(f'''<div class="gallery-intro"><h2>已经做了哪些实验？</h2><p>从基线评估到可控生成。所有指标读取本地实验结果。</p></div>
<div class="metric-grid"><div class="metric"><small>音高跟随 · NUS-48E</small><strong>{stats['acc50']:.2f}%</strong><p>Acc@50 · 80 个转换配对</p></div>
<div class="metric"><small>音高误差</small><strong>{stats['f0_mae']:.2f}<small> cent</small></strong><p>双方有声帧 · 歌手宏平均</p></div>
<div class="metric"><small>词级 ASR 转写差异</small><strong>{stats['wer']:.2f}%</strong><p>WER · 源转写未经人工核验</p></div>
<div class="metric"><small>男声升八度 · 6 个片段</small><strong>+{stats['octave_shift']:.2f}</strong><p>实测半音 · 假声感尚待试听</p></div></div>''')
                gr.Markdown(f"""| 实验 | 已完成内容 | 结果应如何理解 |
|---|---|---|
| 基线评估 | 40 条源录音 × 2 个目标音色 | 音高、清浊音与词级 ASR 一致性；没有人工歌词真值 |
| EnergyAdapter | 冻结主模型，训练 248,960 参数；独立测试 | 能量响应 MAE：M4Singer {stats['energy_m4']:.2f} dB，NUS {stats['energy_nus']:.2f} dB；直接增益更准确 |
| 小幅移调 | 20 对 × −2、−1、0、+1、+2 半音 | 以转换后基准为 0，观察音高、音色与能量变化 |
| 男声升八度 | 3 位男歌手、6 个片段、24 条输出 | +12 的 Acc@50 为 {stats['octave_acc50']:.2f}%；音高变化不能单独证明假声 |
| 气声风格 | GTSinger 配对方向，4 组 α = 0–6 对照 | 增大 α 可观察声学与音色变化，气声感通过试听比较 |
| 多风格实验 | 六种技巧及十个全局标签，96 条生成音频 | 选择方向并逐级比较；速度/音区为特征标签，流行/美声含歌手差异 |
""")
                with gr.Row():
                    gr.Image(value=catalog.figure("energy_error"),
                        label="EnergyAdapter：与直接增益、不作调整比较",interactive=False)
                    gr.Image(value=catalog.figure("pitch_response"),
                        label="额外移调的实际音高响应",interactive=False)
        gr.HTML('<div class="studio-footer"><span>YingMusic-SVC · 实验与交互演示</span><span>清唱或歌曲输入 / 固定转换基准 / 可下载结果</span></div>')

        live_outputs = [base_audio,edited_audio,settings,status,live_pitch]
        resets = [semitones,gain,enabled,energy,pattern,style_alpha,style_id,repair_high,repair_breath,breath_labels]
        invalidate_outputs = [identifier,*live_outputs]
        source.input(invalidate,outputs=invalidate_outputs,queue=False,api_name=False)
        reference.input(invalidate,outputs=invalidate_outputs,queue=False,api_name=False)
        preset_outputs = [source,song,mix_options,auto,reference_preset,reference,
                          separator,dynamic,room,vocal_db,steps,seed,pitch_choice,*invalidate_outputs]
        use_source.click(preset_source,inputs=source_preset,outputs=preset_outputs,api_name="load_source")
        if has_christmas:
            christmas_button.click(lambda: (christmas_name,*preset_source(christmas_name)),
                                   outputs=[source_preset,*preset_outputs],api_name="load_christmas")
        if has_qt:
            qt_button.click(lambda: (qt_name,*preset_source(qt_name)),
                            outputs=[source_preset,*preset_outputs],api_name="load_qingtian")
        reference_preset.input(preset_reference,inputs=reference_preset,outputs=[reference,*invalidate_outputs],api_name="load_reference")
        song.input(lambda on: (gr.update(visible=on),not on,*invalidate()), inputs=song,
                    outputs=[mix_options,auto,*invalidate_outputs],queue=False,api_name=False)
        vocal_db.input(invalidate,outputs=invalidate_outputs,queue=False,api_name=False)
        for option in (separator,dynamic,room,pitch_choice):
            option.input(invalidate,outputs=invalidate_outputs,queue=False,api_name=False)
        generate.click(create,inputs=[source,reference,auto,steps,seed,song,vocal_db,calibrate,separator,dynamic,room,pitch_choice],outputs=[identifier,*live_outputs,*resets],
            concurrency_id="svc",concurrency_limit=1,api_name="convert")
        apply_button.click(apply,inputs=[identifier,source,reference,semitones,enabled,energy,pattern,gain,style_alpha,style_id,repair_high,repair_breath,breath_labels],outputs=live_outputs,
            concurrency_id="svc",concurrency_limit=1,api_name="apply_controls")
        gain.release(volume,inputs=[identifier,source,reference,gain],outputs=live_outputs[:4],api_name="set_volume")
        report_button.click(pitch_report,inputs=[identifier,source,reference,reference_f0],
            outputs=[report_zip,report_csv,report_status],concurrency_id="svc",concurrency_limit=1,api_name="pitch_report")
        restore_button.click(restore,inputs=[identifier,source,reference],outputs=[*live_outputs,*resets],api_name="restore_baseline")
        for button,value in ((octave_down,-12),(one_down,-1),(zero,0),(one_up,1),(octave_up,12)):
            button.click(lambda x=value:x,outputs=semitones,queue=False,api_name=False)
        for button,value in style_buttons:
            button.click(lambda x=value:x,outputs=style_alpha,queue=False,api_name=False)
        style_id.change(style_note,inputs=style_id,outputs=style_description,queue=False,api_name="describe_style")
        ssim_styles.change(ssim_frame,inputs=[ssim_styles,ssim_reference],outputs=ssim_plot,
            queue=False,api_name="style_ssim")
        ssim_reference.change(ssim_frame,inputs=[ssim_styles,ssim_reference],outputs=ssim_plot,
            queue=False,api_name=False)
        category.change(category_changed,inputs=category,outputs=[case,control,gallery_style],api_name="choose_experiment").then(
            gallery_case,inputs=[case,control],outputs=[gallery_note,gallery_figure,*players],api_name=False)
        gallery_style.change(gallery_style_changed,inputs=[category,gallery_style],outputs=case,api_name="choose_style").then(
            gallery_case,inputs=[case,control],outputs=[gallery_note,gallery_figure,*players],api_name=False)
        case.change(gallery_case,inputs=[case,control],outputs=[gallery_note,gallery_figure,*players],api_name="load_experiment")
        control.change(gallery_case,inputs=[case,control],outputs=[gallery_note,gallery_figure,*players],api_name=False)
    app.queue(default_concurrency_limit=1,max_size=12)
    return app,engine,catalog


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device",default="auto",help="默认优先本机 CUDA GPU；CUDA 不可用时使用 CPU。也可指定 cpu 或 cuda:0。")
    p.add_argument("--host",default="127.0.0.1")
    p.add_argument("--port",type=int,default=7861)
    a = p.parse_args()
    os.chdir(PROJECT_ROOT)
    logging.basicConfig(level=logging.INFO,format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    app,engine,_ = build_app(a.device)
    LOG.info("Local inference device: %s", engine.device)
    app.launch(server_name=a.host,server_port=a.port,share=False,inbrowser=False,
        allowed_paths=[str(CACHE),str(ASSETS/"media"),str(ROOT/"demo/outputs")],max_file_size="100mb",
        show_error=False,show_api=False)


if __name__=="__main__":
    main()
