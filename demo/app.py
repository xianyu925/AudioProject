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
import torch

from demo.backend import StudioEngine
from demo.catalog import Catalog, CACHE, ASSETS, CATEGORIES, CONTROLS, ROOT as PROJECT_ROOT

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


def build_app(device="cuda:0"):
    catalog = Catalog()
    engine = StudioEngine(device=device)
    stats = catalog.overview()
    source_names,reference_names = list(catalog.sources),list(catalog.references)
    first_category = CATEGORIES[0]
    first_case = catalog.choices(first_category)[0][1]
    first = catalog.get(first_case)

    def invalidate():
        return None,None,None,None,"输入已更改，请点击“生成转换基准”。"

    def create(source,reference,auto,steps,seed,progress=gr.Progress()):
        progress(0.05,desc="提取音高与音色，生成转换基准；首次使用需要加载模型…")
        result = invoke(engine.create,source,reference,auto,int(steps),int(seed))
        progress(1,desc="完成")
        return (*result,0,0,False,0,"均匀",0)

    def apply(identifier,source,reference,semitones,enabled,energy,pattern,gain,breathy_alpha=0,progress=gr.Progress()):
        progress(0.1,desc="按当前音高、气声与能量设置重新合成…")
        result = invoke(engine.apply,identifier,source,reference,semitones,enabled,energy,pattern,gain,breathy_alpha)
        progress(1,desc="完成")
        return result

    def volume(identifier,source,reference,gain):
        if not identifier:
            return (gr.skip(),)*4
        return invoke(engine.volume,identifier,source,reference,gain)

    def restore(identifier,source,reference):
        result = invoke(engine.apply,identifier,source,reference,0,False,0,"均匀",0)
        return (*result,0,0,False,0,"均匀",0)

    def preset_source(name):
        return catalog.sources[name],*invalidate()

    def preset_reference(name):
        return catalog.references[name],*invalidate()

    def gallery_case(identifier,control):
        entry = catalog.get(identifier,control)
        players = [gr.update(value=p,label=label,visible=True) for label,p in entry["audio"]]
        players += [gr.update(value=None,visible=False)]*(8-len(players))
        return entry["note"],gr.update(value=entry["figure"],visible=entry["figure"] is not None),*players

    def category_changed(category):
        choices = catalog.choices(category)
        return gr.update(choices=choices,value=choices[0][1]),gr.update(visible=category==CATEGORIES[1])

    theme = gr.themes.Base(primary_hue=gr.themes.colors.green,neutral_hue=gr.themes.colors.stone,
        font=["Inter","Noto Sans CJK SC","system-ui","sans-serif"],
        font_mono=["ui-monospace","monospace"]).set(
        body_background_fill="#f5f4ef",block_background_fill="#fffefa",
        block_border_color="#e2e5da",button_primary_background_fill="#235e45",
        button_primary_background_fill_hover="#184b35",button_primary_text_color="#ffffff")
    with gr.Blocks(title="YingMusic Studio · 歌声实验室",theme=theme,
        css=(ROOT/"demo/style.css").read_text(),analytics_enabled=False) as app:
        identifier = gr.State(value=None,time_to_live=3600)
        bars = "".join(f'<i style="height:{n}px"></i>' for n in (18,35,56,43,83,115,72,103,134,85,60,97,68,42,57,29,16))
        gr.HTML(f'''<header class="studio-hero"><div><div class="studio-brand">YINGMUSIC / SINGING VOICE LAB</div>
<h1>一段歌声，更多可能。</h1><p>录下你的旋律，换一种声线。试听实验对照，再探索音高、气声与强弱。</p>
<div class="studio-badges"><span>现场录音 / 音频上传</span><span>参考音色转换</span><span>音高 / 气声 / 音量</span></div></div>
<div class="wave-art" aria-hidden="true">{bars}</div></header>''')
        with gr.Tabs():
            with gr.Tab("转换工作台"):
                with gr.Row(equal_height=False):
                    with gr.Column(scale=1,min_width=340,elem_classes="studio-panel"):
                        gr.HTML('<div class="studio-section">01 / YOUR VOICE</div>')
                        gr.Markdown("### 放入一段清唱")
                        gr.Markdown("上传音频或切换麦克风录制。支持最长 120 秒清唱；短片段适合快速体验。")
                        source = gr.Audio(value=catalog.sources[source_names[0]],sources=["upload","microphone"],
                            type="filepath",format="wav",label="源歌声",show_download_button=True)
                        with gr.Row():
                            source_preset = gr.Dropdown(source_names,value=source_names[0],label="也可以先听示例",scale=3)
                            use_source = gr.Button("载入示例",scale=1)
                        gr.HTML('<div class="studio-section">02 / TARGET VOICE</div>')
                        gr.Markdown("### 选择目标音色")
                        reference_preset = gr.Dropdown(reference_names,value=reference_names[0],label="快捷音色")
                        reference = gr.Audio(value=catalog.references[reference_names[0]],sources=["upload","microphone"],
                            type="filepath",format="wav",label="目标参考：也可上传或录音替换",show_download_button=True)
                        gr.HTML('<div class="studio-note">参考音频使用前 5 秒，建议清晰、无伴奏、单人演唱。手动上传后，以播放器中的参考音频为准。</div>')
                        with gr.Accordion("转换设置",open=False):
                            auto = gr.Checkbox(value=True,label="自动匹配目标音区（按八度）")
                            steps = gr.Dropdown([20,30,50,80],value=30,label="生成步数",info="越多通常越慢；更改后需重新生成基准。")
                            seed = gr.Number(value=2026,precision=0,minimum=0,maximum=2147483647,label="随机种子")
                        generate = gr.Button("生成转换基准",variant="primary",size="lg")
                    with gr.Column(scale=1,min_width=340,elem_classes="studio-panel"):
                        gr.HTML('<div class="studio-section">03 / SHAPE & LISTEN</div>')
                        gr.Markdown("### 调出你想要的声音")
                        base_audio = gr.Audio(label="转换后基准 · 音高 0 点",type="filepath",interactive=False,
                            show_download_button=True,show_share_button=False)
                        edited_audio = gr.Audio(label="当前效果 · 可下载",type="filepath",interactive=False,
                            show_download_button=True,show_share_button=False)
                        status = gr.Markdown("先生成转换基准，再调整音高、气声或音量。",elem_classes="studio-status")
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
                        with gr.Accordion("气声风格",open=True):
                            breathy_alpha = gr.Slider(0,6,value=0,step=0.5,label="气声强度 · α",
                                info="0 关闭；逐步增加 α，比较气声感与声线变化。点击“应用当前设置”后生效。")
                            with gr.Row():
                                breathy_buttons = [(gr.Button(label,size="sm",min_width=50),value)
                                    for label,value in (("关闭",0),("α = 2",2),("α = 4",4),("α = 6",6))]
                        with gr.Accordion("EnergyAdapter · 能量控制实验",open=False):
                            enabled = gr.Checkbox(value=False,label="启用已训练的 EnergyAdapter")
                            energy = gr.Slider(-6,6,value=0,step=0.5,label="能量变化目标 · dB")
                            pattern = gr.Radio(["均匀","渐强","渐弱"],value="均匀",label="变化方式")
                            gr.Markdown("这是生成模型的能量编辑，实际响度变化可能偏离目标；它不等于真实唱法或发声力度控制。")
                        with gr.Row():
                            apply_button = gr.Button("应用当前设置",variant="primary")
                            restore_button = gr.Button("恢复转换基准")
                        settings = gr.File(label="下载本次参数",interactive=False,visible=True)
                gr.HTML('<div class="studio-note">麦克风由你正在使用的浏览器采集。远程访问请使用 VSCode 转发后的 localhost 地址，并允许浏览器使用麦克风。转换时请保留当前输入。</div>')
            with gr.Tab("实验试听室"):
                gr.HTML('<div class="gallery-intro"><h2>先听对照，再看结论。</h2><p>来自已完成实验的真实输出。切换样例即可试听，无需等待模型生成。</p></div>')
                category = gr.Radio(CATEGORIES,value=first_category,label="实验")
                with gr.Row():
                    case = gr.Dropdown(catalog.choices(first_category),value=first_case,label="试听样例",scale=2)
                    control = gr.Dropdown(list(CONTROLS),value="整体增强 +6 dB",label="能量控制方式",visible=False,scale=1)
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
""")
                with gr.Row():
                    gr.Image(value=catalog.figure("energy_error"),
                        label="EnergyAdapter：与直接增益、不作调整比较",interactive=False)
                    gr.Image(value=catalog.figure("pitch_response"),
                        label="额外移调的实际音高响应",interactive=False)
        gr.HTML('<div class="studio-footer"><span>YingMusic-SVC · 实验与交互演示</span><span>清唱输入 / 固定转换基准 / 可下载结果</span></div>')

        live_outputs = [base_audio,edited_audio,settings,status]
        resets = [semitones,gain,enabled,energy,pattern,breathy_alpha]
        invalidate_outputs = [identifier,*live_outputs]
        source.input(invalidate,outputs=invalidate_outputs,queue=False,api_name=False)
        reference.input(invalidate,outputs=invalidate_outputs,queue=False,api_name=False)
        use_source.click(preset_source,inputs=source_preset,outputs=[source,*invalidate_outputs],api_name="load_source")
        reference_preset.change(preset_reference,inputs=reference_preset,outputs=[reference,*invalidate_outputs],api_name="load_reference")
        generate.click(create,inputs=[source,reference,auto,steps,seed],outputs=[identifier,*live_outputs,*resets],
            concurrency_id="svc",concurrency_limit=1,api_name="convert")
        apply_button.click(apply,inputs=[identifier,source,reference,semitones,enabled,energy,pattern,gain,breathy_alpha],outputs=live_outputs,
            concurrency_id="svc",concurrency_limit=1,api_name="apply_controls")
        gain.release(volume,inputs=[identifier,source,reference,gain],outputs=live_outputs,api_name="set_volume")
        restore_button.click(restore,inputs=[identifier,source,reference],outputs=[*live_outputs,*resets],api_name="restore_baseline")
        for button,value in ((octave_down,-12),(one_down,-1),(zero,0),(one_up,1),(octave_up,12)):
            button.click(lambda x=value:x,outputs=semitones,queue=False,api_name=False)
        for button,value in breathy_buttons:
            button.click(lambda x=value:x,outputs=breathy_alpha,queue=False,api_name=False)
        category.change(category_changed,inputs=category,outputs=[case,control],api_name="choose_experiment").then(
            gallery_case,inputs=[case,control],outputs=[gallery_note,gallery_figure,*players],api_name=False)
        case.change(gallery_case,inputs=[case,control],outputs=[gallery_note,gallery_figure,*players],api_name="load_experiment")
        control.change(gallery_case,inputs=[case,control],outputs=[gallery_note,gallery_figure,*players],api_name=False)
    app.queue(default_concurrency_limit=1,max_size=12)
    return app,engine,catalog


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device",default="cuda:0")
    p.add_argument("--host",default="127.0.0.1")
    p.add_argument("--port",type=int,default=7861)
    a = p.parse_args()
    os.chdir(PROJECT_ROOT)
    logging.basicConfig(level=logging.INFO,format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    app,_,_ = build_app(a.device)
    app.launch(server_name=a.host,server_port=a.port,share=False,inbrowser=False,
        allowed_paths=[str(CACHE),str(ASSETS/"media"),str(ROOT/"demo/outputs")],max_file_size="100mb",
        show_error=False,show_api=False)


if __name__=="__main__":
    main()
