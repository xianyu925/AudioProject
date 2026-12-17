"""Local Gradio acceptance check. Reject non-loopback Python socket connections."""
import ipaddress
import os
from pathlib import Path
import runpy
import sys


def local_only(event, args):
    if event == "socket.connect":
        addr = args[1]
        if isinstance(addr, tuple) and addr[0] != "localhost":
            if not ipaddress.ip_address(addr[0]).is_loopback:
                raise PermissionError(f"Offline test blocked {addr}")


def check(source, target, backing):
    import json
    import numpy as np
    import soundfile as sf
    from scipy.signal import resample_poly
    from gradio_client import Client, handle_file
    root = Path("outputs/offline_check").resolve()
    root.mkdir(exist_ok=True, parents=True)
    sr = 44100
    def audio(path):
        x, rate = sf.read(path, always_2d=True)
        return resample_poly(x, sr, rate, axis=0)
    x = audio(source).mean(1)
    music = audio(backing)
    n = min(sr*9,len(music),len(x))
    i = np.argmax([np.std(x[j:j+n]) for j in range(0,len(x)-n+1,sr)])
    x = x[i*sr:i*sr+n]
    x = .09*x/np.std(x)
    mix = x[:,None]+.08*music[:n]/np.std(music[:n])
    for name, wave in [('clean',x),('mix',mix)]:
        sf.write(root/(name+'.wav'),wave/max(1,np.max(abs(wave))/.95),sr)
    client = Client("http://127.0.0.1:7862",download_files=root)
    for name in ('clean','mix'):
        src, ref = handle_file(str(root/(name+'.wav'))), handle_file(target)
        song = name == 'mix'
        out = client.predict(src,ref,False,20,42,song,0,True,'auto',True,0,False,api_name='/convert')
        y,r = sf.read(out[0],always_2d=True)
        assert r==sr and np.isfinite(y).all() and .001<np.max(abs(y))<1
        assert abs(len(y)-n)<=1024 and y.shape[1]==(mix.shape[1] if song else 1)
        if song:
            assert len(y)==n
        report = client.predict(src,ref,None,api_name='/pitch_report')
        import zipfile
        with zipfile.ZipFile(report[0]) as z:
            assert 'report.html' in z.namelist() and len(z.read('frames.csv'))>1000
            assert z.testzip() is None
        import shutil
        shutil.copyfile(out[0],root/(name+'_converted.wav'))
        shutil.copyfile(report[0],root/(name+'_report.zip'))
        print(name, y.shape, json.loads(Path(out[2]).read_text(encoding='utf8')).get('separator'), 'PASS',flush=True)


if __name__ == '__main__':
    sys.addaudithook(local_only)
    os.environ.update(HF_HUB_OFFLINE="1",GRADIO_ANALYTICS_ENABLED="False",NO_PROXY="localhost,127.0.0.1")
    if len(sys.argv)==1:
        sys.argv = ["demo/app.py","--port","7862"]
        runpy.run_path(sys.argv[0],run_name="__main__")
    else:
        check(*sys.argv[1:])
