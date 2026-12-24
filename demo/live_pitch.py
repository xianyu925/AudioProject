"""Offline F0 overlay for two RMVPE tracks at the same 10 ms frame rate."""
import numpy as np


def overlay(source, output, shift, song):
    a, b = [np.asarray(v, dtype=float).ravel() for v in (source, output)]
    n = min(len(a), len(b))
    a, b = a[:n], b[:n]
    valid = lambda x: np.isfinite(x) & (x > 1)
    va, vb = valid(a), valid(b)
    both = va & vb
    if not n or not (va | vb).any():
        return "<p>未检测到有效音高，请检查输入人声。</p>"
    top = max(200, int(np.ceil(max(a[va].max(initial=0), b[vb].max(initial=0))/100))*100)
    width = max(530, int(n*.88))
    dx = width/max(1,n-1)
    def curve(values, mask, color, weight):
        parts = []
        last = -2
        for i in np.flatnonzero(mask):
            x, y = 50+i*dx, 190-166*values[i]/top
            if i != last+1:
                parts.append(f'M{x:.2f},{y:.2f}h0.1')
            else:
                parts.append(f'L{x:.2f},{y:.2f}')
            last = i
        return f'<path d="{"".join(parts)}" fill="none" stroke="{color}" stroke-width="{weight}" stroke-linecap="round" stroke-linejoin="round"/>'
    grid = []
    for i in range(5):
        y = 190-166*i/4
        grid.append(f'<path d="M50 {y}h{width}" stroke="#d9e3ea"/><text x="42" y="{y+4}" text-anchor="end">{top*i//4}</text>')
    step = max(1, int(np.ceil(n/800)))
    for i in range(0,n,step*100):
        x = 50+i*dx
        grid.append(f'<text x="{x}" y="211" text-anchor="middle">{i/100:g}s</text>')
    summary = "没有共同有声帧"
    if both.any():
        errors = 1200*np.log2(b[both]/a[both])-100*shift
        summary = f'F0 RMSE {np.sqrt(np.mean(errors**2)):.1f} 音分'
    before = "分离主唱" if song else "原唱"
    return f"""<div style="border:1px solid #d8e3ea;border-radius:14px;background:white;color:#24384a;padding:12px;line-height:1.7">
    <b>转换前后 F0 对齐</b>　<span style="color:#087c83">━ 转换前 · {before}</span>　<span style="color:#b23c12">━ 转换后 · 当前人声</span>
    <div style="overflow-x:auto"><svg role="img" aria-label="按时间对齐的转换前后基频曲线" viewBox="0 0 {width+80} 224" style="display:block;width:100%;min-width:{int((width+80)*.75)}px" fill="#526579" font-size="13">
    <text x="8" y="14">Hz</text>{"".join(grid)}
    {curve(a,va,"#11999c",4.3)}{curve(b,vb,"#cf481a",2)}</svg></div>
    <b>{summary}</b>　清浊不一致 {np.mean(va!=vb):.1%}　移调 {shift:+g} 半音
    <div style="font-size:12px;color:#526579">RMVPE 每 10 ms 测量一次独立人声。断线表示未检测到音高。曲线保留实际音高，误差按设定移调校正，仅统计共同有声帧。</div></div>"""
