"""Score generated audio against the original target reference and alpha=0."""
import argparse
import csv
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from experiments.style_bank.prepare import RUN
from experiments.style_vector.style_utils import embedding,read_excerpt,save_json,sha256
import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F


def cosine(a,b):
    return float(F.cosine_similarity(a.reshape(1,-1),b.reshape(1,-1)).clamp(-1,1).item())


def make_figure(result):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    available={f.name for f in font_manager.fontManager.ttflist}
    for name in ('Noto Sans CJK SC','Noto Sans CJK JP','WenQuanYi Micro Hei','DejaVu Sans'):
        if name in available:plt.rcParams['font.family']=name;break
    plt.rcParams['axes.unicode_minus']=False
    fig,axes=plt.subplots(1,2,figsize=(12,6))
    colors=plt.get_cmap('tab20').colors
    floor=min(0,min(row['ssim_target_min'] for row in result['rows']))
    for index,(style,label) in enumerate(result['styles'].items()):
        rows=sorted([r for r in result['rows'] if r['style_id']==style],key=lambda r:r['alpha'])
        for ax,key in zip(axes,('ssim_target_mean','ssim_baseline_mean')):
            ax.plot([r['alpha'] for r in rows],[r[key] for r in rows],marker='o',lw=1.5,
                markersize=3,color=colors[index],label=label)
    for ax,title in zip(axes,('S-SIM：输出与原始目标参考','音色保持：输出与 α=0 转换基准')):
        ax.set(xlabel='风格强度 α',ylabel='CAMPPlus 余弦相似度',title=title,
               xticks=result['alphas'],ylim=(floor,1.02),xlim=(-.15,6.15))
        ax.grid(alpha=.2)
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='lower center',ncol=8,fontsize=9)
    fig.suptitle('风格强度与音色相似度 · 每条曲线为 2 个固定样例的均值')
    fig.tight_layout(rect=(0,.12,1,.94))
    path=RUN/'figures/ssim_vs_alpha.png';path.parent.mkdir(exist_ok=True)
    fig.savefig(path,dpi=170);plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device',default='cuda:0')
    args=p.parse_args();torch.set_num_threads(3)
    spec=json.loads((RUN/'spec.json').read_text())
    manifest=json.loads((RUN/'manifest.json').read_text())
    bank=torch.load(RUN/'style_bank.pt',map_location='cpu',weights_only=True)
    from modules.campplus.DTDNN import CAMPPlus
    from hf_utils import load_custom_model_from_hf
    checkpoint=load_custom_model_from_hf('funasr/campplus','campplus_cn_common.bin',None)
    model_hash=sha256(checkpoint);assert model_hash==bank['campplus_sha256']
    device=torch.device(args.device)
    camp=CAMPPlus(feat_dim=80,embedding_size=192)
    camp.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=True))
    camp.to(device).eval().requires_grad_(False)
    sources={};features={}
    def encoded(path):
        fingerprint=sha256(path);sources[str(path.relative_to(RUN))]=fingerprint
        if fingerprint in features:return features[fingerprint]
        cache=RUN/'ssim_cache'/(fingerprint+'.pt')
        if cache.exists():
            payload=torch.load(cache,map_location='cpu',weights_only=True)
            assert payload['audio_sha256']==fingerprint and payload['campplus_sha256']==model_hash
            value=payload['embedding']
        else:
            wave=read_excerpt(path,0,sf.info(path).duration)
            value=embedding(wave,camp,device)
            cache.parent.mkdir(exist_ok=True)
            torch.save({'embedding':value,'audio_sha256':fingerprint,'campplus_sha256':model_hash},cache)
        features[fingerprint]=value
        return value
    references={};baselines={}
    for case in spec['cases']:
        folder=RUN/'audio/common'/case['case_id']
        references[case['case_id']]=encoded(folder/'natural_reference.wav')
        baselines[case['case_id']]=encoded(folder/'baseline.wav')
    records=[];maximum_baseline_difference=0.0
    for style_id,style in manifest['styles'].items():
        for case in spec['cases']:
            identifier=case['case_id'];folder=RUN/'audio/common'/identifier
            records.append({'style_id':style_id,'label':style['label'],'case_id':identifier,'alpha':0,
                'ssim_target':cosine(baselines[identifier],references[identifier]),'ssim_baseline':1.0,
                'audio':str((folder/'baseline.wav').relative_to(RUN))})
            rows=json.loads((RUN/'records'/style_id/(identifier+'.json')).read_text())['records']
            for row in rows:
                path=RUN/row['audio'];assert sha256(path)==row['sha256']
                vector=encoded(path)
                target=cosine(vector,references[identifier]);baseline=cosine(vector,baselines[identifier])
                maximum_baseline_difference=max(maximum_baseline_difference,abs(baseline-row['embedding_cosine_to_baseline']))
                records.append({'style_id':style_id,'label':style['label'],'case_id':identifier,'alpha':row['alpha'],
                    'ssim_target':target,'ssim_baseline':baseline,'audio':row['audio']})
        print('S-SIM:',style['label'],flush=True)
    assert maximum_baseline_difference<1e-4
    groups=[]
    for style_id,style in manifest['styles'].items():
        for alpha in (0,2,4,6):
            subset=[r for r in records if r['style_id']==style_id and r['alpha']==alpha]
            assert len(subset)==2
            group={'style_id':style_id,'label':style['label'],'alpha':alpha,'cases':len(subset)}
            for metric in ('ssim_target','ssim_baseline'):
                values=[r[metric] for r in subset]
                group.update({metric+'_mean':float(np.mean(values)),metric+'_min':min(values),metric+'_max':max(values)})
            groups.append(group)
    result={'schema':1,'speaker_encoder':'CAMPPlus','campplus_sha256':model_hash,
        'definitions':{'target':'cos(E(output), E(original natural target reference))',
                       'baseline':'cos(E(output at alpha), E(output at alpha=0))'},
        'source':'precomputed GTSinger style-bank experiment; two fixed conversion pairs',
        'alphas':[0,2,4,6],'cases':2,'styles':{k:s['label'] for k,s in manifest['styles'].items()},
        'rows':groups,'encoder_also_used_for_style_extraction':True,
        'raw_audio_scored':True,'human_style_ratings':'not measured by S-SIM'}
    save_json(RUN/'ssim_summary.json',result)
    for name,rows in (('ssim_per_pair.csv',records),('ssim_summary.csv',groups)):
        with (RUN/name).open('w',newline='') as file:
            writer=csv.DictWriter(file,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    save_json(RUN/'ssim_provenance.json',{'generator_spec_sha256':sha256(RUN/'spec.json'),
        'code_sha256':sha256(__file__),'embedding_helper_sha256':sha256(ROOT/'experiments/style_vector/style_utils.py'),
        'campplus_sha256':model_hash,'audio_sha256':sources,
        'baseline_score_max_abs_difference_from_original':maximum_baseline_difference,
        'unique_audio_embeddings':len(features),'per_pair_rows':len(records),'summary_rows':len(groups)})
    make_figure(result)
    print('Saved:',RUN/'ssim_summary.json',flush=True)


if __name__=='__main__':main()
