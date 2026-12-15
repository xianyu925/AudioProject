"""Audit the data split, extracted directions, outputs and embedded audition media."""
import base64
from collections import defaultdict
from html.parser import HTMLParser
import io
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from experiments.style_bank.prepare import RUN,TECHNIQUES
from experiments.style_bank.run import balanced_centroid
from experiments.style_vector.style_utils import inject,save_json,sha256
import numpy as np
import soundfile as sf
import torch


class Page(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=False)
        self.players=[];self.images=[];self.in_media=False;self.media_text=[]
    def handle_starttag(self,tag,attrs):
        attrs=dict(attrs)
        if tag=='audio':self.players.append(attrs['data-media'])
        if tag=='img':self.images.append(attrs['src'])
        if tag=='script' and attrs.get('id')=='media':self.in_media=True
    def handle_endtag(self,tag):
        if tag=='script':self.in_media=False
    def handle_data(self,data):
        if self.in_media:self.media_text.append(data)


def main():
    m=json.loads((RUN/'manifest.json').read_text());clips=m['clips']
    assert len(m['styles'])==16
    features={i:torch.load(RUN/'features'/(i+'.pt'),map_location='cpu',weights_only=True) for i in clips}
    bank=torch.load(RUN/'style_bank.pt',map_location='cpu',weights_only=True)
    assert bank['manifest_sha256']==sha256(RUN/'manifest.json')
    training=set()
    for style_id,style in m['styles'].items():
        if style['kind']!='paired':continue
        by_song=defaultdict(list)
        for pair in style['pairs']:
            a,b=clips[pair['positive']],clips[pair['negative']]
            assert a['singer']==b['singer'] and a['song']==b['song'] and a['lyrics']==b['lyrics']
            key=style_id.removeprefix('tech_')
            assert a['ratios'][key]>=style['threshold'] and b['ratios'][key]<=.15
            training.update((a['id'],b['id']))
            by_song[a['singer'],a['song']].append(features[a['id']]['embedding']-features[b['id']]['embedding'])
        by_singer=defaultdict(list)
        for (singer,song),values in by_song.items():by_singer[singer].append(torch.stack(values).mean(0))
        wanted=torch.stack([torch.stack(v).mean(0) for v in by_singer.values()]).mean(0)
        assert torch.allclose(wanted,bank['directions'][style_id],atol=1e-6)
    for family,definition in m['families'].items():
        centers={value:balanced_centroid(ids,clips,features) for value,ids in definition['pools'].items()}
        training.update(i for ids in definition['pools'].values() for i in ids)
        common=set.intersection(*(set(item[1]) for item in centers.values()))
        for style_id,style in m['styles'].items():
            if style['family']!=family:continue
            if definition['kind']=='within_singer_unpaired':
                differences=[centers[style['value']][1][s]-torch.stack([c[1][s] for c in centers.values()]).mean(0) for s in sorted(common)]
                wanted=torch.stack(differences).mean(0)
            else:
                wanted=centers[style['value']][0]-torch.stack([c[0] for c in centers.values()]).mean(0)
            assert torch.allclose(wanted,bank['directions'][style_id],atol=1e-6)
        assert torch.allclose(torch.stack([bank['directions'][i] for i,s in m['styles'].items() if s['family']==family]).sum(0),torch.zeros(192),atol=1e-5)
    assert all(clips[i]['split']=='extraction' for i in training)
    extraction_songs={clips[i]['song'] for i in training}
    for style in m['styles'].values():
        for key in ('example_positive','example_negative'):
            assert style[key] not in training and clips[style[key]]['song'] not in extraction_songs
    for i,c in clips.items():
        assert sha256(ROOT/c['path'])==c['sha256']==features[i]['input_sha256']
        assert features[i]['campplus_sha256']==bank['campplus_sha256']
    spec=json.loads((RUN/'spec.json').read_text())
    for relative,wanted in spec['code_sha256'].items():
        assert sha256(ROOT/relative)==wanted==sha256(RUN/'code'/relative)
    rows=[]
    for path in sorted((RUN/'records').rglob('*.json')):rows.extend(json.loads(path.read_text())['records'])
    assert len(rows)==96
    for row in rows:
        path=RUN/row['audio'];assert sha256(path)==row['sha256']
        wave,sr=sf.read(path);assert sr==44100 and np.isfinite(wave).all() and np.any(wave)
        assert abs(row['input_norm_ratio']-1)<1e-5
    assert json.loads((RUN/'baseline_audit.json').read_text())['passed']
    page=Page();page.feed((RUN/'report.html').read_text())
    media=json.loads(''.join(page.media_text))
    assert len(page.players)==224 and len(page.images)==18 and set(page.players)<=media.keys()
    for key,url in media.items():
        assert url.startswith('data:audio/wav;base64,')
        data=base64.b64decode(url.split(',',1)[1]);assert __import__('hashlib').sha256(data).hexdigest()==key
        info=sf.info(io.BytesIO(data));assert info.samplerate==44100 and info.channels==1 and info.subtype=='PCM_16' and info.duration>1
    for src in page.images:assert base64.b64decode(src.split(',',1)[1]).startswith(b'\x89PNG')
    audit={'passed':True,'styles':16,'selected_audio':len(clips),'technique_pairs':108,
        'generated_audio':96,'embedded_players':len(page.players),'embedded_unique_audio':len(media),
        'embedded_figures':len(page.images),'held_out_song_leakage':False,'all_directions_reconstructed':True,
        'paired_techniques':6,'unpaired_global_labels':10,'singing_method_identity_confounded':True,
        'human_style_ratings':'pending'}
    save_json(RUN/'audit.json',audit);print(json.dumps(audit,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
