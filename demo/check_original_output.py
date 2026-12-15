"""Compare upstream and integrated generation sample-for-sample at BF16."""
import argparse
import ast
from contextlib import contextmanager
import json
from pathlib import Path
import subprocess
import sys
from types import MethodType

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import torch
import demo.backend as backend
import modules.flow_matching as flow
from demo.styles import DEFAULT_STYLE

BASE = "e6309a5e98168b4e4c555bb291b1144a592fac51"


def load_method(source, class_name, method, namespace):
    cls = next(n for n in ast.parse(source).body if isinstance(n,ast.ClassDef) and n.name == class_name)
    node = next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name == method)
    module = ast.fix_missing_locations(ast.Module(body=[node],type_ignores=[]))
    scope=dict(namespace)
    exec(compile(module,'upstream:'+class_name+'.'+method,'exec'),scope)
    return scope[method]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',required=True)
    p.add_argument('--reference',required=True)
    p.add_argument('--original-backend',type=Path)
    p.add_argument('--original-flow',type=Path)
    p.add_argument('--out',type=Path,default=ROOT/'demo/outputs/original-output-check')
    a=p.parse_args()
    def original_file(path,relative):
        return path.read_text(encoding='utf-8') if path else subprocess.check_output(
            ['git','show',BASE+':'+relative],cwd=ROOT).decode('utf-8')
    original=load_method(original_file(a.original_backend,'demo/backend.py'),'StudioEngine','synthesize',backend.__dict__)
    original_cfm=load_method(original_file(a.original_flow,'modules/flow_matching.py'),'BASECFM','inference',flow.__dict__)
    engine=backend.StudioEngine(output_dir=a.out)
    assert engine.device.type == 'cuda', 'Upstream BF16 synthesis comparison requires CUDA'
    a.out.mkdir(parents=True,exist_ok=True)
    identifier,*_=engine.create(a.source,a.reference,False,20,42)
    session=engine._get(identifier)
    cfm=engine.models()[0].cfm
    integrated_cfm=cfm.inference
    @contextmanager
    def original_precision(device):
        with torch.autocast('cuda',dtype=torch.bfloat16):
            yield
    saved_context=backend.inference_context
    rows=[]
    try:
        backend.inference_context=original_precision
        for name,controls in [
            ('baseline',(0,False,0,'均匀',0,None)),
            ('style_alpha_2',(0,False,0,'均匀',2,DEFAULT_STYLE)),
            ('pitch_style_energy',(1,True,3,'均匀',2,'tech_falsetto')),
        ]:
            cfm.inference=MethodType(original_cfm,cfm)
            expected=original(engine,session,*controls)
            cfm.inference=integrated_cfm
            observed=engine._synthesize_original(session,*controls)
            exact=np.array_equal(expected,observed)
            row={'case':name,'samples':len(expected),'exact_equal':exact,
                 'max_absolute_difference':float(np.max(np.abs(expected-observed)))}
            rows.append(row)
            print(json.dumps(row),flush=True)
            assert exact,row
    finally:
        backend.inference_context=saved_context
        cfm.inference=integrated_cfm
    result={'status':'passed','base_commit':BASE,'comparison_precision':'BF16 on both paths',
            'upstream_backend_and_cfm':'loaded from original commit','cases':rows}
    (a.out/'checks.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__ == '__main__':
    main()
