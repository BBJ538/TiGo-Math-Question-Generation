"""Verify TiGo v0.03 sample coverage, saved adapter and matched test records."""
import json
import hashlib
import math
from collections import Counter
from pathlib import Path
import argparse
import numpy as np
from safetensors import safe_open
from check_4b import reference
from sympy import Rational

ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'experiments/hunan_v003'
ADAPTER=ROOT/'models/adapters/TiGo-Math-ZK-8B-v0.03'


def read(p):
    return json.loads(p.read_text(encoding='utf8'))


def sha(p):
    with p.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def check_training():
    t=read(RUN/'train.json')
    r=read(RUN/'reload.json')
    assert r['complete'] and t['complete'] and t['epochs']==3
    assert t['before']['mean']==read(ROOT/'experiments/qlora_8b_check/train.json')['before']['mean']
    assert t['adapter_sha256']==r['adapter_sha256']==sha(ADAPTER/'adapter_model.safetensors')
    cfg=read(ADAPTER/'adapter_config.json')
    assert cfg['base_model_name_or_path']==t['base'] and cfg['revision']==t['revision']
    assert t['trainable_parameters']==7667712
    sets={}
    for folder in ('train','validation'):
        p=ROOT/f'data/{folder}/hunan_v002.jsonl'
        assert sha(p)==t[folder+'_sha']==r[folder+'_sha']
        sets[folder]=Counter(json.loads(line)['id'] for line in p.read_text('utf8').splitlines())
    assert len(sets['train'])==101 and len(sets['validation'])==4
    assert not sets['train'] & sets['validation']
    assert len(t['steps'])==39 and len(t['validation_by_epoch'])==3
    for epoch in range(1,4):
        steps=[s for s in t['steps'] if s['epoch']==epoch]
        assert [len(s['ids']) for s in steps]==[8]*12+[5]
        assert all(math.isfinite(s['loss']) and 0<s['grad_norm']<math.inf and
                   0<s['first_lora_B_max_delta']<math.inf for s in steps)
        assert Counter(k for s in steps for k in s['ids'])==sets['train']
    assert t['validation_by_epoch'][-1]==t['after']
    assert set(r['reloaded']['per_question'])==set(sets['validation'])
    assert r['max_loss_difference']<1e-4
    with safe_open(ADAPTER/'adapter_model.safetensors',framework='np') as f:
        assert len(f.keys())==144
        assert all(np.isfinite(f.get_tensor(k)).all() and np.any(f.get_tensor(k)) for k in f.keys())
        assert sum(f.get_tensor(k).size for k in f.keys())==t['trainable_parameters']
    print('PASS: 101 unique questions per epoch, 39 updates, 144 adapter tensors, independent reload')
    print('Validation losses:',[t['before']['mean']]+[v['mean'] for v in t['validation_by_epoch']])
    print('Seconds incl. intermediate evaluations:',t['train_seconds'],'Resources:',t['resource_use'])
    print('Max reload difference:',r['max_loss_difference'])


def check_probes():
    names=('base_normal','v003_normal','base_thinking','v003_thinking')
    groups={k:read(RUN/f'probes/{k}.json') for k in names}
    common=groups['base_normal']
    for k,g in groups.items():
        think=k.endswith('_thinking')
        tuned=k.startswith('v003')
        prior=read(ROOT/'experiments/parabola_8b'/('thinking_7680.json' if think else 'control_7680.json'))
        assert g['thinking']==think and g['lora_scale']==int(tuned)
        assert g['adapter_sha256']==(sha(ADAPTER/'TiGo-v0.03-f32.gguf') if tuned else None)
        assert all(common[attr]==g[attr] for attr in ['server_sha256','base_sha256','gpu','model','system','options'])
        assert g['system']==prior['system'] and g['options']==prior['options']
        out=g['outputs']
        assert len(out)==3
        assert [o['prompt'] for o in out]==[o['prompt'] for o in prior['outputs']]
        assert [o['input_sha256'] for o in out]==[o['input_sha256'] for o in groups['base_'+k.split('_')[1]]['outputs']]
        assert [o['prompt_tokens'] for o in out]==[o['prompt_tokens'] for o in prior['outputs']]
        assert all(o['thinking_detected']==think for o in out)
        assert all(o['response'].strip() or o['stop_type']=='limit' for o in out)
        assert all(0<o['tokens']<=g['options']['num_predict'] and '<think>' not in o['response'] for o in out)
        print(k,'time',round(sum(o['seconds'] for o in out),2),'per question',
              [(o['tokens'],o['seconds'],o['stopped'],o['thinking_detected']) for o in out])
        if not tuned:
            print('Matches earlier Ollama outputs:',[o['response'].strip()==prev['response'].strip()
                  for o,prev in zip(out,prior['outputs'])])
    assert reference(-2,3,3)[2:]==(Rational(3,2),Rational(21,8),Rational(27,16))
    assert reference(-1,2,3)[2:]==(1,3,Rational(3,2))
    assert reference(-1,3,3)[2:]==(Rational(3,2),Rational(15,4),Rational(27,8))
    print('PASS: common inference model, prompts, decoding settings, adapter hashes and reference for question 3')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--training-only',action='store_true')
    args=parser.parse_args()
    check_training()
    if not args.training_only:
        check_probes()
