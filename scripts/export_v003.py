"""Lossless GGUF LoRA export for the local Qwen3-8B. Requires gguf==0.19.0."""
import hashlib
import json
from pathlib import Path
import re
import sys
import numpy as np
from safetensors import safe_open

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'.qa/ggufdeps'))
import gguf

ADAPTER = ROOT/'models/adapters/TiGo-Math-ZK-8B-v0.03'


def convert(folder, dst):
    cfg = json.loads((folder/'adapter_config.json').read_text('utf8'))
    assert cfg['base_model_name_or_path']=='unsloth/Qwen3-8B-bnb-4bit'
    assert cfg['r']==16 and cfg['lora_alpha']==32 and not cfg['use_rslora']
    assert not cfg['use_dora'] and cfg['bias']=='none' and not cfg['fan_in_fan_out']
    tensors={}
    with safe_open(folder/'adapter_model.safetensors',framework='np') as src:
        for key in src.keys():
            layer,proj,part=re.fullmatch(
                r'base_model\.model\.model\.layers\.(\d+)\.self_attn\.([qv])_proj\.lora_([AB])\.weight',key).groups()
            assert 0<=int(layer)<36
            t=src.get_tensor(key)
            assert t.dtype==np.float32 and np.isfinite(t).all() and np.any(t)
            assert t.shape==((16,4096) if part=='A' else (4096 if proj=='q' else 1024,16))
            tensors[f'blk.{layer}.attn_{proj}.weight.lora_{part.lower()}']=t
    assert len(tensors)==144 and sum(t.size for t in tensors.values())==7667712
    if not dst.exists():
        writer=gguf.GGUFWriter(dst,'qwen3')
        writer.add_type('adapter')
        writer.add_name('TiGo Math ZK Qwen3 8B '+folder.name.split('-')[-1])
        writer.add_string('adapter.type','lora')
        writer.add_float32('adapter.lora.alpha',float(cfg['lora_alpha']))
        writer.add_file_type(0)
        for name,t in tensors.items():
            writer.add_tensor(name,t)
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
        writer.close()
    r=gguf.GGUFReader(str(dst))
    assert r.get_field('general.architecture').contents()=='qwen3'
    assert r.get_field('adapter.lora.alpha').contents()==32
    assert {t.name for t in r.tensors}==set(tensors)
    assert all(np.array_equal(t.data,tensors[t.name]) for t in r.tensors)
    print('Verified all adapter matrices:',dst,hashlib.sha256(dst.read_bytes()).hexdigest())


if __name__=='__main__':
    record=json.loads((ROOT/'experiments/hunan_v003/train.json').read_text('utf8'))
    assert record['complete'] and record['epochs']==3
    assert hashlib.sha256((ADAPTER/'adapter_model.safetensors').read_bytes()).hexdigest()==record['adapter_sha256']
    convert(ADAPTER,ADAPTER/'TiGo-v0.03-f32.gguf')
