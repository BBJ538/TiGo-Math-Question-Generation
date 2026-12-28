"""Local Qwen3-8B NF4 training and independent reload check."""
import argparse
import gc
import hashlib
import json
import math
import random
import threading
import subprocess
import time
from pathlib import Path

import pilot as p
import bitsandbytes as bnb
import psutil
import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from peft import LoraConfig, get_peft_model, PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
from compare_8b import sample_vram

REPO = 'unsloth/Qwen3-8B-bnb-4bit'
BASE = p.ROOT/'models/base'/REPO.split('/')[-1]
REV = '1deaf68f694c40dbce295da300851729d759b21a'
SHA = '2d7930212c1a43efade360fa2d66cc0188ebda793b08fb4f8ec1143299147381'
CHUNK = 32
DEFAULT = p.ROOT/'experiments/qlora_8b_check'


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def monitor(stats, stop):
    process = psutil.Process()
    while not stop.is_set():
        try:
            used, _, _ = sample_vram()
            stats['card_peak_mib'] = max(stats['card_peak_mib'], used)
            if 'training_peak_mib' in stats:
                stats['training_peak_mib'] = max(stats['training_peak_mib'], used)
            stats['samples'] += 1
        except (OSError, ValueError, subprocess.SubprocessError):
            pass
        stats['max_working_set_mib'] = max(stats['max_working_set_mib'], round(process.memory_info().rss/2**20))
        stats['min_available_ram_mib'] = min(stats['min_available_ram_mib'], round(psutil.virtual_memory().available/2**20))
        stop.wait(.75)


def load_base():
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    assert digest(BASE/'model.safetensors') == SHA
    p.set_seed(p.SEED)
    base = AutoModelForCausalLM.from_pretrained(
        BASE, local_files_only=True, trust_remote_code=False, device_map={'':0},
        dtype=torch.bfloat16, attn_implementation='sdpa', use_safetensors=True)
    base.requires_grad_(False)
    base.config.use_cache = False
    assert base.config.model_type == 'qwen3' and base.is_loaded_in_4bit
    layers = [m for m in base.modules() if isinstance(m,bnb.nn.Linear4bit)]
    assert len(layers) == 36*7
    assert all(m.weight.quant_state.quant_type == 'nf4' and m.weight.quant_state.nested
               and m.weight.is_cuda and m.compute_dtype == torch.bfloat16 for m in layers)
    # Only look up frozen embeddings on the CPU. Keep both large tables BF16.
    assert not base.config.tie_word_embeddings
    base.get_input_embeddings().cpu()
    assert base.lm_head.weight.is_cuda and base.lm_head.weight.dtype == torch.bfloat16
    gc.collect()
    torch.cuda.empty_cache()
    print('Loaded',len(layers),'NF4 layers. Allocated MiB:',round(torch.cuda.memory_allocated()/2**20),flush=True)
    return base


def loss(net, row, compare=False):
    core = net.get_base_model()
    _, ids, labels = row
    x = core.get_input_embeddings()(ids).to('cuda')
    h = core.model(inputs_embeds=x, use_cache=False, return_dict=True).last_hidden_state
    # The token at position i predicts the target at i+1. Ignore the prompt.
    y = labels[0,1:].to('cuda')
    mask = y.ne(-100)
    h = h[0,:-1][mask]
    y = y[mask]

    def project(a, b):
        return F.cross_entropy(core.lm_head(a).float(), b, reduction='sum')

    # Bound the space for logits and recompute them during backward.
    pieces = []
    for a, b in zip(h.split(CHUNK), y.split(CHUNK)):
        if net.training:
            pieces.append(checkpoint(project, a, b, use_reentrant=False))
        else:
            pieces.append(project(a,b))
    value = torch.stack(pieces).sum()/len(y)
    if compare:
        standard = net(inputs_embeds=x, labels=labels.cuda(), use_cache=False).loss
        torch.testing.assert_close(value, standard, atol=2e-4, rtol=1e-4)
        print('Chunked vs standard loss:', value.item(), standard.item(),flush=True)
    return value


@torch.inference_mode()
def evaluate(net, valid, compare=False):
    net.eval()
    shortest = min(valid,key=lambda row:row[1].shape[1])[0]
    vals = {r[0]:loss(net,r,compare and r[0]==shortest).item() for r in valid}
    assert all(math.isfinite(v) for v in vals.values())
    return dict(per_question=vals, mean=sum(vals.values())/len(vals))


def epoch_batches(rows, epochs):
    for epoch in range(epochs):
        block=rows[101*epoch:101*(epoch+1)] if p.DATASET=='hunan_v004' else rows
        random.Random(p.SEED+epoch).shuffle(block)
        for i in range(0,len(block),8):
            yield epoch+1,block[i:i+8]


def run(args):
    folder = args.run.resolve()
    adapter = args.adapter.resolve() if args.adapter else folder/'adapter'
    record = folder/(args.action+'.json')
    if record.exists() or (args.action=='train' and adapter.exists()):
        raise FileExistsError('Choose --run with a new directory to keep earlier results.')
    p.DATASET = args.dataset
    mixed = args.dataset=='hunan_v004'
    if mixed:
        assert args.epochs==3 and args.adapter and folder!=DEFAULT
    tok = AutoTokenizer.from_pretrained(BASE, local_files_only=True,trust_remote_code=False)
    rows, ts = p.dataset(tok,'train')
    valid, vs = p.dataset(tok,'validation')
    prior = read(p.ROOT/('data/v004/manifest.json' if mixed else 'experiments/hunan_v002/metrics.json'))
    assert (ts,vs)==(prior['train_sha'],prior['validation_sha'])
    assert len(rows)==(303 if mixed else 101) and len(valid)==4 and len({r[0] for r in rows+valid})==len(rows)+4
    if mixed:
        meta=[json.loads(s) for s in (p.ROOT/'data/train/hunan_v004.jsonl').read_text('utf8').splitlines()]
        assert all(r['split']=='train' and not r['parent'].startswith('HN2026') for r in meta)
        assert {r['parent'] for r in meta}.isdisjoint(x[0] for x in valid)
        assert vs==read(p.ROOT/'experiments/hunan_v003/train.json')['validation_sha']
    used,total,gpu=sample_vram()
    stats=dict(start_mib=used,total_mib=total,card_peak_mib=used,samples=0,max_working_set_mib=0,
               min_available_ram_mib=round(psutil.virtual_memory().available/2**20))
    stop=threading.Event()
    watcher=threading.Thread(target=monitor,args=(stats,stop),daemon=True)
    watcher.start()
    started=time.perf_counter()
    print('Loading',REPO,gpu,stats,flush=True)
    info=dict(action=args.action,base=REPO,revision=REV,weight_sha256=SHA,train_sha=ts,dataset=p.DATASET,
              schedule='three_disjoint_blocks' if mixed else 'repeat_epochs',
              validation_sha=vs,gpu=gpu,resource_use=stats,seed=p.SEED,validation=len(valid),
              max_train_tokens=max(r[1].shape[1] for r in rows),chunk_size=CHUNK,
              embedding_device='cpu',quantization='NF4 double quantization, BF16 compute')
    try:
        base=load_base()
        info['load_and_verify_seconds']=round(time.perf_counter()-started,2)
        info['nf4_layers']=sum(isinstance(m,bnb.nn.Linear4bit) for m in base.modules())
        weight=adapter/'adapter_model.safetensors'
        if args.action=='reload':
            saved=read(folder/'train.json')
            assert saved['complete'] and saved['adapter_sha256']==digest(weight)
            net=PeftModel.from_pretrained(base,adapter,is_trainable=False,local_files_only=True)
            info['adapter_sha256']=digest(weight)
            info['reloaded']=evaluate(net,valid)
            errors=[abs(v-saved['after']['per_question'][k]) for k,v in info['reloaded']['per_question'].items()]
            info['max_loss_difference']=max(errors)
            assert max(errors)<1e-4
            print('Reload validation',info['reloaded'],'max difference',max(errors),flush=True)
        else:
            cfg=LoraConfig(r=16,lora_alpha=32,lora_dropout=.05,bias='none',target_modules=['q_proj','v_proj'],
                           task_type='CAUSAL_LM')
            net=get_peft_model(base,cfg)
            params=[v for v in net.parameters() if v.requires_grad]
            assert len(params)==144 and all(v.is_cuda and v.dtype==torch.float32 for v in params)
            assert all('lora_' in name for name,v in net.named_parameters() if v.requires_grad)
            info.update(epochs=args.epochs,train=len(rows),lr=1e-4,batch_size=1,gradient_accumulation=8,
                        validation_by_epoch=[],training_thinking=False,
                        rank=16,alpha=32,target_modules=['q_proj','v_proj'],dropout=.05,
                        trainable_parameters=sum(v.numel() for v in params),steps=[])
            info['before']=evaluate(net,valid,compare=True)
            print('Baseline',info['before'],info['trainable_parameters'],'trainable',flush=True)
            p.save(record,info)
            torch.cuda.empty_cache()
            net.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
            net.train()
            opt=torch.optim.AdamW(params,lr=info['lr'],weight_decay=.01,foreach=False)
            stats['training_peak_mib']=0
            start=time.perf_counter()
            for epoch,batch in epoch_batches(rows,args.epochs):
                opt.zero_grad(set_to_none=True)
                val=0.
                marker=params[1].detach().clone()
                for r in batch:
                    val_i=loss(net,r)/len(batch)
                    if not torch.isfinite(val_i):raise ArithmeticError(r[0])
                    val_i.backward()
                    val+=val_i.item()
                norm=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True).item()
                opt.step()
                delta=(marker-params[1].detach()).abs().max().item()
                assert norm>0 and 0<delta<math.inf
                step=dict(epoch=epoch,update=len(info['steps'])+1,ids=[r[0] for r in batch],tokens=[r[1].shape[1] for r in batch],
                          loss=val,grad_norm=norm,first_lora_B_max_delta=delta,elapsed=round(time.perf_counter()-start,2),
                          peak_mib=round(torch.cuda.max_memory_allocated()/2**20))
                info['steps'].append(step)
                print(step,'card peak',stats['card_peak_mib'],flush=True)
                if len(info['steps'])%13==0:
                    seen=[k for s in info['steps'] if s['epoch']==epoch for k in s['ids']]
                    assert len(seen)==len(set(seen))==101
                    info['validation_by_epoch'].append(evaluate(net,valid))
                    print('Validation',epoch,info['validation_by_epoch'][-1],flush=True)
                    net.train()
                p.save(record,info)
            assert len(info['steps'])==13*args.epochs
            if mixed:
                assert {k for s in info['steps'] for k in s['ids']}=={r[0] for r in rows}
            info['train_seconds']=round(time.perf_counter()-start,2)
            info['training_card_peak_mib']=stats.pop('training_peak_mib')
            net.gradient_checkpointing_disable()
            opt.zero_grad(set_to_none=True)
            info['after']=evaluate(net,valid)
            assert any(abs(info['before']['per_question'][k]-v)>1e-5 for k,v in info['after']['per_question'].items())
            net.peft_config['default'].base_model_name_or_path=REPO
            net.peft_config['default'].revision=REV
            net.save_pretrained(adapter,save_embedding_layers=False,safe_serialization=True)
            info['adapter_sha256']=digest(weight)
            info['adapter_bytes']=weight.stat().st_size
            print('Saved',adapter,info['after'],flush=True)
        info['complete']=True
    finally:
        stop.set()
        watcher.join()
        info['seconds']=round(time.perf_counter()-started,2)
        stats.update(torch_max_allocated_mib=round(torch.cuda.max_memory_allocated()/2**20),
                     torch_max_reserved_mib=round(torch.cuda.max_memory_reserved()/2**20))
        p.save(record,info)
        print('Resources',stats,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=['train','reload'])
    parser.add_argument('--run',type=Path,default=DEFAULT)
    parser.add_argument('--adapter',type=Path)
    parser.add_argument('--epochs',type=int,choices=(1,3),default=1)
    parser.add_argument('--dataset',choices=('hunan_v002','hunan_v004'),default='hunan_v002')
    run(parser.parse_args())
