"""hunan_v005 独立训练 / 重载 / 导出入口。

不修改 scripts/verify_8b_qlora.py（v0.04 入口）。复用它的基座加载、分块损失与
验证函数；训练调度、计数断言与验证集全部按 hunan_v005 重算。

调度：120 条训练任务，单批 1、累积 8，每轮 15 次更新，跑 3 轮共 45 次更新，
每轮末在 27 条验证任务上评估一次。三轮数据相同但每轮独立打乱，属 repeat_epochs。
"""
import argparse
import hashlib
import json
import math
import threading
import time
from pathlib import Path

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoTokenizer

import pilot as p
import verify_8b_qlora as core
from compare_8b import sample_vram

ROOT = core.p.ROOT
RUN = ROOT / 'experiments/hunan_v005/chain_steps_328x1'
ADAPTER = ROOT / 'models/adapters/TiGo-Math-ZK-8B-v0.09'
MANIFEST = ROOT / 'data/v005/manifest.json'
ACCUM = 8


def read(path):
    return json.loads(path.read_text('utf8'))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def batches(rows, epochs, expected):
    assert len(rows) == expected
    for epoch in range(epochs):
        block = list(rows)
        import random
        random.Random(p.SEED + epoch).shuffle(block)
        for i in range(0, len(block), ACCUM):
            yield epoch + 1, block[i:i + ACCUM]


def run(action, epochs, *, dataset='hunan_v005', folder=RUN, adapter=ADAPTER, manifest_path=MANIFEST):
    p.DATASET = dataset
    record = folder / (action + '.json')
    if record.exists():
        raise FileExistsError(f'{record} 已存在，换新的 run 目录以保留历史')
    if action == 'train' and adapter.exists():
        raise FileExistsError(f'{adapter} 已存在，先备份或换目录')
    manifest = read(manifest_path)
    tok = AutoTokenizer.from_pretrained(core.BASE, local_files_only=True, trust_remote_code=False)
    rows, ts = p.dataset(tok, 'train')
    valid, vs = p.dataset(tok, 'validation')
    assert (ts, vs) == (manifest['train_sha'], manifest['validation_sha']), '数据已变，先重建并重跑基线'
    train_rows, valid_rows = manifest['train'], manifest['validation']
    steps_per_epoch = math.ceil(train_rows / ACCUM)
    assert len(rows) == train_rows and len(valid) == valid_rows
    assert {r[0] for r in rows}.isdisjoint(r[0] for r in valid)
    assert all(r[1].shape[1] <= 1024 for r in rows + valid)
    used, total, gpu = sample_vram()
    stats = dict(start_mib=used, total_mib=total, card_peak_mib=used, samples=0,
                 max_working_set_mib=0,
                 min_available_ram_mib=round(__import__('psutil').virtual_memory().available / 2**20))
    stop = threading.Event()
    watcher = threading.Thread(target=core.monitor, args=(stats, stop), daemon=True)
    watcher.start()
    started = time.perf_counter()
    info = dict(action=action, base=core.REPO, revision=core.REV, weight_sha256=core.SHA,
                dataset=dataset, train_sha=ts, validation_sha=vs, gpu=gpu,
                resource_use=stats, seed=p.SEED, validation=len(valid), train=len(rows),
                schedule='repeat_epochs', epochs=epochs, steps_per_epoch=steps_per_epoch,
                lr=1e-4, batch_size=1, gradient_accumulation=ACCUM, rank=16, alpha=32,
                target_modules=['q_proj', 'v_proj'], dropout=.05, training_thinking=False,
                max_train_tokens=max(r[1].shape[1] for r in rows), chunk_size=core.CHUNK,
                embedding_device='cpu', quantization='NF4 double quantization, BF16 compute')
    try:
        base = core.load_base()
        info['load_and_verify_seconds'] = round(time.perf_counter() - started, 2)
        import bitsandbytes as bnb
        info['nf4_layers'] = sum(1 for m in base.modules() if isinstance(m, bnb.nn.Linear4bit))
        if action == 'train':
            cfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=.05, bias='none',
                             target_modules=['q_proj', 'v_proj'], task_type='CAUSAL_LM')
            net = get_peft_model(base, cfg)
            params = [v for v in net.parameters() if v.requires_grad]
            assert len(params) == 144 and all(v.is_cuda and v.dtype == torch.float32 for v in params)
            info['trainable_parameters'] = sum(v.numel() for v in params)
            info['validation_by_epoch'] = []
            info['steps'] = []
            info['before'] = core.evaluate(net, valid, compare=True)
            print('Baseline', info['before'], info['trainable_parameters'], 'trainable', flush=True)
            p.save(record, info)
            torch.cuda.empty_cache()
            net.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
            net.train()
            opt = torch.optim.AdamW(params, lr=info['lr'], weight_decay=.01, foreach=False)
            stats['training_peak_mib'] = 0
            start = time.perf_counter()
            for epoch, batch in batches(rows, epochs, train_rows):
                opt.zero_grad(set_to_none=True)
                value = 0.
                marker = params[1].detach().clone()
                for r in batch:
                    li = core.loss(net, r) / len(batch)
                    if not torch.isfinite(li):
                        raise ArithmeticError(r[0])
                    li.backward()
                    value += li.item()
                norm = torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True).item()
                opt.step()
                delta = (marker - params[1].detach()).abs().max().item()
                assert norm > 0 and 0 < delta < math.inf
                step = dict(epoch=epoch, update=len(info['steps']) + 1, ids=[r[0] for r in batch],
                            tokens=[r[1].shape[1] for r in batch], loss=value, grad_norm=norm,
                            first_lora_B_max_delta=delta, elapsed=round(time.perf_counter() - start, 2),
                            peak_mib=round(torch.cuda.max_memory_allocated() / 2 ** 20))
                info['steps'].append(step)
                print(step, 'card peak', stats['card_peak_mib'], flush=True)
                if len(info['steps']) % steps_per_epoch == 0:
                    seen = [k for s in info['steps'] if s['epoch'] == epoch for k in s['ids']]
                    assert len(seen) == len(set(seen)) == train_rows, (epoch, len(seen))
                    info['validation_by_epoch'].append(core.evaluate(net, valid))
                    print('Validation', epoch, info['validation_by_epoch'][-1], flush=True)
                    net.train()
                p.save(record, info)
            assert len(info['steps']) == steps_per_epoch * epochs
            assert {k for s in info['steps'] for k in s['ids']} == {r[0] for r in rows}
            assert {s['epoch'] for s in info['steps']} == set(range(1, epochs + 1))
            info['train_seconds'] = round(time.perf_counter() - start, 2)
            info['training_card_peak_mib'] = stats.pop('training_peak_mib')
            net.gradient_checkpointing_disable()
            opt.zero_grad(set_to_none=True)
            info['after'] = core.evaluate(net, valid)
            assert any(abs(info['before']['per_question'][k] - v) > 1e-5
                       for k, v in info['after']['per_question'].items())
            net.peft_config['default'].base_model_name_or_path = core.REPO
            net.peft_config['default'].revision = core.REV
            net.save_pretrained(adapter, save_embedding_layers=False, safe_serialization=True)
            weight = adapter / 'adapter_model.safetensors'
            info['adapter_sha256'] = digest(weight)
            info['adapter_bytes'] = weight.stat().st_size
            print('Saved', adapter, info['after'], flush=True)
        elif action == 'reload':
            saved = read(folder / 'train.json')
            weight = adapter / 'adapter_model.safetensors'
            assert saved['complete'] and saved['adapter_sha256'] == digest(weight)
            net = PeftModel.from_pretrained(base, adapter, is_trainable=False, local_files_only=True)
            info['adapter_sha256'] = digest(weight)
            info['reloaded'] = core.evaluate(net, valid)
            errors = [abs(v - saved['after']['per_question'][k])
                      for k, v in info['reloaded']['per_question'].items()]
            info['max_loss_difference'] = max(errors)
            assert max(errors) < 1e-4
            print('Reload validation', info['reloaded'], 'max difference', max(errors), flush=True)
        elif action == 'export':
            info['adapter_sha256'] = digest(adapter / 'adapter_model.safetensors')
            from export_v003 import convert
            version = adapter.name.split('-')[-1]
            target = adapter / f'TiGo-{version}-f32.gguf'
            convert(adapter, target)
            info['gguf'] = target.name
            info['gguf_sha256'] = digest(target)
        else:
            raise SystemExit(action)
        info['complete'] = True
    finally:
        stop.set()
        watcher.join()
        info['seconds'] = round(time.perf_counter() - started, 2)
        stats.update(torch_max_allocated_mib=round(torch.cuda.max_memory_allocated() / 2**20),
                     torch_max_reserved_mib=round(torch.cuda.max_memory_reserved() / 2**20))
        folder.mkdir(parents=True, exist_ok=True)
        p.save(record, info)
        print('Resources', stats, flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('action', choices=['train', 'reload', 'export'])
    ap.add_argument('--epochs', type=int, default=3, choices=(1, 2, 3))
    args = ap.parse_args()
    run(args.action, args.epochs)
