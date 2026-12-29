"""Rebuild paired tables and validate archived responses without any inference/API calls."""
from score020 import *
from extra020 import selected,subset
from check_v014 import records
from tally_v014 import OLD as PAST
from train020 import verify_data
from import_v013 import read
from collections import Counter
import math
NAMES={'old09':'v0.09 旧 D','D09':'v0.09 新 D','C09':'v0.09 C','D20':'v0.20 新 D','C20':'v0.20 C','old20':'v0.20 旧 D'}
ORDER=['C09','old09','D09','C20','old20','D20']
def check_weights():
    from export_v003 import convert
    from safetensors.numpy import load_file
    import numpy as np
    meta=verify_data()
    t,r,e=[load(RUN/(n+'.json')) for n in ('train','reload','export')]
    assert all(v['complete'] for v in [t,r,e])
    assert t['load_source']==sha(OLD.parent/'adapter_model.safetensors')
    assert t['adapter_sha256']==e['adapter_sha256']==r['adapter_sha256']==sha(AD/'adapter_model.safetensors')
    assert t['validation_sha']==meta['validation_sha']==r['validation_sha'] and t['train_sha']==meta['train_sha']
    assert r['max_loss_difference']<1e-4 and e['gguf_sha256']==sha(W)
    assert len(t['steps'])==24 and t['trainable_parameters']==7667712
    ids=[z['id'] for z in read(TRAIN)]
    random.Random(2023).shuffle(ids)
    for i,v in enumerate(t['steps'],1):
        assert v==load(RUN/'updates'/f'{i:02}.json')
        assert v['update']==i and v['delta']>0 and v['grad_norm']>0 and math.isfinite(v['loss'])
        assert v['ids']==ids[8*i-8:8*i]
    a,b=[load_file(d/'adapter_model.safetensors') for d in [OLD.parent,AD]]
    assert a.keys()==b.keys() and len(a)==144 and all(np.any(a[k]!=b[k]) for k in a)
    convert(AD,W)
    print('Weights and all batches verified')
    valid=read(VALID)
    diff=[t['before']['per_question'][x['id']]-t['after']['per_question'][x['id']] for x in valid]
    print('Improved validation',sum(z>0 for z in diff),'of',len(diff))
    return t
def display(s):return '、'.join(s) or '无'
def table(rows):
    return '\n'.join('|'+'|'.join(map(str,r))+'|' for r in [rows[0],['---']*len(rows[0]),*rows[1:]])
def save(name,rows):put(ROOT/'reports'/('v0.20'+name+'.md'),'\n\n'.join(rows)+'\n')
def detail(R):
    block=[['方案','主测 / 100','双问 / 50','联合要求 / 30','开放 / 20','不同题干','关系分类','输出 tokens','推理秒数']]
    for n in ORDER:
        z=R['stats'][n]
        block.append([NAMES[n]]+[z[x] for x in ('main','paired','hold','open','unique','types','tokens','seconds')])
    doc=['# v0.20 配对计分表','[实验报告](v0.20训练与对照.md) · [标准](v0.20测评标准.md) · [结构化原答](v0.20结构记录.md) · [纯模型与四组补测](v0.20自由文本复核.md)',table(block),
    '每个方案各 140 次独立请求，100 次主测及 20 次双设计，双设计的第二次输入包含该方案的首次字段。不同题干和关系分类只统计主测通过项，前者按题干原文，后者按题类与预设的数学关系分组。时间只含本机生成。']
    for key in ['by','open_by']:
        doc+=['## '+('主测分类，每类 20 条' if key=='by' else '开放设计，每类 4 条'),table([['方案',*FAM]]+[[NAMES[n],*R['stats'][n][key]] for n in ORDER])]
    doc+=['## 主测逐项变化','进退按单条列示。另把每对同义请求合并，按每对净变化的方向做双侧精确符号检验，忽略持平。题型相近且多次比较，p 值仅供探索。']
    for k,v in R['changes'].items():
        x,y=k.split('-')
        doc+=['### '+NAMES[x]+' → '+NAMES[y],f"新增通过 {len(v['gain'])} 条（{display(v['gain'])}）。丢失 {len(v['loss'])} 条（{display(v['loss'])}）。按对统计，改善 {v['up']} 对，退步 {v['down']} 对，p = {v['sign_p']}。"]
    doc+=['## 分项结果','★ 为新增训练未明确要求的联合条件。同一条件两种说法相邻。开放题须两次都通过并改变核心关系。']
    scores=[['编号','请求']+[NAMES[x] for x in ORDER]]
    full=['# v0.20 结构化命题记录','[计分表](v0.20配对计分表.md) · [试验报告](v0.20训练与对照.md)','以下为模型字段及程序实际生成的结果。O 组各有两次设计，重复关系的单题可成立，但组合不通过。']
    for idx,t in enumerate(questions()):
        scores.append([t['qid']+('★' if t['hold'] else ''),t['text']]+['✓' if R['details'][n][idx]['ok'] else '×' for n in ORDER])
        full+=['## '+t['qid']+'　'+FAM[t['f']],t['text']]
        for n in ORDER:
            d=R['details'][n][idx]
            full+=['### '+NAMES[n]+'　'+('通过' if d['ok'] else d['reason'])]
            for j in range(1,3 if idx>=100 else 2):
                rec=load(rawfile(n,t,j));v=rec['result']
                out=rec['response']
                if v['pass_math']:
                    item=v['item'];out+='\n'+item['stem']+'\n'+item['solution']+'\n'+item['answer']
                else:out+='\n未交付。'+v['reason']
                full+=['~~~~text\n'+out+'\n~~~~']
    doc+=[table(scores)]
    save('配对计分表',doc);save('结构记录',full)
def freeform(R):
    reg=load(RUN/'history/v020_normal.json')
    marks=(D/'history.txt').read_text('utf8').strip().splitlines()
    assert len(marks)==len(reg['outputs'])==48 and reg['adapter_sha256']==sha(W)
    review=['# v0.20 自由文本复核','[训练报告](v0.20训练与对照.md) · [结构化成绩](v0.20配对计分表.md)','## 历史 48 项','旧版沿用 v0.09 已复核的 17 项通过记录。下列原答均来自 v0.20 的一次普通模式输出。']
    idx=0;results={};flags=[]
    for g in ('new','fresh','transfer','probes'):
        ref=records(g,'v009')
        assert sha(OLD)==ref['adapter_sha256']
        for k in ('server_sha256','base_sha256','system','thinking','options','lora_scale'):assert reg[k]==ref[k]
        results[g]=[]
        for j,prev in enumerate(ref['outputs'],1):
            curr=reg['outputs'][idx]
            assert prev['prompt']==curr['prompt'] and prev['input_sha256']==curr['input_sha256']
            status,note=marks[idx].split(' ',1)
            old=j in PAST['v009'][g]
            assert status in ('P','F')
            if status=='P':
                assert curr['stopped']
                results[g].append(j)
            if curr['response']==prev['response'] and (status=='P')!=old:flags.append((idx+1,g,j))
            idx+=1
            review+=['### '+str(idx)+' · '+g+' '+str(j),('旧版通过' if old else '旧版未过')+'，'+('新版通过' if status=='P' else '新版未过')+'。'+note,'~~~~text\n'+curr['prompt']+'\n\n'+curr['response']+'\n~~~~']
    assert not flags,flags
    n=sum(map(len,results.values()))
    print('Regression',n,results)
    assert (RUN/'supplement/adapter.txt').read_text()==sha(W)
    sup=load(D/'supplement_marks.json');extra=Counter()
    review+=['## v0.20 四组同题补测','A 和 B 首次输出如下。对应的 C 与新 D 原答见结构化记录相同编号。']
    for a in subset():
        label=a['mode']+a['qid']
        r=load(RUN/'supplement'/(label+'.json'))
        assert r['hash']==hashlib.sha256(mkprompt(a['request']).encode()).hexdigest()
        o=r['output']
        if a['mode']=='B' and ''.join(o['response'].split())==''.join(a['base']['stem'].split()):
            code,desc='P','与程序原题干相同。';extra['copy']+=1
        else:code,desc=sup[label].split(' ',1)
        if code=='P':assert o['stopped']
        extra[a['mode']]+=int(code=='P')
        review+=['### '+label,('通过。' if code=='P' else '未过。')+desc,'~~~~text\n'+a['request']+'\n\n'+o['response']+'\n~~~~']
        if a['base']:review+=['~~~~text\n配套解法及答案\n'+a['base']['solution']+'\n'+a['base']['answer']+'\n~~~~']
    ids=[t['qid'] for t in selected()]
    for route in ORDER:extra[route]=sum(x['ok'] for x in R['details'][route] if x['q'] in ids)
    print('Supplement',extra)
    save('自由文本复核',review)
    hashes={p.relative_to(ROOT).as_posix():sha(p) for p in [RUN/'history/v020_normal.json',D/'supplement.json',D/'supplement_marks.json',D/'history.txt',D/'after.json',RUN/'train.json',RUN/'reload.json',RUN/'export.json',W,AD/'adapter_model.safetensors',*sorted((RUN/'supplement').glob('*.json'))]}
    put(D/'final.json',dump(dict(extra=extra,history=results,total=n,files=hashes)))
if __name__=='__main__':
    t=check_weights()
    R=score(True)
    detail(R)
    if 'full' in sys.argv:freeform(R)
