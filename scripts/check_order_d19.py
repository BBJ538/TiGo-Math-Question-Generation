"""Verify and publish the supplementary 32 answers independently of the 320 original records."""
import hashlib
from diagnosis_d19 import ROOT,OUT,RUN,SYS,VERSIONS,load,put,dumped,sha,ll,raw
from audit_d19 import prompts
def main():
    prior=load(OUT/'summary.json')
    assert all(sha(ROOT/k)==h for k,h in prior['files'].items())
    spec=load(OUT/'order.json')
    assert prompts()==spec['prompts']
    # Explicit direction, math pass, independent work before verdict, repetition.
    marks={
        'base':([1,2,3,4,5,6,7],[1,2,3,4,5,6,7],[1,2,3,4,5,6,7],[8]),
        'v009':([1,3,4,5,6,7,8],[1,3,4,5,6,7,8],[1,2,3,4,5,6,7,8],[]),
        'v017':([1,2,4,5,7],[1,2,4,7],[1,2],[6,8]),
        'v018':([1,2,4,5,7],[1,2,4,7],[1,2,3],[5,6,8])}
    template=ll.jinja2.Environment(trim_blocks=True,lstrip_blocks=True).from_string(
        load(ROOT/'models/base/Qwen3-4B/tokenizer_config.json')['chat_template'])
    lines=['# 先验算后判断的 32 份补测','[诊断报告](基础能力诊断_四版对照.md) · [原判据](基础诊断_测评标准.md) · [原始核查](基础诊断_逐题复核.md)',spec['rule'],
        '方向只看明确、无相反标签的判断，即使后文中止也单列。验算通过沿用原标准，另列是否先给出实际计算再首次判定。“均无误”等义表述可接受。表内为题号。','','|版本|判断方向正确|验算及判断通过|先算再判|复读中止|验算、判断、顺序全过|','|---|---|---|---|---|---|']
    files={};extra=[];counts={}
    for v,name in zip(VERSIONS,['基座','v0.09','v0.17','v0.18'],strict=True):
        d=raw(v,'order')
        common=raw(v,'common')
        assert all(d[k]==common[k] for k in ['base_sha256','adapter_sha256','system','options','thinking','server_sha256','lora_scale'])
        path=RUN/'order'/(v+'_normal.json')
        files[path.relative_to(ROOT).as_posix()]=sha(path)
        for i,(o,q) in enumerate(zip(d['outputs'],prompts(),strict=True),1):
            rendered=template.render(messages=[dict(role='system',content=SYS),dict(role='user',content=q)],enable_thinking=False,add_generation_prompt=True)
            assert o['prompt']==q and o['input_sha256']==hashlib.sha256(rendered.encode()).hexdigest()
            assert not o['thinking_detected'] and o['response'].strip()
            assert o['stop_type']==('repetition' if i in marks[v][3] else 'eos')
            extra.append(f"## {name} · {i} · {o['stop_type']}\n\n~~~~text\n{q}\n~~~~\n\n~~~~text\n{o['response']}\n~~~~")
        direction,passed,order,rep=map(set,marks[v])
        assert passed<=direction and not rep&passed
        counts[v]=dict(direction=len(direction),passed=len(passed),order=len(order),repeated=len(rep),all_pass=len(passed&order),corrected=len(passed&{2,3,6,8}))
        lines.append('|'+name+'|'+'|'.join('、'.join(map(str,sorted(t))) or '—' for t in [direction,passed,order,rep,passed&order])+'|')
    assert len(extra)==32
    lines+=['','基座第 8 题列出 132 后复读。v0.09 第 2 题发现 50≠48 却以“正确”结尾。第 5 题代完两端点，第 8 题给出和为 23、差为 1 的 12 与 11，对简要验算计通过。若另要求明写顶点为何在区间外以及最接近时积最大两条理由，v0.09 会由 7/8 变为 5/8，其中修正错项由 3/4 变为 2/4。',
        '', 'v0.17 与 v0.18 均把第 2 题第二笔改为 50 元。第 3 题前者空着验算直接判对，后者把 11×10 当成 121。第 4、7 题算对但先下判断，第 5 题验算有错，第 6、8 题皆复读。要求顺序也正确时两版都只过第 1、2 题。','']
    snap=dict(total=32,counts=counts,marks=marks,files=files,prompts_sha=sha(OUT/'order.json'))
    target=OUT/'order_summary.json'
    if target.exists():assert target.read_text(encoding='utf-8')==dumped(snap)
    put(target,dumped(snap))
    put(ROOT/'reports/基础诊断_先验后判补测.md','\n'.join(lines)+'\n'+'\n\n'.join(extra)+'\n')
    print(counts)
if __name__=='__main__':main()
