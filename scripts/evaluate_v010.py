"""Render valid designs and independently compare their numeric fields. Does not train on evaluations."""
import json,re
from pathlib import Path
from math_v010 import make,fixed,sp
from generate_v010 import DEST,probes,ROOT

def write(path,rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    contents=''.join(json.dumps(d,ensure_ascii=False)+'\n' for d in rows)
    if path.exists():assert path.read_text('utf8')==contents,path
    else:path.write_text(contents,'utf8')

def read(path):return [json.loads(s) for s in path.read_text('utf8').splitlines()]

def judge(kind,claim,d):
    v=d['verify']
    # Only recognize the explicit claims in this limited set. Reject unfamiliar statements.
    s=claim.replace(' ','')
    if kind=='弦面积':
        x,val=re.search(r'x=(\d+)时S取得最大值(\d+)',s).groups()
        good=x==v['px'] and val==v['smax'] and f"P({x},{v['py']})" in s
        reason='配方后对称轴给出最大值。' if good else f'x={x} 代入得到的面积并非最大值，必须比较顶点。'
    elif kind=='围栏':
        if '两种情况都符合' in s:good=len(v['feasible'])==2
        else:
            selected=re.search(r'故与墙垂直的一边长为(\d+)m',s)[1]
            good=[selected]==v['feasible']
        reason='需逐根检验靠墙边，超长的根应舍去。'
    elif kind=='截线':
        good=re.findall(r'=(\d+(?:/\d+)?)。',s)[-1]==v['AE'] and 'AD/AB=AE/AC' in s
        reason='对应边是 AD 与 AB、AE 与 AC，应有 AD/AB=AE/AC。'
    elif kind in ('放回','不放回'):
        good=re.findall(r'=(\d+/\d+)',s)[-1]==v['answer']
        reason='不放回时第二次抽取的总数和已取颜色的球数均要减一。' if kind=='不放回' else '放回后球数恢复。'
    else:raise ValueError(kind)
    return good,reason

def format_result(form,kind,t,d):
    st,ans,sol=[d[k] for k in ('stem','answer','solution')]
    if form=='stem':return st
    if form in ('audit','repair'):
        good,reason=judge(kind,t.split('所给解答：')[1],d)
        if good:return '【判断】正确\n【依据】'+reason+sol
        return '【判断】错误\n【错误】'+reason+'\n【修正】'+ans+'\n【复算】'+sol
    return ('' if form=='solve' else '【题目】\n'+st+'\n')+'【答案】\n'+ans+'\n【解析】\n'+sol

def main():
    plans=read(DEST/'selected.jsonl')
    assert len(plans)==44 and not any(d.get('invalid') for d in plans)
    new=[]
    for p in plans[:20]:
        d=make(p['kind'],p['params'])
        new.append({**p,**d,'split':'design_only'})
    assert len(set(d['stem'] for d in new))==20
    write(DEST/'designs.jsonl',new)
    rows=[]
    for p,r in zip(plans[20:],probes()):
        assert p['id']==r['id'] and r['prompt'] in p['request']
        d=fixed(p['kind'],p['params'])
        ans=format_result(r['form'],p['kind'],r['prompt'],d)
        rows.append(dict(id=r['id'],prompt=r['prompt'],response=ans,computed=d['verify'],kind=p['kind']))
    # Compare with hidden reference only AFTER all outputs are computed.
    assert len(rows)==24
    for z,r in zip(rows,probes()):
        v,e=z['computed'],r['expect']
        keys=set(v)&set(e)-{'wrong','other','mode'}
        assert keys or z['kind'] in ('相似反推','售价'),z['id']
        for k in keys:assert v[k]==e[k],(r['id'],k,v[k],e[k])
        if r['topic']=='T1':
            assert [v['px'],v['py']]==e['point'] and v['smax']==e['smax']
        if z['kind']=='相似反推':assert v['DE']==e['DE']
        if z['kind']=='售价':assert v['roots']==[s['d'] for s in e['solutions']]
        if r['form'] in ['repair','audit']:
            assert ('【判断】正确' in z['response'])==bool(e.get('statement_true'))
    write(DEST/'hybrid.jsonl',rows)
    print('Checked',len(new),'unique designs and',len(rows),'numeric references including six T1 maxima and points')
    for fn,group in [('v0.10命题样例',new),('v0.10协同作答',rows)]:
        parts=['# '+fn,'本机 v0.09 在限定字段内选择或提取数值。构型由请求或规则确定，题目与解答由程序生成。']
        for r in group:
            out=r['response'] if 'response' in r else '【题目】\n'+r['stem']+'\n【答案】'+r['answer']+'\n【解析】'+r['solution']
            parts.append('## '+r['id']+' · '+r['kind']+'\n\n~~~text\n'+out+'\n~~~')
        (ROOT/'reports'/f'{fn}.md').write_text('\n\n'.join(parts)+'\n','utf8')
if __name__=='__main__':main()
