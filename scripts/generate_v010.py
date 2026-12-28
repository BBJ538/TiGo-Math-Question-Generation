"""Local constrained design/extraction. No access to expected answers at generation time."""
import json, socket, time, secrets, re, argparse
from contextlib import contextmanager
import requests
import compare_v003 as ll
from compare_v005 import ADAPTERS, probes, ROOT
from data_v004 import SYS

DEST=ROOT/'experiments/hunan_v010'
NEW=ROOT/'experiments/hunan_v012'
MODEL=ROOT/'models/adapters/TiGo-Math-ZK-8B-v0.12/TiGo-v0.12-f32.gguf'
# New configurations, held apart from training and design examples.
TRANSFER=[
'用初中方法解答，写出必要推导。抛物线 y=-x²+6x+1 上有 A(1,6)、B(4,9)。点 P 在这段弧上，1<x<4。求△PAB的面积最大值及此时P的坐标。',
'独立解答。A(2,1)、B(2,7)，P 在 y=9-x² 上，且 -1≤x≤1，求△PAB的最大面积及对应的点P，写出理由。',
'审查结论并修正。抛物线 y=12-x² 上的动点P满足 0<x<2。A(0,0)、B(0,4)。小明说△PAB面积最大值为4。请给出依据，并只改变一个不等号让该结论成立。',
'写出初中解法。一块矩形园地靠墙，沿墙的边不用围，用42米栅栏围其余三边和中间一条垂直于墙的隔栏。墙长12米。总面积135平方米，求所有可能的边长并检验。',
'请写出答案和理由。已知梯形ABCD的上底AB=6，下底CD=15，对角线AC、BD交于O，AO=4。求OC的长。',
'独立求解，说明理由。甲袋3红2蓝，乙袋1红3蓝。每球除颜色外相同，从两个袋中各随机取一个球，求两球同色的概率。',
'请命制一道完整的初中概率题。要求两个不同的袋子中各有正整数个红球和蓝球，分别从两袋各随机取一球，恰有一个红球的概率为1/2。自选数据，给出题目、答案与计算过程。',
'设计一道能独立作答的初中解答题，只写题干，不要答案。给定一个水平线段的两端点和一条开口向下的抛物线，动点在抛物线上，横坐标在闭区间内。要求三点构成的三角形不退化，最大面积在区间内两个不同横坐标处取得。']
# Fixed design briefs, parameters are chosen by the model. Options constrain scale, not answers.
def briefs():
    for i in range(5):
        yield ('弦面积','求经过A(-u,0)、B(b,0)、C(0,c)的抛物线与第一象限动点所成△PBC最大面积。难度4。自行选择整数。',dict(u=[2,3,4,5],b=[2*i+3,2*i+4],c=[6,9,10,12,15,18,24,30]))
        yield ('围栏','设计三面围栏题，原方程两个正整数根r和s且仅大根符合墙长。自行选择根与场地。难度3。',dict(r=[i+2,i+3],s=[i+9,i+10],place=['花圃','菜园','苗圃','训练场']))
        yield ('相似','用三角形内的平行线构造相似证明与计算两问。自选AD、DB、BC的正整长度。难度3。',dict(AD=[2*i+2,2*i+3],DB=[3,5,7,9],BC=[10,12,14,16,18]))
        yield ('摸球','设计摸球概率题，要求摸两次，明确放回规则并求同色概率。自选球数和方式。难度3。',dict(red=[2*i+4,2*i+5],blue=[7,8,9,11],mode=['放回','不放回']))

# Route by the visible requirements, never by probe identifier, params or expected answers.
def schema(t):
    if '抛物线' in t:
        if '△PAB' in t:return '轴底反推','A横 B横 最大面积'
        if '≤' in t:return '弧段','A横 B横 C纵 左端 右端'
        return '弦面积','A横 B横 C纵'
    if '栅栏' in t:
        if '两个正根' in t:return '围栏反推','小根 大根 面积'
        return '围栏','栅栏总长 墙长 面积'
    if '售价' in t:return '售价','进价 售价 原销量 每元增量 目标利润'
    if 'Rt△' in t:return '直角','AC BC'
    if 'DE∥BC' in t:
        if 'DB=' in t:return '相似','AD DB BC'
        if '反推' in t:return '相似反推','BC DE'
        return '截线','AB AD AC'
    if '平均数' in t:return '统计','数一 数二 数三 数四 平均数'
    if '红球' in t:
        if '反推' in t:return '球数','总数 分子 分母'
        return ('不放回' if '不放回' in t else '放回' if '放回' in t else '单取'),'红球 蓝球'
    raise ValueError(t)

def freeze():
    DEST.mkdir(parents=True,exist_ok=True)
    path=DEST/'transfer.json'
    if path.exists():assert ll.read(path)==TRANSFER
    else:path.write_text(json.dumps(TRANSFER,ensure_ascii=False,indent=2),'utf8')

@contextmanager
def local(adapter=None):
    assert ll.digest(ll.BASE)==ll.BLOB
    ll.ADAPTER=adapter or ADAPTERS['v009']
    client=requests.Session()
    client.trust_env=False
    key=secrets.token_hex(24)
    client.headers['Authorization']='Bearer '+key
    with socket.socket() as sock:
        sock.bind(('127.0.0.1',0))
        port=sock.getsockname()[1]
    url=f'http://127.0.0.1:{port}'
    with (DEST/'design.log').open('a',encoding='utf8') as log:
        proc=ll.serve(port,True,log,key)
        try:
            for _ in range(180):
                if proc.poll() is not None:raise RuntimeError('server failed')
                try:
                    if client.get(url+'/health',timeout=2).ok:break
                except requests.RequestException:pass
                time.sleep(.5)
            else:raise TimeoutError('model load')
            adapters=client.get(url+'/lora-adapters',timeout=10).json()
            assert len(adapters)==1 and float(adapters[0]['scale'])==1
            yield client,url
        finally:
            proc.terminate()
            proc.wait(timeout=20)
            client.close()

def sample(client,url,task,fields,seed):
    def quote(s):return json.dumps(s,ensure_ascii=False)
    parts=[quote('{')]
    for j,(k,choices) in enumerate(fields.items()):
        parts.append(quote((',' if j else '')+quote(k)+':'))
        parts.append('('+' | '.join(quote(quote(x)) for x in choices)+')' if choices else 'num')
    parts.append(quote('}'))
    grammar='root ::= '+' '.join(parts)+'\nnum ::= "-"? [0-9] [0-9]? [0-9]? [0-9]? [0-9]?\n'
    prompt='<|im_start|>system\n你是中考数学命题教师。严格输出指定字段的JSON，不做解答。<|im_end|>\n<|im_start|>user\n'+task+'<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
    res=client.post(url+'/completion',json=dict(prompt=prompt,grammar=grammar,temperature=0,top_k=1,n_predict=100,seed=seed,cache_prompt=False,stop=['<|im_end|>']),timeout=90)
    if not res.ok:raise RuntimeError(res.text[:400])
    return json.loads(res.json()['content'])

def collect():
    out=DEST/'plans.jsonl'
    rows=[json.loads(s) for s in out.read_text('utf8').splitlines()] if out.exists() else []
    todo=[]
    for i,(kind,brief,fields) in enumerate(briefs()):
        todo.append((f'D{i+1:02}',kind,brief+' 各字段的可选值为'+json.dumps(fields,ensure_ascii=False),fields))
    for r in probes():
        t=r['prompt']
        kind,labels=schema(t)
        task='严格按题干摘录下列字段的整数，保留正负号。忽略所给解答。字段顺序为 '+labels+'。\n'+t
        todo.append((r['id'],kind,task,dict.fromkeys(labels.split())))
    assert [(r['id'],r['kind'],r['request']) for r in rows]==[t[:3] for t in todo[:len(rows)]]
    if len(rows)==len(todo):return
    with local() as (client,url):
        for k,kind,t,fields in todo[len(rows):]:
            obj=sample(client,url,t,fields,2023)
            assert list(obj)==list(fields)
            if k.startswith('D'):assert all(obj[n] in v for n,v in fields.items())
            row=dict(id=k,kind=kind,request=t,params=obj,adapter='v009',route='规则按题意选构型，模型选参数或提取数值')
            with out.open('a',encoding='utf8') as f:f.write(json.dumps(row,ensure_ascii=False)+'\n')
            print(k,kind,obj,flush=True)

def retry():
    # Duplicate design or impossible probability. Keep all raw attempts.
    src=DEST/'plans.jsonl'
    raw=[json.loads(s) for s in src.read_text('utf8').splitlines()]
    assert len(raw)==44
    dst=DEST/'selected.jsonl'
    if dst.exists():return
    seen=set()
    def error(row):
        p=row['params']
        if row['id'].startswith('D') and (row['kind'],tuple(p.values())) in seen:return '参数与另一题完全重复，换用不同参数。'
        if row['kind']=='球数' and not 0<p['分子']<p['分母']:return '概率应在0与1之间。请抄录分数原文，不能将计算出来的球数当分子。'
        return ''
    with local() as (cl,url):
        for i,row in enumerate(raw):
            for n in range(2):
                why=error(row)
                if not why:break
                before=row['params']
                fields=dict.fromkeys(before)
                if i<20:
                    fields=list(briefs())[i][2]
                    first=next(iter(fields))
                    fields[first]=[x for x in fields[first] if x!=before[first]]
                row.setdefault('rejected',[]).append([before,why])
                row['params']=sample(cl,url,row['request']+'\n'+why,fields,2024+n)
                print(row['id'],row['params'])
            if error(row):row['invalid']=error(row)
            seen.add((row['kind'],tuple(row['params'].values())))
    dst.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in raw),encoding='utf8')

def pure(label):
    ll.ADAPTER=MODEL if label=='v012' else ADAPTERS[label]
    if label=='v012':
        ll.benchmark(True,NEW/'probes',label=label,system=SYS,modes=(False,),custom=[r['prompt'] for r in probes()])
    ll.benchmark(True,DEST/'transfer',label=label,system=SYS,modes=(False,),custom=TRANSFER)

if __name__=='__main__':
    freeze()
    ap=argparse.ArgumentParser()
    ap.add_argument('action',choices=['plans','v009','v012','review'])
    ap.add_argument('--prompt',help='Single direct request to v009 or v012. No symbolic rewriting.')
    ap.add_argument('--thinking',action='store_true')
    a=ap.parse_args()
    if a.prompt:
        if a.action not in ('v009','v012'):ap.error('choose v009 or v012')
        ll.ADAPTER=MODEL if a.action=='v012' else ADAPTERS[a.action]
        ll.benchmark(True,NEW/'ask',a.prompt,a.thinking,label=a.action,system=SYS)
    elif a.thinking:ap.error('--thinking requires --prompt')
    elif a.action=='plans':collect()
    elif a.action=='review':
        retry()
        pure('v009')
    else:pure(a.action)
