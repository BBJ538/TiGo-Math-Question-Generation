"""Frozen new requests, prior regressions, and isolated training."""
import json,sys,subprocess,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'data/v013'
RUN=ROOT/'experiments/hunan_v013'
AD=ROOT/'models/adapters/TiGo-Math-ZK-8B-v0.13'
FRESH=[
'中考数学命题。设计一道只需两步即可求解的填空题，考查一次函数与坐标轴截距，两个截距均为正整数。题干中留出空位，附答案和计算过程。',
'请自选数据，编一道以校运会为情境的统计解答题，给出恰好七个整数成绩，要求中位数和众数不同且众数唯一。附题目、答案和依据。',
'请出一道只含题干的中考应用题。两种文具有不同的正整数单价，给出两次购买的数量和总价，使两种单价能唯一确定。不要给出单价或解答。',
'按要求命制完整试题并解答。给出三角形的三条整数边，先判断它是否为直角三角形，再求斜边上的高。要求斜边长为13，给出证明和计算。',
'请设计一道中考数学解答题，两个小问，附答案和解析。用等可能抽取带不同整数编号的卡片为情境，先求摸一张得到偶数的概率，再求不放回摸两张得到两个偶数的概率。要求两个概率均大于0而小于1。',
'给出一道二次函数综合题和初中解法。自选开口向下的二次函数，给定两个互异整数零点，先求对称轴，再求函数在一个位于对称轴右侧的闭区间上的最大值。区间长度为3，不含顶点。',
'只写一道条件完整的中考几何题，不给提示或答案。用直角三角形内一条与直角边平行的线段构造相似，给出具体长度，先要求证明相似，再要求据此计算一条线段的长度。',
'设计一道包含两个小问的中考利润题。已知单件成本，日销量随售价上升而线性减少。要求先写日利润关系式，再求最大日利润和最优售价。自选合理数据，明确可取范围，给出题目、答案和配方过程。']
def freeze():
    OUT.mkdir(parents=True,exist_ok=True)
    p=OUT/'fresh.json'
    if not p.exists():p.write_text(json.dumps(FRESH,ensure_ascii=False,indent=2),'utf8')
    assert json.loads(p.read_text('utf8'))==FRESH
def test(label,group):
    from generate_v010 import TRANSFER,MODEL,ADAPTERS,probes,ll,SYS
    ll.ADAPTER={'v009':ADAPTERS['v009'],'v012':MODEL,'v013':AD/'TiGo-v0.13-f32.gguf'}[label]
    prompts={'fresh':FRESH,'probes':[r['prompt'] for r in probes()],'transfer':TRANSFER}[group]
    ll.benchmark(True,RUN/group,label=label,system=SYS,modes=(False,),custom=prompts)
if __name__=='__main__':
    freeze()
    action=sys.argv[1]
    if action=='base':
        for k in ['v009','v012']:test(k,'fresh')
    elif action=='ask':
        from generate_v010 import ll,SYS
        ll.ADAPTER=AD/'TiGo-v0.13-f32.gguf'
        ll.benchmark(True,RUN/'ask',single=sys.argv[2],label='v013',system=SYS)
    elif action in ('train','reload','export'):
        from verify_v005_qlora import run
        run(action,1,dataset='hunan_v013',folder=RUN,adapter=AD,manifest_path=OUT/'manifest.json')
    elif action=='test':
        for g in ('fresh','transfer','probes'):test('v013',g)
    elif action=='all':
        for a in ('train','reload','export','test'):
            subprocess.run([sys.executable,'-B','-u','-X','utf8',__file__,a],cwd=ROOT,check=True)
    else:raise ValueError(action)
