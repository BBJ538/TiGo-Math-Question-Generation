"""Teacher-assisted paired SFT. Reuse only baseline data, validation and inference settings."""
from experiment_v016 import ROOT,D,TRAIN as PRIOR,VALID as VAL0,MODELS as OLD,TESTS as PAST,ll,SYS,put,read,sha,load,dump
from pairs_v017 import build_pairs,materialize
from collections import Counter
import json,sys,subprocess
OUT=D/'v017'
RUN=ROOT/'experiments/hunan_v017'
AD=ROOT/'models/adapters/TiGo-Math-ZK-8B-v0.17'
W=AD/'TiGo-v0.17-f32.gguf'
MODELS={**OLD,'v017':W}
TRAIN=D/'train/hunan_v017.jsonl'
VALID=D/'validation/hunan_v017.jsonl'
RULE=ROOT/'reports/v0.17测评标准.md'
NEW=[
'食堂两种套餐每份分别为17元和11元，一共售出29份。甲说共收397元，乙说共收398元。哪一个能让两种套餐销量都是正整数？给出销量并解释为什么另一个不行。',
'甲种和乙种贴纸每包价格固定，均为正整数元。3包甲与2包乙共31元，1包甲与4包乙的总价有两份记录，甲记录为32元，乙记录为37元。选出可行的记录，求单价并说明另一份为何不可行。',
'箱里只有7个黑球和4个白球，球除颜色外相同。随机连续取出两个，不放回。两球颜色不同的概率，甲给出56/121，乙给出28/55。选正确的一项，解释另一项的错误。',
'对于 y=18−(x+2)²，甲选区间[−5,−1]，乙选区间[−8,−4]。哪个区间严格位于对称轴左边？说明排除另一项的依据，并求所选区间的最小值。',
'数据为6，11，11，13，x。甲建议x取14，乙建议取15。哪一个能使平均数、中位数、唯一众数三者相等？验算并解释为什么另一项不行。',
'三角形PQR中，M在PQ上，N在PR上，MN平行QR。PM=7，MQ=9，QR=32。甲认为MN=18，乙认为MN=14。选出正确结论，证明并解释另一项的错因。',
'只给题干。用两种规格的果汁按箱送货设计一道方程组应用题，每箱分别装9瓶和14瓶。自行给出总箱数和总瓶数，要求两种箱数均大于1且不相等，问各有多少箱。不要解答。',
'设计一道手工社团购买两种材料的应用题，甲材料单价比乙材料贵3元，给出一次购买两种材料的非零件数和总金额，让学生求两种正整数单价。只要完整题干，不要解答。',
'设计一道抽签概率填空题，只有两类签，每类至少3支，两类数量相差2支。随机不放回取两支，问同类概率。自行选数，留空，附解答和必要的计数过程。',
'自选数据编一道开口向上的二次函数题，给长度为3且严格在对称轴右侧的闭区间，问区间上最大值与对应的x。请同时写出试题、解法、答案。',
'请自拟一道统计解答题，给出六个正整数，其中恰好一个数出现三次，其余各出现一次，要求中位数和众数相等、平均数是不同于众数的整数。求这三个统计量，附完整解答。',
'只写一道相似三角形题的题干。给出三角形ABC，D、E分别为边AB、AC的内点，DE平行BC。自行给出AD、DB和DE三个正整数，先要求证明相似再求BC。要求AD小于DB，且BC是整数。']
TESTS={**PAST,'logic17':NEW}
def build():
    from overlap_v013 import normalize
    prior=load(ROOT/'experiments/hunan_v015/train.json')
    assert sha(PRIOR)==prior['train_sha'] and sha(VAL0)==prior['validation_sha'] and load(D/'v016/evaluation.json')==PAST
    trace,pairs,usage=build_pairs()
    new=materialize(pairs)
    allrows=read(PRIOR)+new
    assert len(allrows)==len({r['id'] for r in allrows})==512
    assert len({normalize(t) for t in sum(TESTS.values(),[])})==76
    excluded={normalize(t) for t in sum(TESTS.values(),[])}
    assert excluded.isdisjoint(normalize(r['messages'][1]['content']) for r in allrows+read(VAL0))
    put(TRAIN,PRIOR.read_text('utf8').rstrip('\n')+'\n'+dump(new))
    put(VALID,VAL0.read_text('utf8'))
    assert read(TRAIN)==allrows and sha(VALID)==sha(VAL0)
    for name,rows in [('audit',trace),('pairs',pairs)]:put(OUT/(name+'.jsonl'),dump(rows))
    put(OUT/'evaluation.json',json.dumps(TESTS,ensure_ascii=False,indent=2))
    files=[RULE,OUT/'audit.jsonl',OUT/'pairs.jsonl',OUT/'evaluation.json',*sorted((RUN/'gateway').glob('*.json'))]
    files+=[ROOT/'scripts'/s for s in ['teacher_v017.py','wording_v017.py','pairs_v017.py','experiment_v017.py','verify_v005_qlora.py']]
    m=dict(train=len(allrows),validation=40,train_sha=sha(TRAIN),validation_sha=sha(VALID),seed=2023,usage=usage,
        candidates=Counter(r['status'] for r in trace),selected=Counter(r['status'] for r in trace if r['used']),
        extra_tasks=Counter(r['task'] for r in new),prior_sha=sha(PRIOR),files={f.relative_to(ROOT).as_posix():sha(f) for f in files})
    put(OUT/'manifest.json',json.dumps(m,ensure_ascii=False,indent=2))
    print('Verified and frozen',m['train'],m['extra_tasks'],m['usage'],flush=True)
def measure(v,groups):
    assert load(OUT/'evaluation.json')==TESTS
    ll.ADAPTER=MODELS[v]
    for g in groups:
        ll.benchmark(True,RUN/g,label=v,system=SYS,modes=(False,),custom=TESTS[g])
def main(a):
    if a=='build':build()
    elif a in ('train','reload','export'):
        from verify_v005_qlora import run
        run(a,1,dataset='hunan_v017',folder=RUN,adapter=AD,manifest_path=OUT/'manifest.json')
    elif a=='test':
        measure('v017',TESTS)
        for v in ['v009','v015','v016']:measure(v,['logic17'])
    elif a=='ask':
        ll.ADAPTER=W
        ll.benchmark(True,RUN/'ask',single=sys.argv[2],label='v017',system=SYS)
    elif a=='all':
        for stage in ('build','train','reload','export','test'):
            subprocess.run([sys.executable,'-B','-u','-X','utf8',__file__,stage],cwd=ROOT,check=True)
    else:raise ValueError(a)
if __name__=='__main__':main(sys.argv[1])
