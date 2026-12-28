"""Controlled v0.18 run. Reuse every v0.17 training position and replace only contrast tasks."""
import sys,subprocess,json
from experiment_v017 import ROOT,D,TRAIN as PRIOR,VALID as VAL0,MODELS as OLD,TESTS as PAST,ll,SYS,put,read,sha,load,dump
from tasks_v018 import make
from overlap_v013 import normalize
OUT=D/'v018'
RUN=ROOT/'experiments/hunan_v018'
REF=ROOT/'experiments/hunan_v017'
AD=ROOT/'models/adapters/TiGo-Math-ZK-8B-v0.18'
W=AD/'TiGo-v0.18-f32.gguf'
MODELS={**OLD,'v018':W}
TRAIN=D/'train/hunan_v018.jsonl'
VALID=D/'validation/hunan_v018.jsonl'
RULE=ROOT/'reports/v0.18测评标准.md'
NEW=[
'请倒推设计一道中考应用题。大巴每辆坐36人，小巴每辆坐22人，预设大巴4辆、小巴7辆且全部坐满。先算总人数与总车数，再出题求两种车的辆数，题干不得说出辆数的分配。最后求解并验算。',
'预设一本画册13元、一盒彩泥8元。第一次买2本和3盒，第二次买5本和2盒。反推两次付款金额后，给学生编一道求这两种单价的题，题干不泄露单价，写出解法并核对两笔金额。',
'用数据 3，6，8，11，17 设计一道统计题。先求平均数，再把最后一项隐藏为x，在题中给出平均数，要求求x和中位数，附解答并验算。题干不得出现隐藏值。',
'某三角形ABC中，D在AB上，E在AC上，DE平行BC。已知AD=5、DB=8，预设DE=10。反求BC，再给学生出一道先证相似后求DE的题，题干不透露DE，给出证明与数值验证。',
'小箱每箱装6件，大箱每箱装11件，14箱全部装满。库管登记总共112件。判断登记是否可能，说明理由。若有误，只把总数增加2件，算出两类箱数并代回核对。',
'袋里只有5个黄球和7个绿球，除颜色外相同。随机连续取两球且不放回。小明说两球同色概率为(5/12)²+(7/12)²。请说明具体错误并改正，再用异色概率验算。',
'二次函数 y=10−(x+1)² 的区间原写作 [−7,0]，要求该区间长度为4且严格位于对称轴左边。检查原区间，保留左端点，只改右端点，并求修正后的最小值及其位置，验算两个端点。',
'核查数据 4，9，9，10，15 的平均数、中位数、众数是否相同。若不同，只改最后一个数，使其仍大于10且三者相同。求修改后的末项并复算三个统计量。']
TESTS={**PAST,'cycle18':NEW}
def build():
    ref=load(REF/'train.json')
    assert ref['complete'] and sha(PRIOR)==ref['train_sha'] and sha(VAL0)==ref['validation_sha']
    assert load(D/'v017/evaluation.json')==PAST and sha(ROOT/'scripts/verify_v005_qlora.py')==load(D/'v017/manifest.json')['files']['scripts/verify_v005_qlora.py']
    prev=read(PRIOR)
    rows,changes,usage=make(prev)
    assert len(rows)==len({r['id'] for r in rows})==512
    assert [i for i,(a,b) in enumerate(zip(prev,rows),1) if a!=b]==[c['position'] for c in changes]
    assert all((a==b)==(a['task']!='contrast') and a['parent']==b['parent'] for a,b in zip(prev,rows))
    hold={normalize(q) for q in sum(TESTS.values(),[])}
    assert len(hold)==84 and hold.isdisjoint(normalize(r['messages'][1]['content']) for r in rows+read(VAL0))
    for v in ('v005','v012','v013','v014','v017'):
        assert {normalize(q) for q in NEW}.isdisjoint(normalize(r['messages'][1]['content']) for r in read(D/f'train/hunan_{v}.jsonl'))
    put(TRAIN,dump(rows)); put(VALID,VAL0.read_text('utf8'))
    assert sha(VALID)==sha(VAL0) and read(TRAIN)==rows
    put(OUT/'changes.jsonl',dump(changes))
    put(OUT/'evaluation.json',json.dumps(TESTS,ensure_ascii=False,indent=2))
    files=[RULE,OUT/'changes.jsonl',OUT/'evaluation.json',D/'v017/pairs.jsonl',D/'v017/audit.jsonl',*sorted((RUN/'gateway').glob('*.json'))]
    files+=[ROOT/'scripts'/s for s in ['teacher_v018.py','tasks_v018.py','experiment_v018.py','verify_v005_qlora.py']]
    m=dict(train=512,validation=40,prior_sha=sha(PRIOR),train_sha=sha(TRAIN),validation_sha=sha(VALID),seed=ref['seed'],usage=usage,
           retained=464,reverse=24,repair=24,files={f.relative_to(ROOT).as_posix():sha(f) for f in files})
    put(OUT/'manifest.json',json.dumps(m,ensure_ascii=False,indent=2))
    print('Data verified',m['usage'],'48 replacements; 464 unchanged; 84 evaluation prompts',flush=True)
def measure(v,groups):
    assert load(OUT/'evaluation.json')==TESTS
    ll.ADAPTER=MODELS[v]
    for g in groups:ll.benchmark(True,RUN/g,label=v,system=SYS,modes=(False,),custom=TESTS[g])
def main(stage):
    if stage=='build':build()
    elif stage in ('train','reload','export'):
        from verify_v005_qlora import run
        run(stage,1,dataset='hunan_v018',folder=RUN,adapter=AD,manifest_path=OUT/'manifest.json')
    elif stage=='test':
        measure('v018',TESTS)
        for v in ('v017','v015','v009'):measure(v,['cycle18'])
    elif stage=='ask':
        ll.ADAPTER=W
        ll.benchmark(True,RUN/'ask',single=sys.argv[2],label='v018',system=SYS)
    elif stage=='all':
        for s in ('build','train','reload','export','test'):
            subprocess.run([sys.executable,'-B','-u','-X','utf8',__file__,s],cwd=ROOT,check=True)
    else:raise ValueError(stage)
if __name__=='__main__':main(sys.argv[1])
