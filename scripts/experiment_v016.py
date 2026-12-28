"""Single change from v0.15: weight the final EOS in stem-only training."""
import json,sys,subprocess,re
from collections import Counter
from experiment_v015 import ROOT,D,TRAIN,VALID,GROUPS,MODELS as OLD,ll,SYS,load,put,read,sha
from extra_v015 import prompts
from import_v013 import dump
OUT=D/'v016'
RUN=ROOT/'experiments/hunan_v016'
AD=ROOT/'models/adapters/TiGo-Math-ZK-8B-v0.16'
W=AD/'TiGo-v0.16-f32.gguf'
MODELS={**OLD,'v016':W}
REF=ROOT/'experiments/hunan_v015'
WEIGHT=12
NEW=[
'只写题干，不附解答或提示。某校采购足球和排球共25个，单价分别是90元和60元，总价1830元。命制一道求两种球各买多少个的应用题。',
'只给一道填空题题干，不写解答。直线 y=−3x+15，要求学生分别填写横截距与纵截距，请留两个空。',
'请只输出一道完整的题目，不写答案。已知某组五个数为 5，7，9，11，x，平均数为 9，要求先求 x，再求这组数的中位数。',
'只输出几何题题干。三角形 ABC 中，D 在 AB 上，E 在 AC 上，DE 平行 BC，AD=3，DB=5，BC=24。先要求证明两个三角形相似，再求 DE。不要提示或解答。',
'只给一道完整的初中数学题，不给答案、提示或来源。两种不同的正整数票价，给出总人数和总收入，让学生求参观动物园的成人和儿童各有多少人，要求两类人数为互不相同的正整数。',
'只写题目，不写答案。自选数据，设计一道从装有两种不同颜色球的袋子中不放回地随机抽两球的概率填空题，问两球同色的概率，概率严格在0与1之间，留出空位。',
'请只出一道中考二次函数解答题，别给解答或提示。自选开口向下的二次函数，给出一个长度为4且严格位于对称轴左侧的闭区间。第一问求对称轴，第二问求区间上的最小值。',
'只输出题干，不写解法和答案。用物流箱装货作背景，给出大小两种箱子各自的容量、总箱数与总货量，要求每箱装满且两种箱子的数量都为正整数，求两种箱子的数量。']
TESTS={**GROUPS,'extra':prompts(),'stem16':NEW}
def stems():
    return {r['id']:r for r in read(TRAIN) if r['task']=='stem'}
def build():
    t=load(REF/'train.json')
    assert t['complete'] and sha(TRAIN)==t['train_sha'] and sha(VALID)==t['validation_sha']
    assert load(RUN/'gateway/ping.json')['answer'].strip()=='83'
    assert load(RUN/'gateway/rubric.json')['answer']
    data=read(TRAIN)
    ss=stems()
    assert len(data)==368 and len(ss)==48
    seen=set()
    for r in ss.values():
        a=r['messages'][-1]['content']
        assert not re.search('【|答案|解析(?!式)|解：|提示|来源|如图|参考解|考点',a),r['id']
        assert a.endswith(('。','？','?')) and ('求' in a or '____' in a or '多少' in a or '几辆' in a)
        assert a not in seen
        seen.add(a)
    assert len(set(sum(TESTS.values(),[])))==64
    assert set(sum(TESTS.values(),[])).isdisjoint(r['messages'][1]['content'] for r in data+read(VALID))
    for p,q in [(TRAIN,D/'train/hunan_v016.jsonl'),(VALID,D/'validation/hunan_v016.jsonl')]:
        put(q,p.read_text('utf8'))
        assert sha(p)==sha(q)
    put(OUT/'evaluation.json',json.dumps(TESTS,ensure_ascii=False,indent=2))
    m=dict(train=368,validation=40,train_sha=sha(TRAIN),validation_sha=sha(VALID),eos_weight=WEIGHT,
           ids=sorted(ss),evaluation_sha=sha(OUT/'evaluation.json'),trainer_sha=sha(ROOT/'scripts/verify_v005_qlora.py'),
           loss_sha=sha(ROOT/'scripts/loss_v016.py'),seed=t['seed'])
    put(OUT/'manifest.json',json.dumps(m,ensure_ascii=False,indent=2))
    print('Verified',len(ss),'stem-only rows; all 368 identical to v0.15')
def run_stage(action):
    from verify_v005_qlora import run
    options=dict(dataset='hunan_v016',folder=RUN,adapter=AD,manifest_path=OUT/'manifest.json')
    if action=='train':
        from loss_v016 import weighted,unit_test
        unit_test()
        with weighted(set(stems()),WEIGHT,RUN) as seen:
            run(action,1,**options)
        assert sorted(seen)==sorted(stems())
    else:run(action,1,**options)
def measure(v,groups):
    assert load(OUT/'evaluation.json')==TESTS
    ll.ADAPTER=MODELS[v]
    for g in groups:
        ll.benchmark(True,RUN/g,label=v,system=SYS,modes=(False,),custom=TESTS[g])
if __name__=='__main__':
    a=sys.argv[1]
    if a=='build':build()
    elif a in ('train','reload','export'):run_stage(a)
    elif a=='test':
        measure('v016',TESTS)
        for v in ('v015','v009'):measure(v,['stem16'])
    elif a=='ask':
        ll.ADAPTER=W
        ll.benchmark(True,RUN/'ask',single=sys.argv[2],label='v016',system=SYS)
    elif a=='all':
        for stage in ('build','train','reload','export','test'):
            subprocess.run([sys.executable,'-B','-u','-X','utf8',__file__,stage],cwd=ROOT,check=True)
    else:raise ValueError(a)
