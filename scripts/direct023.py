"""Audit free responses, historical controls, frozen inputs and bilingual receipts."""
from report023 import *
def history(a):
    return (prior.RUN if a=='P' else old.RUN)/'history'/('v0'+('21' if a=='P' else '22')+a+'_normal.json')
def current(a):
    return RUN/'free'/('v023'+a+'_normal.json')
def direct():
    confirm(old.D/'direct.json')
    confirm(D/'test_lock.json');confirm(D/'free_lock.json')
    vectors=load(old.D/'direct.json')['vectors']['history']
    files=[old.D/'direct.json',D/'free_lock.json',D/'test_lock.json']
    section=[];out={};raw={};summary=[]
    for a in MODELS:
        hist=load(history(a));now=load(current(a));raw[a]=now['outputs']
        assert hist['adapter_sha256']==now['adapter_sha256']==sha(weight(a))
        for k in 'options system thinking server_sha256 base_sha256'.split():
            assert hist[k]==now[k]==load(current('G'))[k],(k,a)
        assert not now['thinking'] and now['base_sha256']==ll.BLOB and now['server_sha256']==sha(ll.SERVER)
        assert by(raw[a],'prompt')==load(D/'free.json') and len(raw[a])==20
        assert by(raw[a],'input_sha256')==by(raw['G'],'input_sha256')
        assert by(hist['outputs'],'input_sha256')==by(load(history('G'))['outputs'],'input_sha256')
        p=D/(a+'_free.txt')
        oldp=(prior.D if a=='P' else old.D)/a/'history.txt'
        files.extend([p,oldp,history(a),current(a)])
        assert len(vectors[a])==48 and vectors[a]==[int(l.startswith('P ')) for l in oldp.read_text('utf8').strip().splitlines()]
        lines=p.read_text('utf8').strip().splitlines()
        assert len(lines)==20 and all(l[:2] in ['P ','F '] and l[2:] for l in lines)
        out[a]=lines
        vec=[int(l.startswith('P ')) for l in lines]
        assert all(x['stopped'] for i,x in enumerate(raw[a]) if vec[i])
        summary.append([a,sum(vectors[a]),sum(vec),*[sum(vec[j:j+4]) for j in range(0,20,4)],sum(not r['stopped'] for r in raw[a])])
    for i,q in enumerate(load(D/'free.json')):
        section+=['## '+str(i+1)+'　'+q]
        dup={}
        for a in MODELS:
            text=raw[a][i]['response']
            label=out[a][i]
            assert dup.setdefault(''.join(text.split()),label[0])==label[0]
            section+=['**'+a+'**　'+label+'\n\n~~~~text\n'+text+'\n~~~~']
    doc('自由命题',['# v0.23 普通模式自由命题','[主报告](v0.23自主命题多样性实验.md) · [事前标准](v0.23测评标准.md) · [历史逐条原文](v0.22直接作答.md)',
        'G、P、T 分别对应 v0.22G、v0.21P、v0.22T。下列 P 开头的判语表示通过，F 表示失败。逐题由 Codex 核查，未经外部教师盲审。原文未补答案。历史为旧 48 项同权重复核，新增为本轮 20 项，不能跨题单直接比较。',
        table('版本 历史 新增 弧与函数 相似 矩形 概率统计 交点 未正常结束',summary),*section])
    put(D/'direct.json',dump(dict(labels=out,history={k:vectors[k] for k in MODELS},files=hashes(files))))
    print(summary)
def seal():
    for k in ['dev_lock','test_lock','decision','direct','free_lock']:
        confirm(D/(k+'.json'))
    calls=sorted((RUN/'gateway').glob('*.json'))+sorted((RUN/'advice').glob('*.json'))
    usage=Counter()
    for p in calls:usage.update(load(p)['usage'])
    print('DeepSeek',len(calls),dict(usage))
    assert len(calls)==15
    receipts=[*D.glob('*.json'),*sourcehash('report023 direct023 audit023 advice023 review_v016'),*calls,*(ROOT/'reports').glob('v0.23*.md'),ROOT/'reports/v0.24训练方案.md']
    for k in ['dev','test']:
        for a in MODELS:confirm(D/(k+'_'+a+'.json'))
    put(D/'manifest.json',dump(dict(usage=dict(usage),calls=len(calls),files=hashes(sorted(p for p in receipts if p.name!='manifest.json')))))
    confirm(D/'manifest.json')
if __name__=='__main__':
    direct()
    if 'seal' in sys.argv:seal()
