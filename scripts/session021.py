"""Local, serial training and evaluations. All compute before report is resumable at stage boundaries."""
from eval021 import *
os.environ.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
                  HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false',
                  PYTHONFAULTHANDLER='1',HF_ENABLE_PARALLEL_LOADING='false')
def stage(script,*params):
    print('BEGIN',script,*params,flush=True)
    subprocess.run([sys.executable,'-B','-u','-X','utf8',str(ROOT/'scripts'/(script+'.py')),*params],check=True,cwd=ROOT)
def baseline():
    files=[D/'freeze.json']
    confirm(files[0])
    for n in ['D20','C20','D09','C09']:
        q=D/(n+'.json')
        confirm(q)
        assert stats(n)==load(q)['stats'] and (RUN/n/'adapter.txt').read_text()==sha(weight(n[1:]))
        files.append(q)
    for a in 'SP':
        files+=[D/a/'manifest.json',*paths(a)]
        confirm(D/a/'manifest.json')
    assert sha(paths('S')[1])==sha(paths('P')[1])
    put(D/'baseline.json',dump(dict(files=hashes(files))))
def train():
    baseline()
    for a in 'SP':
        for k in ('train','reload','export'):
            file=RUN/a/(k+'.json')
            if not file.exists():stage('train021',k,a)
            assert load(file)['complete']
        assert load(RUN/a/'reload.json')['max_loss_difference']<1e-4
        assert sha(gg(a))==load(RUN/a/'export.json')['gguf_sha256']
    x,y=[load(RUN/a/'train.json') for a in 'SP']
    assert x['before']==y['before'] and x['load_source']==y['load_source']==sha(AD/'adapter_model.safetensors')
    assert [r['ids'] for r in x['steps']]==[r['ids'] for r in y['steps']]
    assert load(D/'S/tokens.json')['supervised']==load(D/'P/tokens.json')['supervised']
def regression(a):
    from data_v004 import SYS as regsys
    qs=load(ROOT/'data/v018/evaluation.json')
    prompts=sum([qs[g] for g in ['new','fresh','transfer','probes']],[])
    assert len(prompts)==48
    ll.ADAPTER=weight(a)
    ll.benchmark(True,RUN/'history',label='v021'+a,system=regsys,modes=(False,),custom=prompts)
if __name__=='__main__':
    op=sys.argv[1]
    if op=='regression':regression(sys.argv[2])
    elif op=='all':
        train()
        for a in 'SP':
            if not (D/('C'+a+'.json')).exists():stage('eval021','D'+a,'C'+a)
        for a in 'SP':stage('session021','regression',a)
    elif op=='baseline':baseline()
