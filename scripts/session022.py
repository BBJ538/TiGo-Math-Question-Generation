"""All GPU stages serialized. Preserve completed outputs."""
from eval022 import *
os.environ.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false',PYTHONFAULTHANDLER='1',HF_ENABLE_PARALLEL_LOADING='false')
def stage(script,*params):
    print('BEGIN',script,*params,flush=True)
    subprocess.run([sys.executable,'-B','-u','-X','utf8',str(ROOT/'scripts'/(script+'.py')),*params],check=True,cwd=ROOT)
def baseline():
    files=[D/'freeze.json'];confirm(files[0])
    for a in 'SP':
        for n,g,s in configs(a):
            score=D/(n+'_scores.json')
            assert load(score)==counts(n,g,s,a)
            files.extend([D/(n+'.json'),score])
    for a in 'TG':
        files+=[D/a/'manifest.json',*paths(a)]
        confirm(D/a/'manifest.json')
    assert sha(paths('T')[1])==sha(paths('G')[1])
    put(D/'baseline.json',dump(dict(files=hashes(files))))
def train():
    baseline()
    for a in 'TG':
        for k in ('train','reload','export'):
            if not (RUN/a/(k+'.json')).exists():stage('train022',k,a)
            assert load(RUN/a/(k+'.json'))['complete']
        assert load(RUN/a/'reload.json')['max_loss_difference']<1e-4
        assert weight(a)==gg(a)
    x,y=[load(RUN/a/'train.json') for a in 'TG']
    assert x['before']==y['before'] and x['load_source']==y['load_source']==sha(W.parent/'adapter_model.safetensors')
    assert [s['ids'] for s in x['steps']]==[s['ids'] for s in y['steps']]
    assert load(D/'T/tokens.json')['supervised']==load(D/'G/tokens.json')['supervised']
if __name__=='__main__':
    if sys.argv[1]=='all':
        train()
        for a in 'TG':
            if not (D/(a+'alt_scores.json')).exists():stage('eval022','run',a)
        for a in 'TGSP':
            if a in 'TG':stage('eval022','history',a)
            stage('eval022','free',a)
    if sys.argv[1]=='baseline':baseline()
