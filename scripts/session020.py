"""Sequential phases so NF4 training and local GGUF evaluation never overlap."""
import sys,subprocess,time
from eval020 import *
def stage(script,*args):
    print('BEGIN',script,args,flush=True)
    subprocess.run([sys.executable,'-B','-u','-X','utf8',str(ROOT/'scripts'/script),*args],check=True,cwd=ROOT)
def regression():
    from data_v004 import SYS as regsys
    qs=load(ROOT/'data/v018/evaluation.json')
    folder=RUN/'history'
    folder.mkdir(exist_ok=True,parents=True)
    prompts=sum([qs[g] for g in ['new','fresh','transfer','probes']],[])
    assert len(prompts)==48 and sha(W)==load(RUN/'export.json')['gguf_sha256']
    ll.ADAPTER=W
    ll.benchmark(True,folder,label='v020',system=regsys,modes=(False,),custom=prompts)
if __name__=='__main__':
    if sys.argv[1]=='regression':regression()
    elif sys.argv[1]=='train':
        stage('score020.py','before')
        for key in ['train','reload','export']:
            if not (RUN/(key+'.json')).exists():stage('train020.py',key)
            assert load(RUN/(key+'.json'))['complete']
    elif sys.argv[1]=='test':
        stage('eval020.py','D20','old20','C20')
        stage('score020.py','after')
        stage('extra020.py','run')
        stage('session020.py','regression')
