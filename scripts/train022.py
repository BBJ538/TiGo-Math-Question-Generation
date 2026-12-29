"""Independent continuation of v0.21S. Same optimizer and sequence handling as train020."""
from core022 import *
import threading,math
ARM=sys.argv[2]
assert ARM in ('T','G','T2','G2')
MAIN=D
D=MAIN/ARM
RUN=RUN/ARM
OLD=W
AD=adapter(ARM)
TRAIN,VALID=paths(ARM)
def verify_data():
    m=load(D/'manifest.json')
    for key,value in m['files'].items():assert sha(ROOT/key)==value,key
    assert sha(TRAIN)==m['train_sha'] and sha(VALID)==m['validation_sha']
    return m
def check_batches(tok,p,torch):
    m=verify_data()
    p.SEED=m['seed']
    p.DATASET=dataset(ARM)
    rows,ts=p.dataset(tok,'train');val,vs=p.dataset(tok,'validation')
    assert (len(rows),len(val),ts,vs)==(192,40,m['train_sha'],m['validation_sha'])
    from import_v013 import read
    for r,a in zip(rows+val,read(TRAIN)+read(VALID),strict=True):
        assert r[0]==a['id'] and r[1].shape==r[2].shape and r[1].shape[1]<=1024
        target=tok.encode(a['messages'][2]['content'],add_special_tokens=False)+[tok.eos_token_id]
        assert r[2][0,-len(target):].tolist()==target and r[1][0,-len(target):].tolist()==target
        assert torch.all(r[2][0,:-len(target)]==-100)
        if a['task']!='retain':
            assert tok.apply_chat_template(a['messages'][:-1],tokenize=False,enable_thinking=False,add_generation_prompt=True)==mkprompt(a['messages'][1]['content'])
    stats=dict(train_tokens=sum(x[1].numel() for x in rows),max_length=max(x[1].numel() for x in rows+val),supervised=sum(int((x[2]!=-100).sum()) for x in rows),train=len(rows),validation=len(val),seed=p.SEED)
    print('Data',stats,flush=True)
    put(D/'tokens.json',dump(stats))
    return rows,val
def run(stage):
    from verify_v005_qlora import p,core,PeftModel,AutoTokenizer,torch,batches,sample_vram,run as prior
    if stage in ('reload','export'):
        verify_data()
        prior(stage,1,dataset=dataset(ARM),folder=RUN,adapter=AD,manifest_path=D/'manifest.json')
        return
    confirm(MAIN/'freeze.json')
    tok=AutoTokenizer.from_pretrained(core.BASE,local_files_only=True,trust_remote_code=False)
    rows,val=check_batches(tok,p,torch)
    if stage=='prepare':return
    assert stage=='train'
    confirm(MAIN/'baseline.json')
    for route in ('Splain','Pplain','Ssplit','Psplit'):
        confirm(MAIN/(route+'.json'))
    path=RUN/'train.json'
    assert not path.exists() and not AD.exists()
    from safetensors.torch import load_file
    from peft import get_peft_model_state_dict
    cfg=load(OLD.parent/'adapter_config.json')
    assert cfg['base_model_name_or_path']==core.REPO and cfg['revision']==core.REV
    assert (cfg['r'],cfg['lora_alpha'],cfg['lora_dropout'],set(cfg['target_modules']))==(16,32,.05,{'q_proj','v_proj'})
    used,total,gpu=sample_vram()
    stats=dict(start_mib=used,total_mib=total,card_peak_mib=used,samples=0,max_working_set_mib=0,min_available_ram_mib=10**7)
    stop=threading.Event();watch=threading.Thread(target=core.monitor,args=(stats,stop),daemon=True)
    start=time.perf_counter();watch.start()
    info=dict(load_source=sha(OLD.parent/'adapter_model.safetensors'),base=core.REPO,revision=core.REV,weight_sha256=core.SHA,
              lr=.00005,batch_size=1,gradient_accumulation=8,epochs=1,seed=p.SEED,resource_use=stats,gpu=gpu,
              train_sha=sha(TRAIN),validation_sha=sha(VALID),steps=[],complete=False)
    try:
        base=core.load_base()
        net=PeftModel.from_pretrained(base,OLD.parent,is_trainable=True,local_files_only=True)
        params=[v for v in net.parameters() if v.requires_grad]
        assert len(params)==144 and all(v.is_cuda and v.dtype==torch.float32 for v in params)
        saved=load_file(OLD.parent/'adapter_model.safetensors')
        actual=get_peft_model_state_dict(net)
        assert set(actual)==set(saved) and all(torch.equal(saved[k],actual[k].detach().cpu()) for k in actual)
        info['trainable_parameters']=sum(v.numel() for v in params)
        print('Exact match with source adapter',info['trainable_parameters'],flush=True)
        info['before']=core.evaluate(net,val,compare=True)
        print('Before',info['before']['mean'],flush=True)
        torch.cuda.empty_cache()
        net.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
        net.train()
        p.set_seed(p.SEED)
        opt=torch.optim.AdamW(params,lr=info['lr'],weight_decay=.01,foreach=False)
        stats['training_peak_mib']=0
        begin=time.perf_counter()
        for ep,batch in batches(rows,1,192):
            opt.zero_grad(set_to_none=True)
            marker=params[1].detach().clone()
            loss=0.
            for r in batch:
                li=core.loss(net,r)/len(batch)
                assert torch.isfinite(li),r[0]
                li.backward();loss+=li.item()
            if not info['steps']:
                assert all(v.grad is not None and torch.isfinite(v.grad).all() for v in params)
                info['first_batch_mib']=sample_vram()[0]
            norm=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True).item()
            opt.step()
            delta=(marker-params[1].detach()).abs().max().item()
            assert norm>0 and 0<delta<math.inf
            step=dict(update=len(info['steps'])+1,ids=[r[0] for r in batch],tokens=[r[1].numel() for r in batch],
                      loss=loss,grad_norm=norm,delta=delta,elapsed=round(time.perf_counter()-begin,2))
            info['steps'].append(step)
            put(RUN/'updates'/f"{step['update']:02}.json",dump(step))
            print('update',step['update'],round(loss,5),step['elapsed'],stats['card_peak_mib'],flush=True)
        assert len(info['steps'])==24 and set(i for st in info['steps'] for i in st['ids'])==set(r[0] for r in rows)
        info['train_seconds']=time.perf_counter()-begin
        info['training_card_peak_mib']=stats.pop('training_peak_mib')
        net.gradient_checkpointing_disable()
        opt.zero_grad(set_to_none=True)
        info['after']=core.evaluate(net,val)
        print('After',info['after']['mean'],flush=True)
        net.peft_config['default'].base_model_name_or_path=core.REPO
        net.peft_config['default'].revision=core.REV
        net.save_pretrained(AD,save_embedding_layers=False,safe_serialization=True)
        info['adapter_sha256']=sha(AD/'adapter_model.safetensors')
        assert info['adapter_sha256']!=info['load_source']==sha(OLD.parent/'adapter_model.safetensors')
        info['complete']=True
    finally:
        stop.set();watch.join();info['seconds']=time.perf_counter()-start
        put(path if info['complete'] else RUN/'diagnostic_failed.json',dump(info))
if __name__=='__main__':run(sys.argv[1])
