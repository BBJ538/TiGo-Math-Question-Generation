"""Weighted mean on one endpoint. No changes to training inputs, inference or validation."""
from contextlib import contextmanager
import json
import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

def combine(losses,w):
    return (losses.sum()+(w-1)*losses[-1])/(len(losses)+w-1)

def unit_test():
    x=torch.linspace(-3,3,5*9,dtype=torch.float64).reshape(5,9).requires_grad_()
    y=torch.tensor([1,5,5,3,2])
    for w in (1,12):
        f=combine(F.cross_entropy(x,y,reduction='none'),w)
        weights=torch.ones(9,dtype=x.dtype)
        weights[2]=w
        ref=F.cross_entropy(x,y,weight=weights)
        torch.testing.assert_close(f,ref)
        torch.testing.assert_close(torch.autograd.grad(f,x)[0],torch.autograd.grad(ref,x)[0])
    print('PASS: weighted loss and gradients')

@contextmanager
def weighted(targets,w,run):
    import verify_8b_qlora as core
    from transformers import AutoTokenizer
    eos=AutoTokenizer.from_pretrained(core.BASE,local_files_only=True).eos_token_id
    original=core.loss
    seen=[]
    def loss(net,row,compare=False):
        key,ids,labels=row
        if not net.training or key not in targets:
            return original(net,row,compare)
        assert not compare and key not in seen and labels[0,-1].item()==eos
        assert (labels==eos).sum().item()==1
        base=net.get_base_model()
        x=base.get_input_embeddings()(ids).to('cuda')
        h=base.model(inputs_embeds=x,use_cache=False,return_dict=True).last_hidden_state
        y=labels[0,1:].to('cuda')
        mask=y.ne(-100)
        h=h[0,:-1][mask]
        y=y[mask]
        def project(a,b):
            return F.cross_entropy(base.lm_head(a).float(),b,reduction='none')
        parts=[checkpoint(project,a,b,use_reentrant=False) for a,b in zip(h.split(core.CHUNK),y.split(core.CHUNK))]
        ce=torch.cat(parts)
        seen.append(key)
        with (run/'eos.jsonl').open('a',encoding='utf8') as f:
            f.write(json.dumps(dict(id=key,targets=len(y),eos=eos,weight=w,terminal_ce=ce[-1].detach().item()))+'\n')
        return combine(ce,w)
    core.loss=loss
    try:yield seen
    finally:core.loss=original
if __name__=='__main__':unit_test()
