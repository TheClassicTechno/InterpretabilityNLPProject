"""Exact causal suffix replay. Earlier token K,V stay fixed for final-token edits."""
import json,torch as t
from transformers import GPT2LMHeadModel
from .data import GPT,ROOT,years
t.set_num_threads(5)
model=GPT2LMHeadModel.from_pretrained(GPT,attn_implementation='eager').double().eval().requires_grad_(False)
m=model.transformer
W=model.lm_head.weight
def rows(task,split):
    return json.loads((ROOT/(task+'.json')).read_text())[split]
def pd(p,y):
    return (p*t.where(t.arange(100)>y[:,None],1.,-1.)).sum(-1)

class Cache:
    def __init__(self,task,data,key='c'):
        self.task=task
        ids=[t.tensor(e[key+'ids']) for e in data]
        self.ids=t.nn.utils.rnn.pad_sequence(ids,batch_first=True)
        self.n=len(data)
        self.y=t.tensor([e['target'] for e in data])
        self.f=t.tensor([e['foil'] for e in data])
        self.last=t.tensor([len(a)-1 for a in ids])
        self.i=t.arange(self.n)
        self.mask=t.arange(self.ids.size(1))<self.last[:,None]
        self.z,self.mlp,self.x,self.kv=[],[],[],[]
        hooks=[]
        def save(mod,args):
            self.z.append(args[0][self.i,self.last].reshape(-1,12,64))
        def store(mod,args,out):
            self.mlp.append(out[self.i,self.last])
        def kv(mod,args,out):
            self.kv.append(out[:,:,768:].contiguous().view(self.n,-1,2,12,64))
        def pre(mod,args):
            self.x.append(args[0][self.i,self.last])
        try:
            for b in m.h:
                hooks.extend([b.attn.c_proj.register_forward_pre_hook(save),
                  b.mlp.register_forward_hook(store),b.attn.c_attn.register_forward_hook(kv),
                  b.register_forward_pre_hook(pre)])
            self.base=m(self.ids,use_cache=False).last_hidden_state[self.i,self.last]
        finally:
            for h in hooks: h.remove()
    def output(self,x):
        if self.task=='ioi':
            return (x*(W[self.y]-W[self.f])).sum(-1)
        return pd((x@W.T).softmax(-1)[:,years],self.y)
    def replay(self,edits):
        # Keys (layer, head), -1 denotes an MLP. Values broadcast over examples.
        start=min(l for l,h in edits)
        x=self.x[start]
        for l in range(start,12):
            b=m.h[l]
            if l==start:
                z=self.z[l].clone()
            else:
                q,k,v=b.attn.c_attn(b.ln_1(x)).view(self.n,3,12,64).unbind(1)
                keys,values=self.kv[l].unbind(2)
                keys=keys.clone()
                values=values.clone()
                keys[self.i,self.last]=k
                values[self.i,self.last]=v
                scores=q.unsqueeze(2)@keys.permute(0,2,3,1)
                pad=t.arange(self.ids.size(1))>self.last[:,None]
                a=scores.div(8).masked_fill(pad[:,None,None,:],-t.inf).softmax(-1)
                z=(a@values.transpose(1,2)).squeeze(2)
            for (layer,h),val in edits.items():
                if layer==l and h>=0: z[:,h]=val
            x=x+b.attn.c_proj(z.flatten(1))
            x=x+(edits[l,-1] if (l,-1) in edits else b.mlp(b.ln_2(x)))
        return m.ln_f(x)
    def run(self,edits):
        return self.output(self.replay(edits))
    def get(self,site):
        l,h=site
        return self.mlp[l] if h<0 else self.z[l][:,h]
    def patch(self,sites):
        return {s:self.get(s) for s in sites}

def native(c,edits):
    hooks=[]
    def edit(z,l):
        z=z.clone()
        for (layer,h),v in edits.items():
            if l==layer: z[c.i,c.last,h*64:h*64+64]=v
        return z
    try:
        for l in set(k[0] for k in edits):
            hooks.append(m.h[l].attn.c_proj.register_forward_pre_hook(lambda mod,args,l=l:(edit(args[0],l),)))
        return m(c.ids,use_cache=False).last_hidden_state[c.i,c.last]
    finally:
        for h in hooks: h.remove()

A=(9,6)
B=[(10,h) for h in [1,2,6,10]]+[(11,2),(11,9)]
def repair(c,a=A,b=B,val=0.):
    lesion={a:val}
    return c.run(lesion)-c.run({**lesion,**c.patch(b)})
