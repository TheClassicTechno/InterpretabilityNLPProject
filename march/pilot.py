import math,time,numpy as np
from .model import *
t0=time.time()
out={}
for task in ['ioi','gt']:
    data=rows(task,'pilot')
    c,k=Cache(task,data),Cache(task,data,'k')
    s=c.output(c.base)
    gap=s-k.output(k.base)
    result=dict(clean=s.mean().item(),gap=gap.mean().item(),se=gap.std().item()/10)
    if task=='ioi':
        r=repair(c)
        result.update(sd=r.std().item(),needed=math.ceil((28*r.std().item())**2))
    print(task,result,time.time()-t0,flush=True)
    sub=Cache(task,data[:32])
    for name,edits in [('noop',sub.patch([(0,1)])),('patch',{(5,4):k.z[5][:32,4]}),
                        ('freeze',{A:0.,**sub.patch(B)})]:
        a,b=sub.replay(edits)@W.T,native(sub,edits)@W.T
        result[name+"_raw"]=(a-b).abs().max().item()
        err=(a.log_softmax(1)-b.log_softmax(1)).abs().max().item()
        print(name,err,flush=True)
        result[name]=err
        assert max(err,result[name+"_raw"])<=1e-4
    assert t.equal(native(sub,{}),sub.base)
    out[task]=result
(ROOT/'runs/pilot.json').write_text(json.dumps(out,indent=2))
