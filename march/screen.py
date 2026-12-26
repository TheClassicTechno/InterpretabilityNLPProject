from .model import *
import random,sys,time
heads=[(l,h) for l in range(12) for h in range(12)]
def screen(task):
    r=random.Random(20270104)
    data=rows(task,'discovery')
    c,k=Cache(task,data),Cache(task,data,'k')
    base=k.output(k.base)
    src=c.output(c.base)
    curve={}
    drops={}
    for site in heads:
        curve[site]=k.run(c.patch([site]))-base
        if task=='gt' and site[0]<10:
            drops[site]=src-c.run({site:0.})
        if site[1]==11: print(task,site,time.time(),flush=True)
    top=sorted(heads,key=lambda h:-curve[h].mean())[:5]
    controls=[]
    for l,h in top:
        controls.append(r.choice([s for s in heads if s[0]==l and s not in top+controls]))
    a,b=A,B
    if task=='gt':
        a=max(drops,key=lambda h:drops[h].mean())
        assert drops[a].mean()>0
        candidates=[h for h in heads if h[0]>a[0]]
        resp={h:repair(c,a,[h]) for h in candidates}
        b=sorted(candidates,key=lambda h:-resp[h].mean())[:2]
    else: resp={}
    sets=[]
    for i in range(20):
        group=[]
        for l,h in b:
            pool=[s for s in heads if s[0]==l and s not in b+group and
                  (task!='ioi' or s not in [(10,0),(10,7),(11,10)])]
            group.append(r.choice(pool))
        sets.append(group)
    result=dict(top=top,controls=controls,a=a,b=b,sets=sets)
    for name,d in [('recovery',curve),('drop',drops),('response',resp)]:
        result[name]={f'{l}.{h}':v.tolist() for (l,h),v in d.items()}
    (ROOT/'runs'/f'{task}_selection.json').write_text(json.dumps(result))
    print(top,a,b)
if __name__=='__main__': screen(sys.argv[1])
