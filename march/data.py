import random, json, hashlib
from pathlib import Path
from transformers import AutoTokenizer
from src.dataset import get_ioi_tasks, _IOI_PLACES

ROOT=Path(__file__).resolve().parent
GPT=Path.home()/'.cache/huggingface/hub/models--gpt2/snapshots/607a30d783dfa663caf39e06633721c8d4cfcd7e'
tok=AutoTokenizer.from_pretrained(GPT)
seed=20270104
splits=dict(pilot=100,discovery=200,fit=200,tune=100,test=600)
def one(s):
    ids=tok.encode(s)
    assert len(ids)==1,s
    return ids[0]
years=[one(f'{i:02}') for i in range(100)]
def encode(row):
    for k in ['c','k','alt','neutral']:
        row[k+'ids']=tok.encode(row[k])
    for k in ['kids','altids','neutralids']:
        assert len(row[k])==len(row['cids'])
        assert sum(a!=b for a,b in zip(row[k],row['cids']))==1
    return row

def ioi(r):
    seen=set()
    counts={'ABBA':0,'BABA':0}
    for e in get_ioi_tasks(tok,3600,seed):
        a,b=e['io'],e['s']
        key=tuple(sorted([a,b]))
        c=e['prompt']
        places=[p for p in _IOI_PLACES if ' '+p in c]
        if not places or key in seen or counts[e['order']]>min(counts.values()): continue
        p=places[0]
        j=c.rindex(b)
        alt=c[:j]+a+c[j+len(b):]
        neutral=c.replace(' '+p,' '+r.choice([q for q in _IOI_PLACES if q!=p]))
        row=encode(dict(c=c,k=e['abc_prompt'],alt=alt,neutral=neutral,group=key,
                        target=one(a),foil=one(b),template=e['template'],order=e['order']))
        assert all(tok.encode(c+w)==row['cids']+[one(w)] for w in [a,b])
        seen.add(key)
        counts[e['order']]+=1
        yield row

def gt(r):
    nouns='war dynasty occupation siege campaign conflict treaty project festival expedition crisis revolution empire rebellion movement battle strike period'.split()
    nouns=[n for n in nouns if len(tok.encode(' '+n))==1]
    buckets=[[] for _ in range(10)]
    for cent in range(11,18):
        prefix=tok.encode(' '+str(cent))
        if len(prefix)!=1: continue
        valid=[y for y in range(1,99) if tok.encode(f' {cent}{y:02}')==prefix+[years[y]]]
        if 1 not in valid: continue
        for n in nouns:
            for y in valid[1:]:
                buckets[y//10].append((n,cent,y,valid))
    for b in buckets: r.shuffle(b)
    for i in range(1200):
        n,cent,y,valid=buckets[i%10].pop()
        def prompt(v,noun=n):
            return f'The {noun} lasted from the year {cent}{v:02} to the year {cent}'
        choices=[[v for v in valid if v>1 and (v-y)*sign>=20] for sign in [-1,1]]
        v=r.choice(r.choice([a for a in choices if a]))
        row=encode(dict(c=prompt(y),k=prompt(1),alt=prompt(v),neutral=prompt(y,r.choice([x for x in nouns if x!=n])),
                        group=(n,cent,y),target=y,foil=v,template=n))
        assert row['cids'][-1]==row['cids'][-6] and row['cids'][-5]==years[y],row
        yield row

if __name__=='__main__':
    for gen in [ioi,gt]:
        rows=gen(random.Random(seed))
        data={s:[next(rows) for _ in range(n)] for s,n in splits.items()}
        assert len({tuple(e['group']) for vals in data.values() for e in vals})==sum(splits.values())
        path=ROOT/(gen.__name__+'.json')
        path.write_text(json.dumps(data,sort_keys=True))
        print(path,hashlib.sha256(path.read_bytes()).hexdigest(),data['pilot'][0]['c'])
