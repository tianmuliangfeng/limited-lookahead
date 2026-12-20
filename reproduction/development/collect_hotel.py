"""CPU scores for canonical MultiWOZ 2.2 hotel-search calls."""
import argparse,hashlib,itertools,json,os,sys,time
from collections import defaultdict
from pathlib import Path
os.environ.update(OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="3",MKL_NUM_THREADS="1")
import numpy as np
root=Path(__file__).resolve().parent
from native_hotel import Llama
D={'type':('hotel','guesthouse','any'),'pricerange':('cheap','moderate','expensive','any'),
   'area':('north','south','east','west','centre','any')}
VALUES=list(itertools.product(*D.values()))
ORDERS={'type_first':tuple(D),'area_first':tuple(reversed(D))}
DATA_HASH="d6f43876cf130fdb2dfa8f96bc056b0995354137f02122e004925d01264ed386"
MODEL_HASH="d7efb072e7724d25048a4fda0a3e10b04bdef5d06b1403a1c93bd9f1240a63c8"
def sha(b):return hashlib.sha256(b).hexdigest()
def text(x):return sha(x.encode('utf8'))
def requests(src):
    assert sha(src.read_bytes())==DATA_HASH
    rows=[]
    for d in json.loads(src.read_text(encoding='utf8')):
        dialog=[]
        for t in d['turns']:
            dialog.append(t['speaker']+': '+t['utterance'])
            if t['speaker']!='USER':continue
            s=next((f.get('state',{}) for f in t['frames'] if f['service']=='hotel'),{})
            if s.get('active_intent')!='find_hotel':continue
            fields=[]
            for k in D:
                vs=s['slot_values'].get('hotel-'+k,['dontcare'])
                assert len(vs)==1
                value='any' if vs[0]=='dontcare' else vs[0]
                assert value in D[k]
                fields.append(value)
            if fields.count('any')>1:continue
            prompt=('Extract the current hotel search constraints from this dialogue. '
                'Return one JSON call to search_hotels with arguments type, pricerange and area. '
                'Use any for missing or unrestricted values. '
                'Allowed type: hotel, guesthouse, any. Allowed pricerange: cheap, moderate, expensive, any. '
                'Allowed area: north, south, east, west, centre, any.\n'+'\n'.join(dialog)+'\nJSON:')
            rows.append((text(d['dialogue_id']),t['turn_id'],VALUES.index(tuple(fields)),prompt))
            break
    assert len(rows)==len(set(r[0]for r in rows))==103
    return sorted(rows)
def render(vals,order):
    dic=dict(zip(D,vals))
    return ' '+json.dumps({'name':'search_hotels','arguments':{k:dic[k] for k in order}},separators=(',',':'))+'\n'
def shape(model):
    forks=defaultdict(set)
    paths={}
    raw=[]
    for name,order in ORDERS.items():
        calls=[render(v,order) for v in VALUES]
        ts=paths[name]=[model.encode(x) for x in calls]
        raw.extend(zip(calls,ts))
        edges=defaultdict(set)
        for t in ts:
            for j,n in enumerate(t):edges[t[:j]].add(n)
        assert len(set(ts))==72 and set(ts).isdisjoint(edges)
        for k,v in edges.items():
            if len(v)>1:forks[k].update(v)
    prefixes=sorted({t[:j]for t in forks for j in range(len(t)+1)},key=lambda t:(len(t),t))
    forks={k:sorted(forks[k])for k in prefixes if k in forks}
    internal={k[:-1] for k in prefixes if k}
    seqs=[k for k in prefixes if k not in internal]
    assert len(seqs)<=64 and all(any(t[:len(k)]==k for t in seqs) for k in prefixes)
    return paths,raw,prefixes,forks,seqs
def main(a):
    cases=requests(a.data)
    h=hashlib.sha256()
    with a.model.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    assert h.hexdigest()==MODEL_HASH
    m=Llama(a.bin,a.model)
    try:
        paths,raw,pre,legal,seqs=shape(m)
        meta=dict(data=DATA_HASH,model=MODEL_HASH,dll=sha((a.bin/'llama.dll').read_bytes()),backend='llama.cpp b11669',threads=3,
                  protocol=text((root/'protocol.md').read_text(encoding='utf8')),numpy=np.__version__)
        obj=dict(meta=meta,fields=list(D),values=VALUES,paths=paths,forks=list(legal),legal=list(legal.values()),
                 states=len(pre),sequences=len(seqs),rows=[],checks=[])
        print('forks',len(legal),'states',len(pre),'sequences',len(seqs),flush=True)
        if a.out.exists():
            old=json.loads(a.out.read_text())
            assert old['meta']==meta and old['paths']==json.loads(json.dumps(paths))
            obj['rows']=old['rows']
            for row,(key,tid,y,q) in zip(obj['rows'],cases):
                assert (row['id'],row['gold'],row['prompt'])==(key,y,text(q))
        def save():
            tmp=a.out.with_suffix('.part')
            tmp.write_text(json.dumps(obj,separators=(',',':'))+'\n',encoding='utf8')
            tmp.replace(a.out)
        for i,(key,tid,y,q) in enumerate(cases):
            if i<len(obj['rows']):continue
            u=m.encode(q)
            assert all(m.encode(q+s)==u+t for s,t in raw)
            start=time.perf_counter()
            lp=m.evaluate(u,pre,seqs,legal)
            sec=time.perf_counter()-start
            obj['rows'].append(dict(id=key,turn=tid,gold=y,prompt=text(q),tokens=len(u),edge_logp=lp,seconds=sec))
            save()
            print(i+1,round(sec,2),flush=True)
        # Check the first, middle and last rows of either sample, as in prepare.py.
        for i in (0, len(cases) // 2, len(cases) - 1):
            u=m.encode(cases[i][3])
            for name,ts in paths.items():
                for j in [0,35,71]:
                    t=ts[j]
                    scores=m.direct(u,t)
                    obj['checks'].append(dict(row=i,order=name,idx=j,direct=scores))
            print("checked",i,flush=True)
        save()
    finally:m.close()
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('bin','model','data','out'):p.add_argument('--'+k,required=True,type=Path)
    main(p.parse_args())
