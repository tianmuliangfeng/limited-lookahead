"""Check an acquired hotel file and prepare two anonymous, paired replay inputs.

This script reads and never writes the original scores. See README.md.
"""
import argparse, gzip, hashlib, json
from decimal import Decimal, localcontext
from fractions import Fraction
from itertools import product
from math import exp
from pathlib import Path
from policy import Shape, by_mass, choose

HERE = Path(__file__).resolve().parent
ORDERS = ('type_first','area_first')
FIELDS = [('hotel','guesthouse','any'), ('cheap','moderate','expensive','any'),
          ('north','south','east','west','centre','any')]
sha = lambda b: hashlib.sha256(b).hexdigest()
encode = lambda obj: json.dumps(obj,separators=(',',':')).encode()


def inspect(doc, dev):
    size = 215 if dev else 103
    assert len(doc['rows'])==size, 'Acquisition has not completed.'
    assert len(doc['checks'])==18, 'Direct-path checks are pending.'
    assert doc['meta']['model']=='d7efb072e7724d25048a4fda0a3e10b04bdef5d06b1403a1c93bd9f1240a63c8'
    assert doc['meta']['dll']=='aacb073c9c0d30090dd3e56f49772545452ccc4fd311efbfdb7d1bba7bbb0bda'
    assert set(doc['paths'])==set(ORDERS)
    assert doc['fields']==['type','pricerange','area']
    assert list(map(tuple,doc['values']))==list(product(*FIELDS))
    if doc.get('anonymous'):
        assert [r['row'] for r in doc['rows']]==list(range(size))
    else:
        ids=[r['id'] for r in doc['rows']]
        assert len(set(ids))==size and ids==sorted(ids)
        assert len({r['prompt'] for r in doc['rows']})==size
    assert all(0<=r['gold']<72 for r in doc['rows'])
    assert all(len(r['edge_logp'])==len(doc['legal'])==len(doc['forks']) for r in doc['rows'])
    keys={(a['row'],a['order'],a['idx']) for a in doc['checks']}
    assert keys==set(product((0,size//2,size-1),ORDERS,(0,35,71)))
    forks={tuple(k):i for i,k in enumerate(doc['forks'])}
    diffs=[]
    for check in doc['checks']:
        tokens=doc['paths'][check['order']][check['idx']]
        row=doc['rows'][check['row']]
        assert len(tokens)==len(check['direct'])
        for j,tok in enumerate(tokens):
            idx=forks.get(tuple(tokens[:j]))
            if idx is not None and tok in doc['legal'][idx]:
                col=doc['legal'][idx].index(tok)
                delta=abs(check['direct'][j]-row['edge_logp'][idx][col])
                diffs.append(delta)
    assert len(diffs)==54
    print('independent path scores: different, compared, max difference in nats',
          sum(v!=0 for v in diffs),len(diffs),max(diffs),flush=True)
    return diffs


def ranked(shape,law):
    oracle={}
    for v,children in by_mass(shape,law).items():
        masses=[]
        s=Fraction(0)
        for u,weight in children:
            s+=weight
            masses.append((u,s))
        oracle[v]=masses
    return oracle


def recheck(shape,law,high):
    outputs=[]
    for weights in (law,high):
        q=ranked(shape,weights)
        outputs.append([choose(shape,q.__getitem__,Fraction(9,10),policy,depth)[0]
                        for policy,depth in [('path',0),('roll',1),('compact',shape.h-1)]])
    return [a!=b for a,b in zip(*outputs)]


def prepare(doc,order):
    paths=doc['paths'][order]
    shape=Shape(paths)
    assert shape.forks=={'type_first':16,'area_first':31}[order] and shape.h==3
    forks={tuple(k):i for i,k in enumerate(doc['forks'])}
    clean={'paths':paths,'rows':[]}
    changes=[0,0,0]
    for row in doc['rows']:
        law=[None]*shape.n
        high=[None]*shape.n
        def descend(v,mass,more):
            if v>=0:
                law[v]=mass
                high[v]=more
                return
            ix=forks[shape.prefix[v]]
            legal=doc['legal'][ix]
            lp=[row['edge_logp'][ix][legal.index(t)] for t in shape.children[v]]
            peak=max(lp)
            weight=[Fraction(exp(x-peak)) for x in lp]
            assert min(weight)>0
            with localcontext() as context:
                context.prec=80
                alt=[Fraction((Decimal(x)-Decimal(peak)).exp()) for x in lp]
            total,total_alt=sum(weight),sum(alt)
            for child,part,extra in zip(shape.children[v].values(),weight,alt):
                descend(child,mass*part/total,more*extra/total_alt)
        descend(shape.root,Fraction(1),Fraction(1))
        assert sum(law)==sum(high)==1
        for k,different in enumerate(recheck(shape,law,high)):
            changes[k]+=int(different)
        clean['rows'].append([row['gold'],[[v.numerator,v.denominator] for v in law]])
    print(order,'support changes on recomputing exponentials at 80 digits (Path, Roll 1, full)',*changes)
    return encode(clean)


def save_checked(path,payload):
    if path.exists():
        old=path.read_bytes()
        if path.suffix=='.gz':
            old=gzip.decompress(old)
        if old!=payload:
            raise ValueError(f'Output differs from {path}. Provide a fresh destination using --out.')
        return
    with path.open('xb') as f:
        if path.suffix=='.gz':
            with gzip.GzipFile(filename='',fileobj=f,mode='wb',mtime=0) as z:
                z.write(payload)
        else:
            f.write(payload)


if __name__=='__main__':
    if not __debug__: raise RuntimeError('Enable assertions')
    parser=argparse.ArgumentParser()
    parser.add_argument('edges',type=Path)
    parser.add_argument('--dev',action='store_true')
    parser.add_argument('--data',type=Path,help='Optional dev1.json and dev2.json directory to check against the frozen eligibility manifest')
    parser.add_argument('--pilot',type=Path,help='Optional pilot file for a disjointness check')
    parser.add_argument('--out',type=Path,default=HERE)
    args=parser.parse_args()
    raw=args.edges.read_bytes()
    if args.edges.suffix=='.gz':
        raw=gzip.decompress(raw)
    doc=json.loads(raw)
    assert not doc.get('anonymous') or (not args.data and not args.pilot)
    delta=inspect(doc,args.dev)
    if args.data:
        import sys
        sys.path.insert(0,str(HERE.parent/'development'))
        import acquire
        assert args.dev
        expected=[(k,t,g,acquire.c.text(prompt)) for k,t,g,prompt in acquire.eligible(args.data)]
        assert [(r['id'],r['turn'],r['gold'],r['prompt']) for r in doc['rows']]==expected
        print('All development rows match the ordered eligibility manifest.')
    if args.pilot:
        old=json.loads(args.pilot.read_bytes())
        assert args.dev and doc['paths']==old['paths'] and doc['legal']==old['legal']
        for field in ['id','prompt']:
            assert not ({r[field] for r in doc['rows']} & {r[field] for r in old['rows']})
        print('The two data sets have disjoint IDs and prompts.')
    args.out.mkdir(parents=True,exist_ok=True)
    prefix='dev' if args.dev else 'hotel'
    payloads=[prepare(doc,k) for k in ORDERS]
    for k,raw in zip(ORDERS,payloads):
        save_checked(args.out/(prefix+'_'+k+'.json.gz'), raw)
        print(k,sha(raw))
    save_checked(args.out/(prefix+'_direct.json'), encode(delta))
    # Keep the unnormalized scores for a separate numerical sensitivity test.
    # No dialogue, labels outside the declared schema or original IDs are stored.
    info={k:doc[k] for k in ['paths','legal','fields','values','forks','checks']}
    info['meta']={k:doc['meta'][k] for k in ['model','dll','backend','threads']}
    info['anonymous']=True
    info['rows']=[dict(gold=r['gold'],edge_logp=r['edge_logp'],row=i)
                  for i,r in enumerate(doc['rows'])]
    save_checked(args.out/(prefix+'_branches.json.gz'),encode(info))
