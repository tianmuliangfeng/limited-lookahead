"""Deterministic replay of the finite-tree measurements in the paper.

Run with Python 3.10+ and NumPy. No model or network requests. See README.md.
"""
import argparse, csv, gzip, itertools, json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median
from mixture import Tree, P, Q
from continuation import solve
from policy import Shape, by_mass, choose, audit, frontier

HERE = Path(__file__).resolve().parent
if not __debug__:
    raise RuntimeError('Replay requires Python assertions.')

# Histogram of (type, price, area) in the frozen MultiWOZ hotel inventory.
# Each multiplicity counts distinct rows. Identifying attributes are unnecessary.
FIELDS = [('hotel','guesthouse','any'),('cheap','moderate','expensive','any'),
          ('north','south','east','west','centre','any')]
CALLS = list(itertools.product(*FIELDS))
HIST = {
    ('guesthouse','moderate','north'):9, ('guesthouse','moderate','east'):3,
    ('guesthouse','cheap','east'):3, ('guesthouse','cheap','centre'):2,
    ('hotel','moderate','north'):2, ('guesthouse','moderate','south'):2,
    ('guesthouse','cheap','north'):2, ('hotel','expensive','centre'):2,
    ('hotel','moderate','centre'):1, ('hotel','expensive','east'):1,
    ('guesthouse','cheap','west'):1, ('guesthouse','moderate','west'):1,
    ('hotel','expensive','west'):1, ('guesthouse','cheap','south'):1,
    ('hotel','cheap','west'):1, ('hotel','expensive','south'):1,
}
RECORDS = list(Counter(HIST).elements())
LOOKUP = [{i for i, rec in enumerate(RECORDS)
           if all(a=='any' or a==b for a,b in zip(call,rec))} for call in CALLS]
assert len(RECORDS)==33 and len(CALLS)==72 and sum(map(bool,LOOKUP))==56


def local(shape, oracle, law, tau, gold, scheduled):
    """Integrate the local randomized policy over every subdivision of seed mass."""
    leaves = {}
    A = P**(-tau)
    def visit(v, groups, depth):
        if not groups:
            return
        if v >= 0:
            leaves[v] = [sum(m*x**j for x,m in groups) for j in range(3)]
            return
        fraction = Q(depth+1,shape.h) if scheduled and shape.height[v]>1 else Q(1)
        budget = 1 + fraction*(A-1) - sum(m*x**tau for x,m in groups)
        assert budget >= 0
        kids = oracle[v]
        n = len(kids)
        allocation = {(i,n):m for i,(x,m) in enumerate(groups)}
        weights = [s**(-tau) for _,s in kids]
        prices = sorted((x**tau*(weights[j-1]-weights[j]),i,-j)
                        for i,(x,m) in enumerate(groups) for j in range(1,n))
        for price,i,neg in prices:
            if budget == 0:
                break
            j = -neg
            quantity = min(budget/price,allocation[i,j+1])
            allocation[i,j+1] -= quantity
            allocation[i,j] = quantity
            budget -= price*quantity
        assert sum(allocation.values()) == sum(m for x,m in groups)
        for rank,(u,_) in enumerate(kids):
            child = defaultdict(Q)
            for (i,j),mass in allocation.items():
                if j > rank and mass:
                    child[groups[i][0]/kids[j-1][1]] += mass
            visit(u,list(child.items()),depth+1)
    visit(shape.root,[(Q(1),Q(1))],0)
    assert sum(law[i]*v[1] for i,v in leaves.items()) == 1
    assert all(v[tau]<=A and v[1]<=1/P for v in leaves.values())
    count = sum(v[0] for v in leaves.values())
    unique = sum(2*v[0]-v[0]**2 for v in leaves.values())
    excess = max([Q(0)] + [law[i]**2*(v[2]-P**-2) for i,v in leaves.items()])
    _,one,two = leaves.get(gold,(0,0,0))
    hit = 2*law[gold]*one - law[gold]**2*(one**2 if tau==1 else two)
    assert 0<=hit<=1 and count<=unique<=2*count
    return count,unique,excess,hit


def evaluate(shape, law, gold, hotel):
    """Solve a single request and recover all retained calls and query counts."""
    assert sum(law)==1 and min(law)>0 and len(law)==shape.n
    groups = by_mass(shape,law)
    oracle = {v:tuple(zip([u for u,_ in kids],itertools.accumulate(a for _,a in kids)))
              for v,kids in groups.items()}
    assert all(kids[-1][1] == 1 for kids in oracle.values())
    row = dict(gold=gold)
    for tag, ell in [('path',0), ('roll',1), ('compact',shape.h-1)]:
        mask,root,reads,_ = choose(shape,oracle.__getitem__,P,tag,ell)
        audit(shape,law,groups,P,mask,root)
        row[tag] = mask.bit_count()
        row[tag+'_mask'] = hex(mask)
        row[tag+'_reads'] = reads.bit_count()
        if hotel:
            hits = set().union(*(LOOKUP[i] for i in range(shape.n) if (mask>>i)&1))
            row[tag+'_records'] = len(hits)
            row[tag+'_match'] = sum(1<<i for i in hits & LOOKUP[gold])
    base = row['compact']
    assert base == min(k for k,z in frontier(shape,groups) if z>=P)
    tree=Tree(shape,oracle)
    for tau in (1,2):
        s = str(tau)
        count,unique,excess,hit = local(shape, oracle, law,tau,gold,True)
        row['scheduled'+s] = float(count)
        row['myopic'+s] = float(local(shape,oracle,law,tau,gold,False)[0])
        if tau==1:
            row['violation'] = int(excess>0)
            row['excess_pp'] = float(100*excess)
            row['large_violation'] = int(excess > Q(1,10000))
            row['fresh'] = float(unique)
            row['fresh_hit_pp'] = float(100*hit)
            fresh, fresh_hit = unique,hit
        else:
            assert excess==0
            row['shared'] = float(count)
            row['shared_hit_pp'] = float(100*hit)
            row['delta_hit_pp'] = float(100*(hit-fresh_hit))
            row['cmp'] = (count>fresh)-(count<fresh)
        lo,hi,_ = tree.solve(tau,base)
        fl,fu = solve(tree,tau)
        assert 0<=hi-lo<1e-6 and 0<=fu-fl<1e-6
        assert lo<=fu and fl<=count and lo<=row['myopic'+s]
        row['M'+s] = (lo+hi)/2
        row['F'+s] = float((fl+fu)/2)
        row['M_width'+s] = hi-lo
        row['F_width'+s] = float(fu-fl)
    return row


def panel(name, directory=HERE):
    doc = json.loads(gzip.decompress((directory/(name+'.json.gz')).read_bytes()))
    shape = Shape(doc['paths'])
    print(name,len(doc['rows']),'requests',shape.n,'leaves',shape.forks,'forks',shape.h,'levels',flush=True)
    rows = []
    for n,(g,weights) in enumerate(doc['rows']):
        try:
            row = evaluate(shape,[Q(i,j) for i,j in weights],g,name!='mask_trie')
        except Exception:
            print('Diagnostic row index',n,flush=True)
            raise
        rows.append(dict(row=n, **row))
    def avg(k):
        return mean(r[k] for r in rows)
    def total(k):
        return sum(r[k] for r in rows)
    print('  pair violations, above 0.01 pp, mean absolute excess in pp',
          total('violation'),total('large_violation'),avg('excess_pp'))
    print('  Fresh, Shared, reduction (%), hit change (pp)',
          avg('fresh'),avg('shared'),100*(1-avg('shared')/avg('fresh')),avg('delta_hit_pp'))
    print('  Shared - Fresh, signs',dict(Counter(r['cmp'] for r in rows)))
    for s in ('1','2'):
        if not name.startswith('dev_'):
            assert max(r['M_width'+s] for r in rows)<2e-8
            assert max(r['F_width'+s] for r in rows)<2e-9
        m,f,c = [avg(k+s) for k in ('M','F','scheduled')]
        print('  order',s,'M, F, Scheduled, Myopic, first share (%)',
              m,f,c,avg('myopic'+s),100*(f-m)/(c-m) if c-m>1e-7 else 'undefined')
        print('    max M and F widths',*[max(r[k+'_width'+s] for r in rows) for k in ('M','F')])
    print('  M_inf mean',avg('compact'))
    if name!='mask_trie':
        for tag in ('path','roll','compact'):
            print(' ',tag,'calls, reads, unique records',total(tag),total(tag+'_reads'),total(tag+'_records'))
        print('  inventory agreement count',sum(r['path_match']==r['roll_match'] for r in rows))
    return rows


def timer(pilot):
    with (HERE/'timers.csv').open() as f:
        entries = list(csv.DictReader(f))
    for tag in ('path','roll'):
        target = defaultdict(list)
        for t in entries:
            if t['policy']!=tag:
                continue
            key = ('hotel_'+t['tree'],int(t['row']))
            rec = pilot[key[0]][key[1]]
            assert (rec[tag],rec[tag+'_reads']) == (int(t['checks']),int(t['reads']))
            target[key].append(t)
        assert len(target)==206
        for ts in target.values():
            assert sorted(int(t['block']) for t in ts)==list(range(8))
            assert sorted(int(t['pos']) for t in ts)==sorted(list(range(4))*2)
        print(tag,'sum of medians (ms) for planning and checking',
              *[sum(median(int(t[k]) for t in g) for g in target.values())/1e6
                for k in ('solve_ns','verify_ns')])


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,help='Optional output directory for per-request CSV files')
    parser.add_argument('--data',type=Path,default=HERE,help='Directory with prepared hotel files')
    parser.add_argument('--dev',action='store_true',help='Use separate development files if supplied')
    args=parser.parse_args()
    prefix = 'dev_' if args.dev else 'hotel_'
    orders = [prefix + k+'_first' for k in ('type','area')]
    data = {name:panel(name,args.data) for name in orders}
    if not args.dev:
        data['mask_trie']=panel('mask_trie')
    x,y = (data[name] for name in orders)
    assert len(x)==len(y)==(215 if args.dev else 103)
    assert all(u['gold']==v['gold'] for u,v in zip(x,y))
    delta=json.loads((args.data/(prefix+'direct.json')).read_bytes())
    assert len(delta)==54 and min(delta)>=0
    print('direct-path score discrepancies, n, maximum',sum(v>0 for v in delta),len(delta),max(delta))
    savings = [sum(t['path']-t['roll'] for t in z) for z in zip(x,y)]
    print('dialogue savings distribution, both orders summed',dict(Counter(savings)))
    print('number of empty gold queries',sum(not LOOKUP[t['gold']] for t in x))
    for k in ('path','roll'):
        union = 0
        for r in x+y:
            union |= int(r[k+'_mask'],16)
        print(k,'unique calls across both orders and all requests',union.bit_count())
    if not args.dev:
        timer(data)
    if args.out:
        args.out.mkdir(parents=True,exist_ok=True)
        for name,rows in data.items():
            with (args.out/(name+'.csv')).open('w',newline='') as f:
                writer=csv.DictWriter(f,rows[0].keys(),lineterminator='\n')
                writer.writeheader()
                writer.writerows(rows)
