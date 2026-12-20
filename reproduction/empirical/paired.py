"""Pair the two field orders within each dialogue, then resample dialogues."""
from pathlib import Path
from collections import Counter
import argparse, csv
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("directory", type=Path)
parser.add_argument("--dev", action="store_true")
args = parser.parse_args()
assert __debug__
prefix = 'dev' if args.dev else 'hotel'
def read(order):
    with (args.directory / f'{prefix}_{order}_first.csv').open() as f:
        return list(csv.DictReader(f))
x,y=read('type'),read('area')
n=len(x)
assert n==len(y)==(215 if args.dev else 103)
for dataset in x,y:
    assert [int(r['row']) for r in dataset]==list(range(n))
assert all(i['gold']==j['gold'] for i,j in zip(x,y))
rng=np.random.Generator(np.random.PCG64(20261219))
index=rng.integers(0,n,size=(10000,n))
def avg(k):
    return np.array([(float(i[k])+float(j[k]))/2 for i,j in zip(x,y)])
def summary(k,z):
    q=np.percentile(z[index].mean(axis=1),[2.5,97.5],method='linear')
    print(k,'mean', z.mean(), 'median', np.median(z),'paired percentile interval', *q,
          'neg/zero/pos', sum(z<0),sum(z==0),sum(z>0))
    print('  omitting the largest absolute paired difference',np.delete(z,abs(z).argmax()).mean())
print('dialogues',n)
for k in ('path','roll','compact','path_reads','roll_reads','fresh','shared','violation','large_violation',
          'M1','M2','F1','F2','scheduled1','scheduled2'):
    print('  ',k,avg(k).mean())
z=avg('roll')-avg('path')
summary('Roll 1 minus Path',z)
print('histogram',dict(Counter(z.tolist())))
summary('Roll 1 minus Path reads',avg('roll_reads')-avg('path_reads'))
summary('Shared minus Fresh, distinct checks',avg('shared')-avg('fresh'))
summary('Shared minus Fresh, gold hits in percentage points',avg('delta_hit_pp'))
print('decrease in checks, percent of mean Fresh',100*(1-avg('shared').mean()/avg('fresh').mean()))
for s in ['1','2']:
    m,f,c=(avg(k+s).mean() for k in ['M','F','scheduled'])
    print('order',s,'mean commitment cost',f-m,'mean subsequent cost',c-f,'commitment share (%)',
          100*(f-m)/(c-m) if c-m>1e-7 else 'undefined')
