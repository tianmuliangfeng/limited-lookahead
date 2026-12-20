"""Score both MultiWOZ dev shards, with the pilot grammar and frozen ABI. Run with assertions enabled."""
import json, hashlib, argparse, sys
from pathlib import Path
from types import SimpleNamespace
import collect_hotel as c

SHARDS = ["e7ddb563e4da5766ea820cc826dead77e7ca219c19b761e218d62d9c999a252e",
          "ede6a2c17fd6c5846214b8cabc1ef8f7cc8be01cfbacaa162bcafec9e87724e9"]
DIGEST = 'e8475aad6fc6fd9a1c499cf2d9a11e044bb0ddacb75853e978c8517c8a4433cf'
DLL = 'aacb073c9c0d30090dd3e56f49772545452ccc4fd311efbfdb7d1bba7bbb0bda'
def eligible(data):
    keep=[]
    for j,digest in enumerate(SHARDS,1):
        shard=(data/f'dev{j}.json').read_bytes()
        assert c.sha(shard)==digest
        for d in json.loads(shard):
            dialog=[]
            for t in d['turns']:
                dialog.append(t['speaker']+': '+t['utterance'])
                if t['speaker']!='USER': continue
                s=next((f.get('state',{}) for f in t['frames'] if f['service']=='hotel'),{})
                if s.get('active_intent')!='find_hotel': continue
                f=[s['slot_values'].get('hotel-'+k,['dontcare']) for k in c.D]
                if any(len(v)!=1 for v in f): break
                vs=tuple('any' if x[0]=='dontcare' else x[0] for x in f)
                if vs not in c.VALUES: break
                if vs.count('any')>1: continue
                q=('Extract the current hotel search constraints from this dialogue. Return one JSON call to search_hotels with arguments type, pricerange and area. Use any for missing or unrestricted values. Allowed type: hotel, guesthouse, any. Allowed pricerange: cheap, moderate, expensive, any. Allowed area: north, south, east, west, centre, any.\n'+'\n'.join(dialog)+'\nJSON:')
                keep.append((c.text(d['dialogue_id']),t['turn_id'],c.VALUES.index(vs),q))
                break
    keep.sort()
    rows=[(x,t,g,c.text(q),c.text(' '.join(q.casefold().split()))) for x,t,g,q in keep]
    assert len({x[0] for x in rows})==len(rows)==215
    assert c.sha(json.dumps(rows,separators=(',',':')).encode())==DIGEST
    return keep

if __name__=='__main__':
    if not __debug__: raise RuntimeError('Enable assertions')
    a=argparse.ArgumentParser()
    for k in ('bin','model','data','out'):a.add_argument('--'+k,required=True,type=Path)
    a=a.parse_args()
    assert c.sha((a.bin/'llama.dll').read_bytes())==DLL
    c.requests=eligible
    c.DATA_HASH=SHARDS
    c.main(a)
