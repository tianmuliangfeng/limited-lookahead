"""Finite mixture LP with directed integer certificates."""
import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
import math
from fractions import Fraction as Q
from collections import defaultdict
import numpy as np

P = Q(9, 10)
S = 10**11

class Tree:
    def __init__(self,shape,oracle,levels=None):
        self.levels=levels
        self.shape=shape
        self.oracle=oracle
        self.n=shape.n
        self.layers=defaultdict(list)
        self.ratios={}
        states=[]
        def rec(v,x,h):
            if v>=0:
                f=self.ratios.setdefault(x,len(self.ratios))
                return -1-f*self.n-v
            k=len(states)
            state=[]
            states.append(state)
            self.layers[h].append(k)
            if levels is not None and h==levels:
                state.append(tuple(rec(i,x,h+1) for i in range(self.n) if shape.mask[v]>>i&1))
                return k
            for j,(_,s) in enumerate(oracle[v]):
                inc=x/s
                state.append(tuple(rec(child,inc,h+1) for child,_ in oracle[v][:j+1]))
            return k
        rec(shape.root,Q(1),0)
        self.states=states
        self.nr=len(states)
        self.x=list(self.ratios)
        self.alllayers=[]
        for _,layer in sorted(self.layers.items(),reverse=True):
            actions=[states[i] for i in layer]
            lengths=[len(terms) for block in actions for terms in block]
            inds=[j if j>=0 else self.nr-1-j for block in actions for terms in block for j in terms]
            starts=np.cumsum([0]+lengths[:-1])
            startactions=np.cumsum([0]+[len(b) for b in actions[:-1]])
            self.alllayers.append((layer,np.array(inds),starts,startactions))

    def price(self,y,rs):
        costs=np.empty(self.nr+self.n*len(rs))
        costs[self.nr:]=1+np.outer(rs,y).ravel()
        for layer,inds,starts,first in self.alllayers:
            vals=np.add.reduceat(costs[inds],starts)
            costs[layer]=np.minimum.reduceat(vals,first)
        # Reconstruct only the selected column by visiting reached actions.
        stack=[0]
        col=[]
        while stack:
            k=stack.pop()
            if k<0:
                col.append(-1-k)
            else:
                j=min(self.states[k],key=lambda terms:sum(costs[x if x>=0 else self.nr-1-x] for x in terms))
                stack.extend(j)
        return costs[0],tuple(col)

    def certificate(self,tau,dual,probs,base):
        # LP dual min over all policies, with downward rounded ratios.
        A=P**(-tau)
        bounds=[x**tau*S for x in self.x]
        lo=[math.floor(x) for x in bounds]
        hi=[math.ceil(x) for x in bounds]
        y=[max(0,int(a*S)) for a in dual]
        n=self.n
        values=[0]*self.nr
        for k in reversed(range(self.nr)):
            values[k]=min(sum(values[c] if c>=0 else S*S+y[(-1-c)%n]*lo[(-1-c)//n]
                              for c in terms) for terms in self.states[k])
        lower=Q(values[0],S*S)-A*Q(sum(y),S)
        lower=max(Q(1),lower)
        # Every candidate column is a policy produced by the tree traversal.
        # Down-round prior masses. Full expansion fills any unused weight.
        total=saving=0
        moments=[0]*n
        for col,b in probs:
            m=min(S-total,max(0,int(S*b)))
            if not m: continue
            assert len(set(i%n for i in col))==len(col)
            # Rebuild the ranked pruning from leaf ids and verify the exact
            # amplification of each survivor independently of the pricing DP.
            mask=sum(1<<(i%n) for i in col)
            ratios={i%n:self.x[i//n] for i in col}
            def replay(v,r,h=0):
                if v>=0:
                    assert ratios[v]==r
                    return
                if self.levels is not None and h==self.levels:
                    assert mask&self.shape.mask[v]==self.shape.mask[v]
                    for i in range(self.n):
                        if self.shape.mask[v]>>i&1: assert ratios[i]==r
                    return
                kids=self.oracle[v]
                bits=[bool(self.shape.mask[u]&mask) for u,_ in kids]
                j=sum(bits)
                assert j and all(bits[:j])
                new=r/kids[j-1][1]
                for u,_ in kids[:j]:replay(u,new,h+1)
            replay(self.shape.root,Q(1))
            total+=m
            saving+=m*(n-len(col))
            for i in col:
                moments[i%n]+=m*hi[i//n]
        peak=Q(max(moments)+(S-total)*S,S*S)
        retain=Q(1) if peak<=A else (A-1)/(peak-1)
        assert (1-retain)+retain*peak<=A
        upper=min(Q(base),n-Q(saving,S)*retain)
        assert lower<=upper,(float(lower),float(upper),tau)
        return max(1.,math.nextafter(float(lower),-math.inf)),min(float(base),math.nextafter(float(upper),math.inf))

    def solve(self,tau,base):
        if base==1:return 1.,1.,0
        n=self.n
        rs=np.array([float(x)**tau for x in self.x])
        b=np.full(n+1,float(P**(-tau)-1))
        b[0]=1
        inv=np.eye(n+1)
        profits=np.zeros(n+1)
        basis=[None]*(n+1)
        for it in range(6000):
            y=profits@inv
            val,col=self.price(y[1:],rs)
            gain=n-y[0]+y[1:].sum()-val
            slack=int(y.argmin())
            if max(gain,-y[slack])<1e-8:break
            if -y[slack]>gain:
                rhs=inv[:,slack].copy()
                col=None
                profit=0
            else:
                a=-np.ones(n+1)
                a[0]=1
                for i in col:
                    a[i%n+1]+=rs[i//n]
                rhs=inv@a
                profit=n-len(col)
            ratios=np.full(n+1,np.inf)
            np.divide(np.maximum(0.,b),rhs,out=ratios,where=rhs>1e-11)
            leave=int(ratios.argmin())
            if not math.isfinite(ratios[leave]):break
            step=ratios[leave]
            row=inv[leave]/rhs[leave]
            inv-=np.outer(rhs,row)
            inv[leave]=row
            b-=step*rhs
            b[leave]=step
            profits[leave]=profit
            basis[leave]=col
        low,up=self.certificate(tau,profits@inv[:,1:],[(c,b[i]) for i,c in enumerate(basis) if c is not None],base)
        return low,up,it
