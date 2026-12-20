"""Conditional optimization for a fixed root action distribution."""
from mixture import P, Q, np, math
S=10**12

def first(shape,kids,t):
    A=1+(P**(-t)-1)/shape.h
    r=[s**(-t) for _,s in kids]
    j=next(i for i,v in enumerate(r) if v<=A)
    if j==0 or r[j]==A:return [(j,Q(1))]
    part=(A-r[j])/(r[j-1]-r[j])
    return [(j-1,part),(j,1-part)]

def solve(tree,t):
    shape=tree.shape
    n=shape.n
    root=shape.root
    kids=tree.oracle[root]
    A=P**(-t)
    act=first(shape,kids,t)
    if len(act)==1 and act[0][0]==0 and kids[0][0]>=0:return Q(1),Q(1)
    L=len(act)
    masks=[sum(shape.mask[v] for v,_ in kids[:j+1]) for j,m in act]
    size=[mask.bit_count() for mask in masks]
    prob=[m for j,m in act]
    base_cost=sum(m*s for m,s in zip(prob,size))
    base=[[kids[j][1]**(-t) if mask>>i&1 else Q(0) for i in range(n)] for (j,m),mask in zip(act,masks)]
    moments=[sum(m*base[k][i] for k,m in enumerate(prob)) for i in range(n)]
    assert max(moments)<A and sum(prob)==1 and min(prob)>0
    rs=[x**t for x in tree.x]
    ratios=np.array(rs,float)
    ub=np.array(base,float)
    b=np.array(prob+[A-z for z in moments],float)
    inv=np.eye(n+L)
    profits=np.zeros(n+L)
    basis=[None]*(n+L)
    for it in range(6000):
        y=profits@inv
        prices=y[L:]
        values=np.empty(tree.nr+n*len(rs))
        values[tree.nr:]=1+np.outer(ratios,prices).ravel()
        for layer,inds,starts,begins in tree.alllayers[:-1]:
            vals=np.add.reduceat(values[inds],starts)
            values[layer]=np.minimum.reduceat(vals,begins)
        def cost(nodes):
            return sum(values[a if a>=0 else tree.nr-1-a] for a in nodes)
        gains=[size[k]-y[k]+ub[k]@prices-cost(tree.states[0][j]) for k,(j,m) in enumerate(act)]
        k=int(np.argmax(gains))
        slack=int(y.argmin())
        if max(gains[k],-y[slack])<1e-9:break
        if -y[slack]>gains[k]:
            rhs=inv[:,slack].copy()
            col=None
            profit=0
        else:
            stack=list(tree.states[0][act[k][0]])
            ids=[]
            while stack:
                a=stack.pop()
                if a<0:ids.append(-1-a)
                else:stack.extend(min(tree.states[a],key=cost))
            vector=np.zeros(L+n)
            vector[k]=1
            vector[L:]=-ub[k]
            for i in ids:vector[L+i%n]+=ratios[i//n]
            rhs=inv@vector
            profit=size[k]-len(ids)
            col=(k,ids)
        step=np.full(n+L,np.inf)
        np.divide(np.maximum(0.,b),rhs,out=step,where=rhs>1e-11)
        q=int(step.argmin())
        if not math.isfinite(step[q]):break
        row=inv[q]/rhs[q]
        inv-=np.outer(rhs,row)
        inv[q]=row
        b-=step[q]*rhs
        b[q]=step[q]
        profits[q]=profit
        basis[q]=col
    # Conditional Lagrangian. Sum minima with fixed row weights.
    y=[max(0,int(v*S)) for v in (profits@inv[:,L:])]
    flo=[math.floor(v*S) for v in rs]
    vals=[0]*tree.nr
    def exact(nodes):
        return sum(vals[a] if a>=0 else S*S+y[(-1-a)%n]*flo[(-1-a)//n] for a in nodes)
    for i in range(tree.nr-1,0,-1):vals[i]=min(exact(nodes) for nodes in tree.states[i])
    lower=sum(m*exact(tree.states[0][j]) for j,m in act)/(S*S)-A*Q(sum(y),S)
    # Direct positive-column reconstruction. Unused group mass expands completely.
    totals=[0]*L
    peak=[0]*n
    savings=0
    ceil=[math.ceil(v*S) for v in rs]
    for entry,weight in zip(basis,b):
        if entry is None:continue
        k,ids=entry
        take=max(0,min(int(weight*S),int(prob[k]*S)-totals[k]))
        if take==0:continue
        ratios2={i%n:tree.x[i//n] for i in ids}
        mask=sum(1<<i for i in ratios2)
        assert len(ratios2)==len(ids) and mask&masks[k]==mask
        def replay(v,x):
            if v>=0:
                assert ratios2[v]==x
                return
            children=tree.oracle[v]
            bits=[bool(shape.mask[u]&mask) for u,_ in children]
            j=sum(bits)
            assert j>0 and all(bits[:j]) and (v!=root or j==act[k][0]+1)
            for u,_ in children[:j]:replay(u,x/children[j-1][1])
        replay(root,Q(1))
        for i in ids:peak[i%n]+=take*ceil[i//n]
        totals[k]+=take
        savings+=take*(size[k]-len(ids))
    scale=Q(1)
    for i in range(n):
        z=Q(peak[i],S*S)+sum((prob[k]-Q(totals[k],S))*base[k][i] for k in range(L))
        if z>A:scale=min(scale,(A-moments[i])/(z-moments[i]))
        assert scale*z+(1-scale)*moments[i]<=A
    upper=base_cost-Q(savings,S)*scale
    lower=max(Q(1),lower)
    assert lower<=upper and upper-lower<Q(1,10**6),(it,float(lower),float(upper))
    return lower,upper
