import os,sys,ctypes,time,math,multiprocessing as mp
from pathlib import Path
root=Path(__file__).resolve().parent
from search import np, minimize, csr_matrix, binoms, entropy, rotation, json
from scipy.sparse import vstack
step=ctypes.CDLL(str(root/'step.so')).step
step.argtypes=[ctypes.c_int]*2+[ctypes.c_double]*3+[np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')]*2
step.restype=None

def model(size,channel,noise,period,rank,limit,stride=1):
    gamma=1-2*noise
    alpha=(1+gamma**2)/2 if channel=='bb84' else gamma
    beta=1-alpha
    det=[alpha*beta,alpha**2+beta**2-gamma**2,alpha*beta]
    det=np.array(det)/(alpha*beta)
    powers=[np.ones(1)]
    for sector in range(size//2): powers.append(np.convolve(powers[-1],det)[:limit])
    roots=np.sqrt([float(math.comb(size,index)) for index in range(limit)])
    positions=np.flatnonzero(np.arange(limit)%period<rank)
    dim=min(limit+24,size+1)
    power=np.zeros((dim,dim,limit)); power[0,0,0]=1
    new=np.zeros_like(power)
    operators=[]; layout=[]; offset=0
    for degree in range(size+1):
        if degree:
            step(dim,limit,1.,beta/alpha,gamma/alpha,power,new)
            power,new=new,power
        if (size-degree)%2: continue
        sector=(size-degree)//2
        if size>100 and abs(sector-size*beta)>6.8*np.sqrt(size*alpha*beta)+10: continue
        width=min(degree+1,dim)
        if sector%stride: continue
        mult=stride*math.exp(math.log(math.comb(size,sector))+sector*math.log(beta)+(size-sector)*math.log(alpha))*(degree+1)/(size-sector+1)
        factors=np.sqrt([float(math.comb(degree,index)) for index in range(width)])
        conv=np.lib.stride_tricks.sliding_window_view(np.pad(powers[sector]*mult,(limit-1,limit-len(powers[sector]))),limit)[::-1,positions].copy()
        raw=power[:width,:width].reshape(-1,limit)@conv
        labels=np.arange(width)
        for residue in range(period):
            picks=labels[(labels-residue)%period<rank]
            if not len(picks): continue
            slots=(picks-residue)%period
            rows,cols=np.tril_indices(len(picks))
            left,right=picks[rows],picks[cols]
            actual=positions[None,:]+(left-right)[:,None]
            valid=(actual<limit)&(positions[None,:]%period==slots[cols,None])
            line,second=np.nonzero(valid)
            first=actual[line,second]
            weights=raw[left[line]*width+right[line],second]/roots[first]/roots[positions[second]]*(factors[left[line]]/factors[right[line]])
            keep=weights>1e-21
            if not keep.any(): continue
            indices=np.searchsorted(positions,first[keep])*len(positions)+second[keep]
            operators.append(csr_matrix((weights[keep],(line[keep],indices)),shape=(len(rows),len(positions)**2)))
            span=slice(offset,offset+len(rows)); offset+=len(rows)
            layout.append((span,rows,cols,picks,slots,width,degree))
    operator=vstack(operators,format='csr')
    marginal={}
    for span,rows,cols,picks,slots,width,degree in layout:
        for slot in range(rank):
            subset=np.flatnonzero(slots==slot)
            if not len(subset): continue
            key=degree,picks[subset[0]]%period
            marginal.setdefault(key,[]).append((span.start,subset))
    def loss(state):
        data=operator@np.outer(state,state).ravel()
        value=0.; matrices={}; grads={}
        for span,rows,cols,picks,slots,width,degree in layout:
            matrix=np.empty((len(picks),len(picks)))
            matrix[rows,cols]=matrix[cols,rows]=data[span]
            matrices[span.start]=matrix
            cost,grads[span.start]=entropy(matrix)
            value+=cost
        for group in marginal.values():
            matrix=sum(matrices[key][np.ix_(subset,subset)] for key,subset in group)
            cost,adj=entropy(matrix); value-=cost
            for key,subset in group: grads[key][np.ix_(subset,subset)]-=adj
        for span,rows,cols,*rest in layout:
            data[span]=grads[span.start][rows,cols]*(1+(rows!=cols))
        scale=state@state
        value/=scale
        deriv=(operator.T@data).reshape(len(state),-1)
        return -value/math.log(2),-((deriv+deriv.T)@state-2*value*state)/(scale*math.log(2))
    return loss,positions
