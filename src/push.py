import os,sys,ctypes,time,math,multiprocessing as mp
from pathlib import Path
root=Path(__file__).resolve().parent
from search import np, minimize, csr_matrix, binoms, entropy, rotation, json
from scipy.sparse import vstack
step=ctypes.CDLL(str(root/'step.so')).step
step.argtypes=[ctypes.c_int]*2+[ctypes.c_double]*3+[np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')]*2
step.restype=None

def model(size,channel,noise,period,rank,limit):
    gamma=1-2*noise
    alpha=(1+gamma**2)/2 if channel=='bb84' else gamma
    beta=1-alpha
    det=[alpha*beta,alpha**2+beta**2-gamma**2,alpha*beta]
    powers=[np.ones(1)]
    for sector in range(size//2): powers.append(np.convolve(powers[-1],det)[:limit])
    roots=np.sqrt(binoms(size))[:limit]
    positions=np.flatnonzero(np.arange(limit)%period<rank)
    dim=min(limit+24,size+1)
    power=np.zeros((dim,dim,limit)); power[0,0,0]=1
    new=np.zeros_like(power)
    operators=[]; layout=[]; offset=0
    for degree in range(size+1):
        if degree:
            step(dim,limit,alpha,beta,gamma,power,new)
            power,new=new,power
        if (size-degree)%2: continue
        sector=(size-degree)//2
        if size>100 and abs(sector-size*beta)>6.8*np.sqrt(size*alpha*beta)+10: continue
        width=min(degree+1,dim)
        mult=float(math.comb(size,sector))*(degree+1)/(size-sector+1)
        factors=np.sqrt(binoms(degree))[:width]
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
            weights=raw[left[line]*width+right[line],second]*(factors[left[line]]/factors[right[line]])/roots[first]/roots[positions[second]]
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

def run(job):
    channel,size,period,rank,noise,limit,steps=job
    folder=Path('out')/f'{channel}-{size}-{period}-{rank}-{limit}'
    folder.mkdir(parents=True,exist_ok=True)
    log=(folder/'search.log').open('a',buffering=1)
    state=None
    for iteration in range(steps):
        start=time.time()
        loss,positions=model(size,channel,noise,period,rank,limit)
        if state is None:
            if size<=64:
                base=np.load(root/'seeds'/f'{channel}-64.npy').reshape(2,-1)
            else: base=np.load(next((root/'seeds').glob(f'{channel}-160-*.npy')))
            state=np.zeros(len(positions))
            for slot in range(rank):
                subset=positions%period==slot
                seq=base[slot%2,slot%2::3]
                index=np.arange(len(seq))
                state[subset]=np.interp(positions[subset],3*index+slot%2,seq*(-1.)**index,right=0)*(-1.)**(positions[subset]//period)*(1 if slot<2 else 0.06)
            state/=np.linalg.norm(state)
        print('start',job,noise,-loss(state)[0],time.time()-start,file=log)
        def scaled(vector):
            value,grad=loss(vector)
            return value*80,grad*80
        result=minimize(scaled,state,method='BFGS',jac=True,options={'maxiter':500,'gtol':1e-11})
        state=result.x/np.linalg.norm(result.x)
        value=-loss(state)[0]
        print('estimate',channel,size,noise,value,result.nit,time.time()-start,file=log)
        vector=np.zeros((rank,size+1)); vector[positions%period,positions]=state
        np.save(folder/f'Y-{noise}.npy',vector)
        if size<=64:
            amplitudes=vector@rotation(size).conj()
            rows=np.stack([amplitudes.real,amplitudes.imag],axis=-1)
            (folder/f'{noise}.json').write_text(json.dumps(dict(n=size,q=str(noise),rows=rows.tolist())))
        if value<2e-12 or iteration+1==steps: break
        del loss
        slope=(model(size,channel,noise+1e-6,period,rank,limit)[0](state)[0]+value)*1e6
        if slope<=0: break
        target=round(noise+min(0.00025,0.9*value/slope),7)
        if target<=noise: break
        noise=target

if __name__=='__main__':
    jobs=[]
    for size in [64,180,200,240,300,400,500,600,160]:
        for channel in ['bb84','2pauli']:
            noise={64:0.1235605,160:0.12717,180:0.12736,200:0.12752,240:0.1278,300:0.128,400:0.1282,500:0.1284,600:0.1286}[size]
            if channel=='2pauli': noise=round(noise-(0.0009823 if size==64 else 0.00082),7)
            jobs.append((channel,size,3,2,noise,min(size+1,112),9))
    for period,rank in [(3,3),(4,2),(5,2),(6,2),(4,3),(5,3),(6,3),(4,4),(5,4),(6,4)]:
        for channel in ['bb84','2pauli']:
            size=128//rank
            jobs.append((channel,size,period,rank,0.122 if channel=='bb84' else 0.121,size+1,2))
    with mp.Pool(int(os.getenv('WORKERS','1')),maxtasksperchild=1) as pool:
        for done in pool.imap_unordered(run,jobs): print('finished',flush=True)
