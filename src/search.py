import sys, os, math, time, json
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy.linalg import eigh
from scipy.sparse import csr_matrix

def binoms(size):
    return np.array([math.comb(size,index) for index in range(size+1)],float)

def rotation(size):
    matrix=np.array([[1j**weight * sum((-1)**count * math.comb(size-row,count)
                     * math.comb(row,weight-count) for count in range(weight+1))
                     for weight in range(size+1)] for row in range(size+1)])
    roots=np.sqrt(binoms(size))
    return matrix*roots[:,None]/roots[None,:]*2**(-size/2)

def kernel(size,channel,noise):
    gamma=1-2*noise
    alpha=(1+gamma**2)/2 if channel=='bb84' else gamma
    beta=1-alpha
    det=[alpha*beta,alpha**2+beta**2-gamma**2,alpha*beta]
    roots=np.sqrt(binoms(size))
    indices=[]; weights=[]; counts=[]; dims=[]
    power=np.ones((1,1,1))
    for degree in range(size+1):
        if degree:
            prop=np.sqrt(np.arange(1,degree+1)/degree)
            same=prop[:,None,None]*prop[None,:,None]
            cross=prop[:,None,None]*prop[None,::-1,None]
            new=np.zeros((degree+1,)*3)
            new[:-1,:-1,:-1]+=alpha*same[::-1,::-1]*power
            new[:-1,:-1,1:]+=beta*same[::-1,::-1]*power
            new[1:,1:,:-1]+=beta*same*power
            new[1:,1:,1:]+=alpha*same*power
            new[1:,:-1,:-1]+=gamma*cross*power
            new[:-1,1:,1:]+=gamma*cross[::-1,::-1]*power
            power=new
        if (size-degree)%2: continue
        sector=(size-degree)//2
        mult=math.comb(size,sector)*(degree+1)/(size-sector+1)
        block=power
        for step in range(sector):
            temp=np.zeros((*block.shape[:2],block.shape[2]+2))
            for shift,coeff in enumerate(det): temp[:,:,shift:shift+block.shape[2]]+=coeff*block
            block=temp
        row,col,right=np.nonzero(block)
        left=right+row-col
        weights.append(block[row,col,right]*mult/roots[left]/roots[right])
        indices.append(left*(size+1)+right)
        counts.append(np.count_nonzero(block,axis=2).ravel())
        dims.append(degree+1)
    operator=csr_matrix((np.concatenate(weights),np.concatenate(indices),np.r_[0,np.cumsum(np.concatenate(counts))]),shape=(sum(dim**2 for dim in dims),(size+1)**2))
    return operator,dims

def entropy(matrix):
    vals,vecs=eigh(matrix,driver='evd',check_finite=False)
    logs=np.log(np.maximum(vals,1e-20))
    return vals@logs,(vecs*logs)@vecs.T

def objective(vector,operator,dims):
    rows=vector.reshape(2,-1)
    first,second=rows
    inputs=np.stack([np.outer(first,first),np.outer(second,second),np.outer(first,second)],axis=-1)
    data=operator@inputs.reshape(-1,3)
    deriv=np.empty_like(data)
    offset=0; value=0.
    for dim in dims:
        span=slice(offset,offset+dim**2); offset+=dim**2
        top,bottom,mixed=data[span].T.reshape(3,dim,dim)
        joint=np.empty((2*dim,2*dim))
        joint[:dim,:dim]=top; joint[dim:,dim:]=bottom
        joint[:dim,dim:]=mixed; joint[dim:,:dim]=mixed.T
        cost,grad=entropy(joint)
        marginal,adj=entropy(top+bottom)
        value+=cost-marginal
        deriv[span,0]=(grad[:dim,:dim]-adj).ravel()
        deriv[span,1]=(grad[dim:,dim:]-adj).ravel()
        deriv[span,2]=grad[:dim,dim:].ravel()
    top,bottom,mixed=(operator.T@deriv).T.reshape(3,len(first),len(first))
    gradient=np.r_[top@first+mixed@second,bottom@second+mixed.T@first]
    scale=vector@vector
    value/=scale
    return -value/math.log(2),-2*(gradient-value*vector)/(scale*math.log(2))

def run(channel,size,seed,grid,iterations):
    transform=rotation(size)
    index=np.arange(size+1)
    if Path(seed).is_file(): vector=np.load(seed)
    else:
        width,angle=map(float,seed.split(':'))
        packet=np.exp(-((index-size/2)/(width*np.sqrt(size)))**2)
        phase=(index-size/2)*angle
        vector=np.r_[packet*np.cos(phase),packet*np.sin(phase)]
    vector/=np.linalg.norm(vector)
    for noise in grid:
        start=time.time()
        operator,dims=kernel(size,channel,noise)
        def loss(vector):
            value,grad=objective(vector,operator,dims)
            return value*1e8,grad*1e8
        print('initial',channel,noise,loss(vector)[0]*-1e-8,flush=True)
        result=minimize(loss,vector,method='L-BFGS-B',jac=True,options={'maxiter':iterations,'ftol':1e-15,'gtol':1e-8,'maxcor':40})
        vector=result.x/np.linalg.norm(result.x)
        print(channel,noise,-result.fun*1e-8,result.nit,result.nfev,time.time()-start,np.linalg.norm(vector[:size+1]),flush=True)
        stem=Path('out')/f'{channel}_{os.getpid()}_{noise}'
        np.save(str(stem)+'.npy',vector)
        amplitudes=vector.reshape(2,-1)@transform.conj()
        amplitudes[1]*=1j
        rows=np.stack([amplitudes.real,amplitudes.imag],axis=-1)
        rows[abs(rows)<1e-14]=0
        Path(str(stem)+'.json').write_text(json.dumps(dict(n=size,q=str(noise),rows=rows.tolist())))

if __name__=='__main__':
    run(sys.argv[1],int(sys.argv[2]),sys.argv[3],list(map(float,sys.argv[4].split(','))),int(sys.argv[5]))
