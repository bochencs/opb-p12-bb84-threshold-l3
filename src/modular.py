from search import *

def reduced(size,channel,noise,period,residues):
    operator,dims=kernel(size,channel,noise)
    positions=np.concatenate([np.arange(residue,size+1,period) for residue in residues])
    origin=np.concatenate([np.full(len(np.arange(residue,size+1,period)),slot) for slot,residue in enumerate(residues)])
    columns=(positions[:,None]*(size+1)+positions).ravel()
    pairs=(origin[:,None]*2+origin).ravel()
    blocks=[]; lengths=[]; offset=0; jointmap=[]; outputmap=[]
    for dim in dims:
        labels=np.arange(dim)
        for residue in range(period):
            groups=[labels[(labels-shift)%period==residue] for shift in residues]
            picks=np.concatenate(groups)
            which=np.repeat([0,1],list(map(len,groups)))
            coords=(offset+picks[:,None]*dim+picks).ravel()
            jointmap.extend(coords*4+(which[:,None]*2+which).ravel())
            out=labels[labels%period==residue]
            outputmap.extend((offset+out[:,None]*dim+out).ravel())
            lengths.append((len(picks),len(out)))
        offset+=dim*dim
    from scipy.sparse import vstack,coo_matrix
    jointmap=np.array(jointmap); outputmap=np.array(outputmap)
    for pair in range(4):
        active=np.flatnonzero(pairs==pair)
        source=operator[:,columns[active]]
        match=np.flatnonzero(jointmap%4==pair)
        selected=source[jointmap[match]//4].tocoo()
        blocks.append(coo_matrix((selected.data,(match[selected.row],active[selected.col])),shape=(len(jointmap)+len(outputmap),len(columns))).tocsr())
        if pair in (0,3):
            selected=source[outputmap].tocoo()
            blocks.append(coo_matrix((selected.data,(len(jointmap)+selected.row,active[selected.col])),shape=blocks[0].shape).tocsr())
    combined=sum(blocks)
    order=[]; signs=[]; shift=0
    for sign in (1,-1):
        for lengths_pair in lengths:
            dim=lengths_pair[0 if sign==1 else 1]
            if dim: order.append((slice(shift,shift+dim**2),dim,sign))
            shift+=dim**2
    def loss(state):
        data=combined@np.outer(state,state).ravel()
        value=0.
        for section,dim,sign in order:
            cost,grad=entropy(data[section].reshape(dim,dim))
            value+=sign*cost
            data[section]=sign*grad.ravel()
        scale=state@state
        value/=scale
        gradient=(combined.T@data).reshape(len(state),-1)@state
        return -value/math.log(2),-2*(gradient-value*state)/(scale*math.log(2))
    return loss,origin,positions

def optimize(channel,size,period,residues,noise,seed,steps):
    transform=rotation(size)
    for step in range(steps):
        start=time.time()
        loss,origin,positions=reduced(size,channel,noise,period,residues)
        if not step:
            if seed.endswith('.npy'):
                initial=np.load(seed).reshape(2,-1)
                state=np.zeros(len(positions))
                for slot in range(2):
                    active=np.flatnonzero(origin==slot)
                    segment=initial[:,slot::3]
                    direction=segment[:,np.argmax(np.linalg.norm(segment,axis=0))]
                    coeff=direction@segment/np.linalg.norm(direction)
                    length=min(len(active),len(coeff))
                    state[active[:length]]=coeff[:length]
            else:
                center,width=map(float,seed.split(':'))
                state=np.exp(-((positions-center)/width)**2)*(-1.)**(positions//period)
            state/=np.linalg.norm(state)
        def scaled(vector):
            value,gradient=loss(vector)
            return 40*value,40*gradient
        result=minimize(scaled,state,method='BFGS',jac=True,options={'gtol':1e-10,'maxiter':350})
        state=result.x/np.linalg.norm(result.x)
        value=-loss(state)[0]
        vector=np.zeros((2,size+1)); vector[origin,positions]=state
        stem=f'out/{channel}_{os.getpid()}_{noise}'
        np.save(stem+'.npy',vector.ravel())
        amplitudes=vector@transform.conj()
        rows=np.stack([amplitudes.real,amplitudes.imag],axis=-1)
        Path(stem+'.json').write_text(json.dumps(dict(n=size,q=str(noise),rows=rows.tolist())))
        print(channel,noise,value,result.nit,time.time()-start,stem,flush=True)
        if abs(value)<1e-11 or value < -0.001: break
        test=reduced(size,channel,noise+1e-6,period,residues)[0]
        slope=(test(state)[0]+value)*1e6
        if slope<=0: break
        target=math.floor((noise+value/slope)*1e7)*1e-7
        target=round(min(noise+0.0006,target),7)
        if target==noise: break
        noise=target

if __name__=='__main__':
    channel,size,period,first,second,noise,seed,steps=sys.argv[1:]
    optimize(channel,int(size),int(period),[int(first),int(second)],float(noise),seed,int(steps))
