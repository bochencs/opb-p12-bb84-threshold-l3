from project import arb,arb_mat,ctx,entropy,exact,Path,hashlib,sys,np,math,os

def certify(channel,noise,path,width):
    state=np.load(path,allow_pickle=False)
    rank,size=state.shape
    assert rank==2 and state.dtype==np.float64 and width>=112
    support=1+int(np.nonzero(state)[1].max())
    assert support<=width and all((index-slot)%3==0 for slot,index in zip(*np.nonzero(state)))
    vector=[exact(float(value)) for value in state.sum(axis=0)[:support]]
    norm=sum(value*value for value in vector)
    assert norm>0 and channel in ('bb84','2pauli')
    assert 0<exact(noise)<exact('1/6')
    gamma=1-2*exact(noise)
    alpha=(1+gamma**2)/2 if channel=='bb84' else gamma
    eta=gamma**2/alpha
    inverse=(2*alpha-1)/alpha
    assert 0<eta<1 and 0<inverse<1
    lost={}
    for count in range(len(vector)):
        terms=[((index+count)%3,index,vector[index+count]*(math.comb(index+count,count)*eta**index*(1-eta)**count).sqrt()) for index in range(len(vector)-count) if (index+count)%3<2]
        for first,row,left in terms:
            for second,col,right in terms:
                key=first,row,second,col
                lost[key]=lost.get(key,arb(0))+left*right
    blocks={}
    for added in range(width):
        factors=[(math.comb(index+added,added)*inverse**(index+1)*(1-inverse)**added/norm).sqrt() for index in range(min(width-added,len(vector)))]
        for (first,row,second,col),entry in lost.items():
            if max(row,col)>=len(factors): continue
            key=first,row+added,second,col+added
            blocks[key]=blocks.get(key,arb(0))+entry*factors[row]*factors[col]
    total=mass=arb(0)
    for residue in range(3):
        joint=[(slot,row) for slot in range(rank) for row in range((residue+slot)%3,width,3)]
        output=range(residue,width,3)
        total-=entropy(arb_mat([[blocks.get((first,row,second,col),arb(0)) for second,col in joint] for first,row in joint]))
        marginal=arb_mat([[sum(blocks.get((slot,row,slot,col),arb(0)) for slot in range(rank)) for col in output] for row in output])
        total+=entropy(marginal)
        mass+=marginal.trace()
    missing=(1-mass).abs_upper()
    assert missing<exact('0.01') and mass.lower()<=1
    if not missing.is_zero(): total+=arb(0,missing*(1-missing.log()+arb(rank).log()))
    return total/arb(2).log(),mass

if __name__=='__main__':
    channel,noise,filename=sys.argv[1:]
    path=Path(filename)
    print('limit',channel,noise,filename,hashlib.sha256(path.read_bytes()).hexdigest(),ctx.prec,flush=True)
    width=int(os.getenv('LIMIT_WIDTH','240'))
    print('width',width,flush=True)
    result,mass=certify(channel,noise,path,width)
    print('Ic',result.str(20,more=True),'positive',result>0,'trace',mass)
