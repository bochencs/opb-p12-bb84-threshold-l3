from large import root,np,math
from scipy.optimize import brentq
from scipy.special import comb

def limiting(state,channel,noise,width):
    gamma=1-2*noise
    alpha=(1+gamma**2)/2 if channel=='bb84' else gamma
    transmission=gamma**2/alpha
    inverse_gain=(2*alpha-1)/alpha
    rank,limit=state.shape
    lost=np.zeros((rank,limit,rank,limit))
    for loss in range(limit):
        indices=np.arange(limit-loss)
        coeff=np.sqrt(comb(indices+loss,loss)*transmission**indices*(1-transmission)**loss)
        vec=state[:,loss:]*coeff
        lost[:,:len(indices),:,:len(indices)]+=np.einsum('ai,bj->aibj',vec,vec)
    output=np.zeros((rank,width,rank,width))
    for added in range(width):
        count=min(limit,width-added)
        indices=np.arange(count)
        coeff=np.sqrt(comb(indices+added,added)*inverse_gain**(indices+1)*(1-inverse_gain)**added)
        output[:,added:added+count,:,added:added+count]+=lost[:,:count,:,:count]*np.outer(coeff,coeff)[None,:,None,:]
    joint=output.reshape(rank*width,-1)
    marginal=output.trace(axis1=0,axis2=2)
    def entropy(matrix,labels):
        acc=0.
        for sector in range(3):
            subset=np.flatnonzero(labels%3==sector)
            spectrum=np.linalg.eigvalsh(matrix[np.ix_(subset,subset)])
            positive=spectrum[spectrum>0]
            acc-=positive@np.log2(positive)
        return acc
    return entropy(marginal,np.arange(width))-entropy(joint,(np.arange(width)[None,:]-np.arange(rank)[:,None]).ravel()),1-np.trace(joint)

if __name__=='__main__':
    for channel,noise in [('bb84','0.1295477'),('2pauli','0.1289707')]:
        state=np.load(root.parent/'high_n'/'finite'/f'{channel}-600-{noise}-wide.npy')[:,:112]
        state/=np.linalg.norm(state)
        for width in [192,240]:
            evaluate=lambda value: limiting(state,channel,value,width)[0]
            zero=brentq(evaluate,0.129,0.132,xtol=2e-10)
            print(channel,width,'Ic(0.13), deficit',limiting(state,channel,0.13,width),'root',zero,'slope',(evaluate(zero+1e-5)-evaluate(zero-1e-5))/2e-5,flush=True)
