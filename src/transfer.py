from sweep import root,trial,mp,np,os
from limit import limiting
from scipy.optimize import brentq

if __name__=='__main__':
    source=root.parent/'high_n'/'finite'/'bb84-1200-0.1301805-wide.npy'
    state=np.load(source)[:,:127]
    for channel in ['bb84','2pauli']:
        evaluate=lambda value:limiting(state,channel,value,224)[0]
        print(channel,brentq(evaluate,0.127,0.135,xtol=1e-9),flush=True)
    jobs=[('bb84',1500,0.13045,0,2,127),('bb84',900,0.13,0,2,127),('2pauli',1200,0.1297,0,2,127),('bb84',1500,0.13035,0,2,145)]
    with mp.Pool(int(os.getenv('WORKERS','1'))) as pool: pool.starmap(trial,[(job,source) for job in jobs])
