from large import root,model,np,minimize,mp,os,time,Path

def trial(job,source=None):
    channel,size,noise,shift,rank,limit=job
    folder=Path('out')/'sweep'/f'{channel}-{size}-{noise}-{shift}-{rank}-{limit}'
    folder.mkdir(exist_ok=True,parents=True)
    with (folder/'search.log').open('a',buffering=1) as log:
        base=np.load(root.parent/'high_n'/'finite'/('bb84-600-0.1295477-wide.npy' if channel=='bb84' else '2pauli-600-0.1289707-wide.npy'))
        seed=np.zeros((rank,size+1))
        seed[:2,shift:shift+112]=base[:,:112]
        if source is not None:
            seed[:2,:limit]=np.load(source)[:2,:limit]
        if rank==3: seed[2,2:113:3]=base[0,:111:3]*0.001
        start=time.time()
        for attempt in range(5):
            loss,positions=model(size,channel,noise,3,rank,limit,5)
            state=seed[positions%3,positions]
            print('initial',noise,-loss(state)[0],time.time()-start,file=log)
            def objective(vector):
                cost,grad=loss(vector)
                return cost*100,grad*100
            def checkpoint(vector):
                nonlocal count
                count+=1
                if count%40==0: print('iteration',noise,count,-loss(vector)[0],time.time()-start,file=log)
            count=0
            result=minimize(objective,state,jac=True,method='BFGS',callback=checkpoint,options={'gtol':1e-11,'maxiter':400})
            state=result.x/np.linalg.norm(result.x)
            seed[positions%3,positions]=state
            del loss
            full,_=model(size,channel,noise,3,rank,limit)
            value=-full(state)[0]
            del full
            print('estimate',channel,size,noise,value,result.nit,time.time()-start,file=log)
            np.save(folder/f'Y-{noise}.npy',seed)
            if value>2e-11 and (noise>=0.13 if channel=='bb84' else noise>=0.1292):
                (folder/f'{noise}.ready').touch()
            if value<0:
                if attempt: break
                noise=round(noise-0.00025,7)
            else:
                slope_model,_=model(size,channel,noise+1e-5,3,rank,limit,5)
                slope=(slope_model(state)[0]+value)*1e5
                del slope_model
                if slope<=0: break
                target=round(noise+min(0.00025,0.85*value/slope),7)
                if target<=noise: break
                noise=target

if __name__=='__main__':
    jobs=[('bb84',size,0.13,0,2,112) for size in (800,900,1000,1200,1500)]
    jobs+=[('2pauli',size,0.1293,0,2,112) for size in (800,900,1000,1200)]
    jobs+=[('bb84',1200,0.13,3,2,127),('bb84',900,0.13,0,3,112),('bb84',1500,0.13,0,2,136)]
    with mp.Pool(int(os.getenv('WORKERS','1')),maxtasksperchild=1) as pool:
        for done in pool.imap_unordered(trial,jobs): print('finished',flush=True)
