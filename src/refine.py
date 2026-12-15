from search import *
channel,source,mode,levels=sys.argv[1:5]
vector=np.load(source).reshape(2,-1)
size=vector.shape[1]-1
transform=rotation(size)
if mode=='half':
    vector[:,size//2:]=0
if mode=='mirror':
    vector=(vector+vector[:,::-1]*np.array([[1],[-1]]))/2
if mode=='sparse':
    vector[:,size//2:]=0
    vector[0,1::2]=0; vector[1,::2]=0
if mode=='random':
    vector=np.random.default_rng(int(sys.argv[5])).normal(size=vector.shape)*np.exp(-np.arange(size+1)/6)
vector=vector.ravel()/np.linalg.norm(vector)
for noise in map(float,levels.split(',')):
    start=time.time()
    operator,dims=kernel(size,channel,noise)
    def loss(state):
        value,grad=objective(state,operator,dims)
        return value*50,grad*50
    print('start',noise,-loss(vector)[0]/50,flush=True)
    result=minimize(loss,vector,method='BFGS',jac=True,options={'maxiter':650,'gtol':2e-9})
    vector=result.x/np.linalg.norm(result.x)
    print(channel,noise,-result.fun/50,result.nit,result.nfev,time.time()-start,np.linalg.norm(result.jac),os.getpid(),flush=True)
    stem=f'out/{channel}_{os.getpid()}_{noise}'
    np.save(stem+'.npy',vector)
    amplitudes=vector.reshape(2,-1)@transform.conj()
    rows=np.stack([amplitudes.real,amplitudes.imag],axis=-1)
    Path(stem+'.json').write_text(json.dumps(dict(n=size,q=str(noise),rows=rows.tolist())))
