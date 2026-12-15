import os, sys, time, json, math, hashlib, multiprocessing as mp
from pathlib import Path
from fractions import Fraction

if not __debug__:
    raise RuntimeError('Interval checks require assertions; omit -O')
import numpy as np
from flint import arb, arb_mat, arb_poly, ctx

ctx.prec = 224

def exact(value):
    ratio = Fraction(value)
    return arb(ratio.numerator) / ratio.denominator

def weights(path, period):
    if path.suffix == '.json':
        assert period == 1
        record = json.loads(path.read_text())
        size = record['n']
        rows = []
        for row in record['rows']:
            assert len(row) == size+1
            phased = []
            for index, (real, imag) in enumerate(row):
                assert (real if index%2 else imag) == 0
                phased.append(exact(imag if index%2 else real)*(-1)**(index//2)/arb(math.comb(size,index)).sqrt())
            result = []
            for index in range(size+1):
                poly = arb_poly([1,-1])**(size-index)*arb_poly([1,1])**index
                result.append(sum(poly[col]*value for col,value in enumerate(phased))/arb(2**size).sqrt())
            rows.append(result)
    else:
        data = np.load(path,allow_pickle=False)
        size = data.shape[1]-1
        rows = [[exact(float(value))/arb(math.comb(size,index)).sqrt() for index,value in enumerate(row)] for row in data]
    norm = sum(value*value*math.comb(size,index) for row in rows for index,value in enumerate(row))
    assert norm > 0
    for slot,row in enumerate(rows):
        assert all(value.is_zero() or (index-slot)%period == 0 for index,value in enumerate(row))
    return size,rows,norm

def entropy(matrix):
    dim = matrix.nrows()
    if not dim: return arb(0)
    guess = np.array([float(value) for value in matrix.entries()]).reshape(dim,dim)
    vals,vecs = np.linalg.eigh(guess)
    basis = arb_mat(vecs.tolist())
    ident = arb_mat(np.eye(dim,dtype=int).tolist())
    gram = basis.transpose()*basis-ident
    basis = basis*(ident-gram*exact('0.5'))
    gram = basis.transpose()*basis-ident
    defect = sum(item*item for item in gram.entries()).abs_upper().sqrt()
    assert defect < exact('0.01')
    residual = basis.transpose()*matrix*basis
    diagonal = [residual[pos,pos] for pos in range(dim)]
    for pos in range(dim): residual[pos,pos] = 0
    error = sum(item*item for item in residual.entries()).abs_upper().sqrt()
    radius = (error + 3*defect*sum(abs(matrix[pos,pos]) for pos in range(dim))).upper()
    result = arb(0)
    for pos in range(dim):
        interval = diagonal[pos]
        if interval > 0:
            result -= interval*interval.log()
        else:
            bound = interval.abs_upper()
            assert bound < exact('0.25')
            if not bound.is_zero(): result += arb(0,-bound*bound.log())
    distance = (arb(dim).sqrt()*radius).upper()
    assert distance < exact('0.1') and matrix.trace() < exact('1.5')
    if not distance.is_zero(): result += arb(0,distance*(2+(arb(dim)/distance).log()))
    return result

def spectra(job):
    degree,period,rank,entries = job
    blocks = {key:arb(value) for key,value in entries.items()}
    def lookup(first,row,second,col):
        if row < col: return lookup(second,col,first,row)
        return blocks.get((first,row,second,col),arb(0))
    total = arb(0)
    trace = arb(0)
    for residue in range(period):
        joint = [(slot,row) for slot in range(rank) for row in range((residue+slot)%period,degree+1,period)]
        output = range(residue,degree+1,period)
        if joint: total -= entropy(arb_mat([[lookup(first,row,second,col) for second,col in joint] for first,row in joint]))
        if output:
            matrix = arb_mat([[sum(lookup(slot,row,slot,col) for slot in range(rank)) for col in output] for row in output])
            trace += matrix.trace()
            total += entropy(matrix)
    return total.str(more=True),trace.str(more=True)

def jobs(channel,noise,path,period):
    size,rows,norm = weights(path,period)
    rank = len(rows)
    assert channel in ('bb84','2pauli') and 0 < noise < exact('1/6')
    gamma = 1-2*noise
    alpha = (1+gamma*gamma)/2 if channel=='bb84' else gamma
    beta = 1-alpha
    determinant = [alpha*beta,alpha*alpha+beta*beta-gamma*gamma,alpha*beta]
    left = arb_poly([alpha,beta])
    right = arb_poly([beta,alpha])
    support = 1+max(index for row in rows for index,value in enumerate(row) if not value.is_zero())
    products = {}
    for first in range(rank):
        for second in range(rank):
            for shift in range((first-second)%period,support,period):
                products[first,second,shift] = [rows[first][index+shift]*rows[second][index] for index in range(support-shift)]
    contracted = [products]
    for sector in range(1,size//2+1):
        contracted.append({key:[sum(coef*value for coef,value in zip(determinant,values[index:index+3])) for index in range(min(len(values),size-2*sector-key[2]+1))] for key,values in contracted[-1].items() if key[2]<=size-2*sector})
    power = [[arb_poly([1])]]
    for degree in range(size+1):
        if degree:
            previous = power
            power = [[(left*previous[0][0]).truncate(support)]]
            for row in range(1,min(degree+1,cutoff)):
                values = previous[row-1]
                diagonal = right*values[-1]
                if row<degree:
                    diagonal += previous[row][row-1].left_shift(1)*(gamma*(degree-row)/row)
                power.append([gamma*values[0]] + [(gamma*values[col]+right*values[col-1]).truncate(support) for col in range(1,row)] + [diagonal.truncate(support)])
        if (size-degree)%2: continue
        sector = (size-degree)//2
        factor = (math.comb(size,sector)-(math.comb(size,sector-1) if sector else 0))/norm
        width = min(degree+1,cutoff)
        roots = [arb(math.comb(degree,index)).sqrt() for index in range(width)]
        entries = {}
        for (first,second,shift),values in contracted[sector].items():
            active = [(index,value) for index,value in enumerate(values) if not value.is_zero()]
            for col in range(width-shift):
                row = col+shift
                poly = power[row][col]
                entry = sum((poly[index]*value for index,value in active),arb(0))*factor*roots[row]/roots[col]
                entries[first,row,second,col] = str(entry)
        yield width-1,period,rank,entries

if __name__ == '__main__':
    channel,noise,filename,period,workers = sys.argv[1:]
    path = Path(filename)
    size,rows,norm = weights(path,int(period))
    cutoff = int(os.getenv('CUTOFF','136'))
    print('cutoff',cutoff)
    print(channel,noise,filename,hashlib.sha256(path.read_bytes()).hexdigest(),ctx.prec,flush=True)
    start = time.time()
    total = trace = arb(0)
    with mp.Pool(int(workers)) as pool:
        for index,(value,mass) in enumerate(pool.imap(spectra,jobs(channel,exact(noise),path,int(period)))):
            total += arb(value)
            trace += arb(mass)
            if index%10==0: print(index,time.time()-start,trace,total/arb(2).log(),flush=True)
    missing = (1-trace).abs_upper()
    assert missing < exact('0.01') and trace.lower() <= 1
    if not missing.is_zero():
        penalty = 2*missing*(1+arb(len(rows)*(size+1)**2).log()-2*missing.log())
        total += arb(0,penalty)
    result = total/arb(2).log()
    print('Ic',result.str(20,more=True),'positive',result>0,'trace',trace,'seconds',time.time()-start)
