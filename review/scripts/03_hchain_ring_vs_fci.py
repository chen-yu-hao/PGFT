import time, sys, json, math
from pyscf import gto, scf, cc, fci, lib
from pcfmt import run_pcfmt
lib.num_threads(4)
kind, n, basis = sys.argv[1], int(sys.argv[2]), sys.argv[3]
for R in [float(x) for x in sys.argv[4].split(',')]:
    if kind=="chain":
        atom = "; ".join(f"H 0 0 {i*R}" for i in range(n))
    else:  # ring with nearest-neighbour distance R
        rad = R/(2*math.sin(math.pi/n))
        atom = "; ".join(f"H {rad*math.cos(2*math.pi*i/n)} {rad*math.sin(2*math.pi*i/n)} 0" for i in range(n))
    mol = gto.M(atom=atom, basis=basis, verbose=0)
    t=time.time(); r = run_pcfmt(mol, method="v2_t", backend="cpp", n_threads=4); tp=time.time()-t
    mf = scf.RHF(mol).run()
    e_fci = fci.FCI(mf).kernel()[0]
    o = dict(kind=kind,n=n,basis=basis,R=R,nao=mol.nao,conv=r.converged,s2=r.s2,t=round(tp,2),
             err_v2=(r.energy_v2-e_fci)*1e3, err_v2t=(r.energy-e_fci)*1e3, Ecorr_fci=(e_fci-mf.e_tot)*1e3)
    try:
        mcc = cc.CCSD(mf).run(); et=mcc.ccsd_t(); o['err_ccsdt']=(mcc.e_tot+et-e_fci)*1e3
    except Exception as ex: o['cc']=str(ex)[:50]
    print(json.dumps({k:(round(v,3) if isinstance(v,float) else v) for k,v in o.items()}), flush=True)
