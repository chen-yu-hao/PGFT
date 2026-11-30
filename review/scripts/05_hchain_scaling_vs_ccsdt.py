import time, sys, json
from pyscf import gto, scf, cc, lib
from pcfmt import run_pcfmt
lib.num_threads(4)
for n in [4,6,8,10,12,14]:
    mol = gto.M(atom="; ".join(f"H 0 0 {i*1.0}" for i in range(n)), basis="cc-pvdz", verbose=0)
    t=time.time(); r = run_pcfmt(mol, method="v2_t", backend="cpp", n_threads=4); tp=time.time()-t
    t=time.time(); mf=scf.RHF(mol).run(); m=cc.CCSD(mf).run(); et=m.ccsd_t(); tc=time.time()-t
    print(json.dumps(dict(n=n,nao=mol.nao,n_dyn=r.n_dyn,t_pcfmt=tp,t_ccsdt=tc,E_v2t=r.energy,E_ccsdt=m.e_tot+et,diff_mHa=(r.energy-m.e_tot-et)*1e3)),flush=True)
