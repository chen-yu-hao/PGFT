import time, sys, json, resource
from pyscf import gto, scf, cc, lib
from pcfmt import run_pcfmt
lib.num_threads(4)
geoms = {
 "h2o": ("O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692", "cc-pvdz"),
 "c2h4": ("C 0 0 0.6695; C 0 0 -0.6695; H 0 0.9289 1.2321; H 0 -0.9289 1.2321; H 0 0.9289 -1.2321; H 0 -0.9289 -1.2321", "cc-pvdz"),
 "c2h6": ("C 0 0 0.7651; C 0 0 -0.7651; H 1.0186 0 1.1573; H -0.5093 0.8821 1.1573; H -0.5093 -0.8821 1.1573; H -1.0186 0 -1.1573; H 0.5093 0.8821 -1.1573; H 0.5093 -0.8821 -1.1573", "cc-pvdz"),
}
name = sys.argv[1]; which = sys.argv[2]
atom, basis = geoms[name]
mol = gto.M(atom=atom, basis=basis, verbose=0)
out = dict(sys=name, nao=mol.nao)
if which == "cc":
    t=time.time(); mf = scf.RHF(mol).run(); mcc = cc.CCSD(mf).run(); t1=time.time()-t
    et = mcc.ccsd_t(); t2=time.time()-t
    out.update(E_hf=mf.e_tot, E_ccsd=mcc.e_tot, E_ccsdt=mcc.e_tot+et, t_ccsd=t1, t_ccsdt_total=t2)
else:
    t=time.time(); r = run_pcfmt(mol, method="v2_t", backend="cpp", n_threads=4); tp=time.time()-t
    out.update(E_v2=r.energy_v2, E_v2t=r.energy, conv=r.converged, t_pcfmt=tp, n_dyn=r.n_dyn)
out['maxrss_GB']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024**2
print(json.dumps(out), flush=True)
