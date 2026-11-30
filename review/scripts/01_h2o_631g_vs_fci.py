import time, sys, json
import numpy as np
from pyscf import gto, scf, fci, cc
from pcfmt import run_pcfmt
def run(atom, basis, spin=0, unit="Angstrom", do_fci=True):
    mol = gto.M(atom=atom, basis=basis, spin=spin, unit=unit, verbose=0)
    t=time.time(); r = run_pcfmt(mol, method="v2_t", backend="cpp", n_threads=4); tp=time.time()-t
    mf = scf.RHF(mol).run() if spin==0 else scf.ROHF(mol).run()
    out = dict(sys=atom[:40], basis=basis, nao=mol.nao, E_v2=r.energy_v2, E_v2t=r.energy, conv=r.converged, s2=r.s2, t_pcfmt=tp)
    t=time.time()
    try:
        mcc = cc.CCSD(mf).run(); et = mcc.ccsd_t(); out.update(E_ccsd=mcc.e_tot, E_ccsdt=mcc.e_tot+et)
    except Exception as e: out['cc_err']=str(e)
    out['t_cc']=time.time()-t
    if do_fci:
        t=time.time(); cis = fci.FCI(mf); e,_ = cis.kernel(); out['E_fci']=e; out['t_fci']=time.time()-t
        out['err_v2_mHa']=(r.energy_v2-e)*1e3; out['err_v2t_mHa']=(r.energy-e)*1e3
        if 'E_ccsdt' in out: out['err_ccsdt_mHa']=(out['E_ccsdt']-e)*1e3
    print(json.dumps(out), flush=True)
geom = sys.argv[1]
if geom=="h2o":
    for R in [0.96, 1.5, 2.0, 2.8]:
        import math
        th=104.5/2*math.pi/180
        run(f"O 0 0 0; H 0 {R*math.sin(th)} {R*math.cos(th)}; H 0 {-R*math.sin(th)} {R*math.cos(th)}", "6-31g")
elif geom=="n2":
    for R in [1.1, 1.6, 2.2]:
        run(f"N 0 0 0; N 0 0 {R}", "6-31g")
