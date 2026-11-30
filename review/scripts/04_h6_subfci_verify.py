import json
from pyscf import gto, scf, fci, lib
from pcfmt import run_pcfmt
for R in [2.5, 3.0]:
    mol = gto.M(atom="; ".join(f"H 0 0 {i*R}" for i in range(6)), basis="6-31g", verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1e-12)
    cis = fci.FCI(mf); cis.nroots=4; cis.conv_tol=1e-12; cis.max_cycle=500
    es, vs = cis.kernel()
    s2 = [cis.spin_square(v, mol.nao, mol.nelectron)[0] for v in vs]
    # Independent check: FCI in a different orbital basis (UHF-free, Lowdin orthogonalized AOs)
    r = run_pcfmt(mol, method="v2_t", backend="cpp", n_threads=4)
    print(json.dumps(dict(R=R, E_fci_roots=list(map(float,es)), S2=list(map(float,s2)), E_v2=r.energy_v2, E_v2t=r.energy,
        v2_minus_fci_mHa=(r.energy_v2-es[0])*1e3, v2t_minus_fci_mHa=(r.energy-es[0])*1e3, pcfmt_s2=r.s2, e_hf_pyscf=mf.e_tot)), flush=True)
    print(r.summary())
