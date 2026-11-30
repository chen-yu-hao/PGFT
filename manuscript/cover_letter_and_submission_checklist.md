# Initial Submission Package: Cover Letters, FAIR Data/Code Audit & Nature Portfolio Reporting Checklist

**Target Venues:**
1. ***Nature Chemistry*** — Concise Flagship Article (`Nature_Chemistry_Manuscript.md`, Figs. 1–5, Table 1)
2. ***The Journal of Chemical Physics*** — Full Theoretical & Computational Companion Article (`JCP_Full_Theory_Paper.md`, Tables S1–S7, `references.bib`)

**Submission Readiness Status:** `ready_with_author_checks` *(All scientific text, verified 50-entry BibTeX bibliography, 5-figure vector/600-DPI suite [Gate QA-3 PASS], standalone C++20/OpenMP/CUDA `pcfmt` v2.0.0 package & `24–120 AO` scaling benchmarks [Gates QA-1 & QA-2 PASS], FAIR audit, and Nature checklists are complete and synchronized; only administrative `[AUTHOR_INPUT_NEEDED]` fields listed in Section 8 require author confirmation prior to journal upload.)*

---

## 1. Locked Terminology Ledger (Cross-Manuscript Consistency Standard)

| Canonical Form | First-Use Expansion | Policy Across All Deliverables |
| :--- | :--- | :--- |
| `PC-FMT` / `PC-FMT v2` | Pair-Canonical Fermionic Hypermatching Theory (`PC-FMT`) | Expand once at first use; use `PC-FMT v1` for baseline, `PC-FMT v2` for base v2 functional |
| `PC-FMT(T)` / `PC-FMT v2(T)` | Intruder-free connected triples (`PC-FMT(T)`) | `PC-FMT(T)` = triples correction $\Delta E_{(T)}^{\text{FMT}}$; `PC-FMT v2(T)` = total energy $E_{\text{v2}} + \Delta E_{(T)}^{\text{FMT}}$ |
| `EX2-V` | exchange-squared virtual gauge (`EX2-V`) | Capitalized identically in text, legends, tables, and code |
| `FCI`, `NPE`, `MAE`, `CSF`, `RDM`, `SOMO`, `EPV`, `CP`, `AO`, `MO` | Full configuration interaction, non-parallelity error, mean absolute error, configuration state function, reduced density matrix, singly occupied molecular orbital, exclusion-principle-violating, counterpoise, atomic orbital, molecular orbital | Define once at first use in each manuscript; retain identical abbreviations throughout |
| Units | `Ha`, `mHa`, `$\mu\text{Ha}$`, `kcal mol$^{-1}$` (*Nat. Chem.*) / `kcal/mol` (*JCP*), `$\text{\AA}$`, `bohr` | Consistent Hartree conversion $1\text{ Ha} = 627.509474\text{ kcal mol}^{-1}$; `bohr` used for Purvis–Bartlett $\text{BeH}_2$ $z$-coordinate |

---

## 2. Submission Deliverable Matrix

| Deliverable | Target Venue | Status | File Path / Owner | Notes |
| :--- | :---: | :---: | :--- | :--- |
| Flagship Article Manuscript | *Nature Chemistry* | **Complete** (`24–120 AO` + Figs. 1–5 integrated) | `manuscript/Nature_Chemistry_Manuscript.md` | Title 12 words; Abstract 139 words; Main Text 2,953 words ($\le 3{,}000$); 6 display items (Figs. 1–5 + Table 1) |
| Full-Theory Companion / SI | *J. Chem. Phys.* / *Nat. Chem.* SI | **Complete** (`24–120 AO` + Tables S1–S7c integrated) | `manuscript/JCP_Full_Theory_Paper.md` | Complete proofs, working equations, unit tests, 21-suite & `7–120 AO` scaling tables |
| Verified BibTeX Bibliography | Both | **Complete (50 entries, 100% verified)** | `manuscript/references.bib` | Exact 1-to-1 match with Refs 1–50; zero fabricated DOIs or hallucinated citations |
| Publication Figures (Figs. 1–5) | Both | **Complete (Gate QA-3 PASS)** | `manuscript/figures/` | Editable `.pdf`/`.svg` + 600-DPI `.png`/`.tiff` + `figures_manifest.md` (`0 fail, 0 warn`) |
| Standalone Open-Source Software | Both | **Complete (Gates QA-1 & QA-2 PASS)** | `pcfmt_pkg/` | MIT-licensed `pcfmt` v2.0.0 C++20/OpenMP/CUDA + pybind11 + Python/PySCF + CTest/pytest |
| End-to-End QA Audit Ledger | Internal pre-submission | In final Gate QA-4 sign-off (`@qa-verifier`) | `manuscript/submission_qa_report.md` | 5-gate numerical, visual, editorial, and hygiene sign-off |
| Title Page & Author Declarations | Both | Template ready — author input needed | Section 8 below | Authorship, affiliations, ORCIDs, CRediT, funding, conflicts, DOIs |

---

## 3. Initial-Submission Cover Letter — *Nature Chemistry* (Article)

> Dear Editors of *Nature Chemistry*,
>
> Please consider our manuscript, *"Fermionic hypermatching resolves strong and dynamic electron correlation from a single reference,"* for publication as an Article in *Nature Chemistry*.
>
> A longstanding division in quantum chemistry separates polynomial-scaling single-reference coupled-cluster methods, which collapse or diverge when chemical bonds break or orbitals cross, from multireference approaches, which handle strong correlation reliably but demand manually selected active spaces of exponential size. In this work, we introduce **Pair-Canonical Fermionic Hypermatching Theory (`PC-FMT v2`)** together with an intruder-free connected-triples extension (**`PC-FMT(T)`**), providing a deterministic, zero-active-space, parameter-free, single-configuration explicit wavefunction that unifies multi-bond static correlation and weak London dispersion at polynomial $\mathcal{O}(N^6)$ cost.
>
> Our central conceptual advance replaces unrestricted single-exponential cluster excitations—which we prove suffer an intrinsic exclusion-principle-violating spin collision ($\frac{5}{3} \neq 1$) even in exact variational `VCCSD`—with an exact non-truncated pair-canonical unitary transformation coupled to two sequential Pauli-disjoint fermionic hypermatchings contracted through self-edge-free Heilmann–Lieb Kikuchi-3 and bipartite virtual-cavity marginals. Across 21 benchmark suites spanning 164 exact full-configuration-interaction (`FCI`) geometries and production `cc-pVDZ` pathways, `PC-FMT v2` exhibits zero sub-FCI collapses (and `PC-FMT v2(T)` shows only one $-52\ \mu\text{Ha}$ perturbative micro-dip), preserves exact spin purity ($\max|\langle\hat{S}^2\rangle - S(S+1)| = 2.13\times 10^{-14}$) and sub-microhartree size consistency ($\le 1.49\times 10^{-6}\ \mu\text{Ha}$ via a smooth $SO(3)$-invariant virtual gauge), breaks single, double, and triple bonds smoothly ($\text{H}_2$, $\text{H}_2\text{O}$, $\text{N}_2$, $\text{F}_2$), matches `CAS(4,4)+NEVPT2` on 48-AO ethylene biradical torsion to $+0.15\text{ kcal mol}^{-1}$ without cusps, achieves $+0.40\text{ kcal mol}^{-1}$ accuracy on the $\text{H}_3^\ddagger$ barrier, outperforms `RCCSD` on counterpoise-corrected $\text{He}_2$ dispersion, and scales to 120 atomic orbitals in a standalone MIT-licensed C++20/OpenMP/CUDA package (converging full multireference 114-AO benzene in $31.77\text{ GiB}$ vs $539.3\text{ TiB}$ dense and 120-AO $(\text{H}_2\text{O})_5$ with $11.90\times 10^6$ CSFs in $45.18\text{ GiB}$ vs $1.007\text{ PiB}$ dense—a 23,365-fold memory reduction—with $\le 8.0\times 10^{-14}\text{ Ha}$ FP64 parity and exact $0.00\times 10^0\text{ Ha}$ OpenMP determinism). All residual limitations—including $3.7\text{–}5.3\text{ kcal mol}^{-1}$ triple-bond hydrogenation errors, avoided-crossing localization sensitivity, and hardware/prefactor boundaries—are documented transparently.
>
> Because this framework resolves a foundational electronic-structure bottleneck affecting catalysis, photochemistry, bond activation, and noncovalent assembly through an open-source, black-box software package, we believe it will be of broad interest to *Nature Chemistry*'s readership.
>
> We confirm that this manuscript is original, has not been published elsewhere, is not under consideration by another journal, and has been approved by all authors. A companion full-theory manuscript detailing the complete algebraic proofs, closed-form matrix elements, and extended 21-suite benchmark tables (`JCP_Full_Theory_Paper.md`) is provided for editorial transparency and referee reference (`[AUTHOR_INPUT_NEEDED: confirm whether submitted simultaneously to J. Chem. Phys. or included solely as Supplementary Information, and disclose any preprint DOI and competing-interests status]`).
>
> Thank you for your time and consideration.
>
> Sincerely,  
> `[AUTHOR_INPUT_NEEDED: Corresponding Author Name, Title, Institution, Address, Email, ORCID]`

---

## 4. Initial-Submission Cover Letter — *The Journal of Chemical Physics* (Article)

> Dear Editor of *The Journal of Chemical Physics*,
>
> Please consider our manuscript, *"Pair-Canonical Fermionic Hypermatching Theory (`PC-FMT v2`) and Intruder-Free Connected Triples (`PC-FMT(T)`): Exact Algebra, Variational Cavity Contractions, Matrix-Free $\mathcal{O}(N^6)$ Implementation, and 21-Suite Benchmarks,"* for publication as an Article in *The Journal of Chemical Physics*.
>
> This paper develops the complete first-principles mathematical derivation, exact theorems, matrix-free tensor-contraction algorithms, and comprehensive benchmark validation of a new deterministic, finite-basis, single-configuration explicit-wavefunction framework (`PC-FMT v2` + `PC-FMT(T)`) that captures strong multi-bond static correlation and weak dispersion simultaneously without manual active spaces, empirical parameters, or density-functional approximations.
>
> Specifically, the manuscript establishes: (1) two algebraic no-go theorems proving the single-exponential spin-collision obstruction for `CCSD`/`VCCSD` and the particle-hole parity obstruction for real two-body unitary flows (`UCCSD`/`IM-SRG(2)`/`DSRG(2)`), alongside analytical counterexamples demonstrating sub-FCI collapse in local-metric `CPF` functionals; (2) exact non-truncated pair-canonical unitary algebra (Theorem 3) and Pauli-disjoint two-layer fermionic hypermatching contracted via Kikuchi-3 and self-edge-free virtual-cavity marginals, including complete closed/open-shell unification and a 15-state internal two-pair manifold completing 20/20 singlet FCI CSFs on $(4e,4o)$ $\text{H}_4$; (3) a $C^\infty$-smooth, strictly $SO(3)$-invariant exchange-squared virtual gauge (`EX2-V`) that slashes $\text{He}\cdots\text{Be}$/6-31G size-consistency errors 328,000-fold to $1.485\times 10^{-6}\ \mu\text{Ha}$; (4) intruder-free `PC-FMT(T)` featuring a zero-parameter spin-overlap bound (`Finding P2-6`), pure-2-RDM $S_3$-covariant three-hole spin metrics, and a streaming two-pass Arrowhead Rayleigh–Ritz secular-cavity contraction proved bounded on all shared-vertex counterexamples; and (5) a standalone MIT-licensed matrix-free C++20/OpenMP/CUDA implementation (`pcfmt` v2.0.0) achieving $\le 8.01\times 10^{-14}\text{ Ha}$ parity with our frozen `v1.4` JAX reference across 10 systems, exact $0.00\times 10^0\text{ Ha}$ OpenMP thread determinism (1–8 threads), $\le 5.55\times 10^{-17}\text{ Ha}$ Tesla T4 CUDA FP64 parity (`20/20` CTest), and converged full-multireference scaling up to 114-AO benzene ($8.61\times 10^6$ CSFs, $31.77\text{ GiB}$) and 120-AO $(\text{H}_2\text{O})_5$ ($11.90\times 10^6$ CSFs, $45.18\text{ GiB}$ vs $1.007\text{ PiB}$ dense v1; empirical Layer-3 scaling $\propto N^{3.99}$).
>
> The mathematical derivations, exact determinant-level unit tests (`UT-v2.1`–`UT-v2.8`), 21-suite benchmark tables, and open-source C++20/CUDA engine fit squarely within the core methodological mission of *The Journal of Chemical Physics*. We confirm originality, all-author approval, and declare any related flagship summary submission (`[AUTHOR_INPUT_NEEDED: clarify concurrent Nature Chemistry submission / preprint disclosure and competing interests]`).
>
> Sincerely,  
> `[AUTHOR_INPUT_NEEDED: Corresponding Author Name, Institution, Email, ORCID]`

---

## 5. Editorial Highlights & Significance Summary

- **Algebraic root cause of single-reference collapse:** Proves the single-exponential spin-collision obstruction (`VCCSD` $\frac{5}{3}\neq 1$), the two-body unitary particle-hole parity barrier, and analytical `CPF` collapse counterexamples, then resolves all three via exact pair-canonical unitaries plus Pauli-disjoint fermionic hypermatching.
- **Zero-active-space unification of static and dynamic correlation:** Achieves 0/164 exact-FCI sub-FCI violations in `PC-FMT v2` (and 1/164 $-52\ \mu\text{Ha}$ micro-dip in `PC-FMT v2(T)`), exact spin purity ($2.13\times 10^{-14}$), $\le 1.49\times 10^{-6}\ \mu\text{Ha}$ size consistency, $+0.15\text{ kcal mol}^{-1}$ accuracy on 48-AO $\text{C}_2\text{H}_4$ torsion, $+0.40\text{ kcal mol}^{-1}$ on $\text{H}_3^\ddagger$, and variational sub-$\mu\text{Ha}$ long-range $\text{He}_2$ dispersion.
- **Intruder-free connected triples (`PC-FMT(T)`):** Combines zero-division pure-2-RDM $S_3$ spin metrics, `Finding P2-6` spin-overlap regularization, and streaming two-pass Arrowhead Rayleigh–Ritz secular-cavity contractions—exact zero on $N\le 2$ and $(4e,4o)$ systems and $2.17\times 10^{-19}\text{ Ha}$ parity with weak-limit `CCSD[T]`.
- **Native C++20/OpenMP/CUDA scaling to 120 AOs:** Converges full multireference `PC-FMT v2` on 114-AO benzene ($8.61\times 10^6$ CSFs, $31.77\text{ GiB}$, 17,386$\times$ less RAM than dense v1, $2.37\times$ 4-core OpenMP speedup) and 120-AO $(\text{H}_2\text{O})_5$ ($11.90\times 10^6$ CSFs, $45.18\text{ GiB}$ vs $1.007\text{ PiB}$ dense v1, 23,365$\times$ reduction), with $\le 8.01\times 10^{-14}\text{ Ha}$ JAX parity, $0.00\times 10^0\text{ Ha}$ bitwise OpenMP determinism, and $\le 5.55\times 10^{-17}\text{ Ha}$ Tesla T4 CUDA FP64 parity (`19/19` CPU & `20/20` CUDA CTest).

---

## 6. FAIR Data & Code Availability Audit (`nature-data` 8-Step Protocol)

### 6.1 Complete Supporting Dataset & Software Inventory

| Asset / Dataset Family | Supporting Manuscript Claims | Format & Approx. Size | Access Route | Repository & Identifier Strategy |
| :--- | :--- | :--- | :--- | :--- |
| `fci_references.json` | Exact FCI, RHF/UHF/MP2/CCSD/CCSD(T)/NEVPT2 baselines for original 13 suites (146 FCI pts + $\text{He}_2$ + $\text{N}_2$/6-31G) | JSON (`~250 KB`) | Public repository + Supplementary Data | Zenodo dataset archive DOI (`[AUTHOR_INPUT_NEEDED]`) + GitHub release |
| `v2_references.json` | Exact FCI (`BeH2/6-31G`, `H3‡/cc-pVDZ`), `CASSCF/NEVPT2`, `RCCSD(T)` baselines for 8 production suites & 12-mol ladder | JSON (`162 KB`) | Public repository + Supplementary Data | Same Zenodo archive DOI |
| `pcfmt_benchmark_results.json` | Frozen `PC-FMT v1` 13-suite comparison baseline (Figs. 2b, 4b; Table 1, S2) | JSON | Public repository | Same Zenodo archive DOI |
| `v2_results.json` | Refreshed post-`P2-6` `PC-FMT v2` & `v2(T)` 21-suite benchmark dataset (Figs. 2–4; Tables 1, S2–S6) | JSON (`330 KB`) | Public repository + Source Data | Same Zenodo archive DOI + Nature Source Data package |
| `v2_scaling_results.json` | JAX v2 12-molecule `7 -> 86 AO` scaling ladder & empirical fits (Fig. 5; Table S7) | JSON (`15 KB`) | Public repository + Source Data | Same Zenodo archive DOI |
| `cpp_cuda_perf_results.json` | Native C++20/OpenMP/CUDA FP64 parity, thread determinism, & `24 -> 120 AO` scaling benchmarks (Fig. 5; Tables S1, S7b–c) | JSON (`41 KB`) | Public repository + Source Data | Same Zenodo archive DOI |
| `pcfmt_pkg/` (standalone code) | Reproducible MIT-licensed `pcfmt` v2.0.0 C++20/OpenMP/CUDA + pybind11 + Python/PySCF package, CTest & pytest suites, CLI, examples | Source tarball / git repo | Public code repository + archived Zenodo software DOI | GitHub + Zenodo versioned software release (`MIT Licence`; `[AUTHOR_INPUT_NEEDED: URL & DOI]`) |
| `manuscript/figures/` scripts | Exact matplotlib/vector plotting scripts generating Figs. 1–5 from JSON source data | Python scripts + `.pdf`/`.svg`/`.png` | Public repository | Same GitHub / Zenodo release |

### 6.2 FAIR Metadata & DataCite Audit Checklist

| FAIR Principle / Check | Status | Audit Verification & Action Required |
| :--- | :---: | :--- |
| **Findable**: Persistent DOI, descriptive title, keywords, version tag, DataCite core fields (Identifier, Creator, Title, Publisher, Year, ResourceType) | Action before final acceptance | Deposit all JSON datasets + `pcfmt_pkg` release on Zenodo and replace `[AUTHOR_INPUT_NEEDED]` DOI placeholders before final acceptance; never use "available upon request". |
| **Accessible**: Open standard HTTPS resolution, explicit access route for peer review | **Ready** | Complete source archive and JSON source data bundled directly for initial peer review; zero third-party restricted datasets. |
| **Interoperable**: Standard machine-readable formats (JSON, BibTeX, Python, C++20/CMake), explicit units (`Ha`, `mHa`, `uHa`, `kcal/mol`, `Å`, `bohr`) | **Pass** | All JSON files include explicit unit suffixes (`_uha`, `_kcal`, `_ang`, `_bohr`, `_s`, `_mb`) and standard PySCF Gaussian basis labels. |
| **Reusable**: Dataset README, checksums, exact software versions (`PySCF`, `JAX`, GCC 13.3/`nvcc` 13.0.88, OpenBLAS), explicit open licence (`CC-BY-4.0` for data; `MIT` confirmed for `pcfmt` v2.0.0 code) | Action before final acceptance | Include top-level `DATA_README.md` with column/key dictionary, SHA-256 checksums, and author-approved data licence (`[AUTHOR_INPUT_NEEDED]`). |

---

## 7. Nature Portfolio Reporting Summary & Software Submission Checklist

| Checklist Item | Verification Result |
| :--- | :--- |
| **Statistical & numerical transparency** | All 21 suites and all 164 exact-FCI geometries reported without cherry-picking; single-pass `BeH2/6-31G z=3.00` basin sensitivity (and `pcfmt` v2.0.0 deterministic fix), `-52 uHa` single `(T)` micro-dip, `F2` `+6.8 mHa` plateau, `N2/STO-3G` `1.4 Å` peak, triple-bond hydrogenation `3.7–5.3 kcal/mol` residuals, and Tesla T4 1:32 FP64 hardware note explicitly disclosed in main text and tables. |
| **Precision & determinism** | Strict IEEE 754 `FP64` throughout; exact `0.00e+00 Ha` OpenMP bitwise thread determinism across 1–8 threads (Gate QA-1 PASS, `19/19` CPU & `20/20` CUDA CTest, `10/10` $\le 8.01\times 10^{-14}\text{ Ha}$ JAX parity, `6/6` $\le 5.55\times 10^{-17}\text{ Ha}$ CUDA parity); zero stochastic Monte Carlo noise; zero DFT/XC/grid dependencies (verified by automated AST purity test in `pcfmt_pkg`). |
| **Software installation & test reproducibility** | Clean-room wheel `pip install .`, editable install, pure-Python JAX fallback, standalone `ctest` (`19/19` CPU, `20/20` CUDA), and installed-wheel `pytest` (`28` passed, `1` CUDA-skipped on CPU VM, `0` failed) including algebraic unit tests (`UT-v2.1..2.8`), deterministic `BeH2/6-31G` reproduction, CLI `pcfmt-run`, and Examples `01`–`02`. |
| **Display-item & word-count compliance (*Nature Chemistry*)** | Title 12 words ($\le 15$); Abstract 139 words ($\le 150$, zero citations/equations); 6 display items (Figs. 1–5 + Table 1); Main Text compressed strictly below 3,000 words (2,953 body words post-C++20/CUDA integration). |
| **Initial vs. accepted-in-principle file preflight** | Initial submission: format-free single-column manuscript PDF/DOCX + high-res Figs. 1–5 + Supplementary Theory (`JCP_Full_Theory_Paper.md`) + reviewer code/data archive. Accepted-in-principle: editable vector figures (`.pdf`/`.eps`/`.svg`), Source Data spreadsheets/JSONs, minted Zenodo DOIs, and completed Nature Portfolio Reporting Summary PDF. |
| **Ethics / human / animal / clinical compliance** | Not applicable (purely theoretical and computational quantum chemistry study; no human, animal, clinical, biological, or field-collected specimens). |

---

## 8. Consolidated `AUTHOR_INPUT_NEEDED` Checklist

Before submitting to *Nature Chemistry* or *The Journal of Chemical Physics*, the authors must supply or confirm the following non-inferable administrative items:
1. **Author List & Order**: Full names, institutional affiliations, present addresses, equal-contribution/senior-author notes, corresponding-author email(s), postal address, and ORCIDs.
2. **CRediT Author Contributions**: Confirmed role assignments (Conceptualization, Methodology, Software, Validation, Formal analysis, Data curation, Writing – original draft, Writing – review & editing, Visualization, Supervision, Funding acquisition).
3. **Funding & Acknowledgements**: Grant agencies, grant identifiers, and high-performance computing / Google Colab acknowledgements.
4. **Competing Interests**: Explicit declaration (e.g., no competing interests, or list of patents/affiliations).
5. **Preprint & Concurrent-Submission Coordination**: Confirm whether `JCP_Full_Theory_Paper.md` will be submitted concurrently to *J. Chem. Phys.* (with cross-referenced companion disclosure in both cover letters and preprints on arXiv/ChemRxiv) or folded into *Nature Chemistry* Supplementary Information.
6. **Public Repository URLs, Licences & Zenodo DOIs**: Mint persistent Zenodo DOIs for the benchmark JSON dataset (`CC-BY-4.0` or `CC0`) and the versioned `pcfmt` v2.0.0 software release (`MIT Licence` confirmed in `pcfmt_pkg/LICENSE`), and insert the live URLs/DOIs into the Data Availability and Code Availability sections.
7. **Suggested / Opposed Reviewers**: 4–6 independent quantum chemistry referees (verified free of recent co-authorship, institutional overlap, or personal conflict) covering coupled-cluster/multireference theory, geminal/strong-correlation wavefunctions, and high-performance quantum chemistry software.
8. **AI / LLM Assistance Disclosure**: Complete the journal-specific declaration of computational/writing tools used, in accordance with Springer Nature and AIP Publishing policies.
