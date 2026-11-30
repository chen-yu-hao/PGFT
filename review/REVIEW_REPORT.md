## 审查报告：PGFT / PC-FMT（`main` @ `8408a5c`）的代码、结果与计算标度

**总体结论：按现稿不适合投稿，尤其不适合 *Nature Chemistry*。**
- **PGFT v2** 已被作者自己的 GSCDB137 基准否定：精度明显差于 PBE，耗时是 PBE 的 27 倍，实测标度也不是 O(N³)。
- **PC-FMT v2** 可以复现，在少数几根键的离解上确有优势。但三个核心卖点（变分保护、零经验参数、标度/成本优势）经独立核查后不成立或被夸大。

**审查环境：** 4 核容器，PySCF 2.15.1。`pcfmt` v2.0.0 的 C++20/OpenMP/OpenBLAS 后端本地编译（CUDA 关闭），运行时设 `OPENBLAS_NUM_THREADS=1`、4 个 OpenMP 线程。对照用 PySCF 的 RHF / CCSD(T) / FCI。复现脚本附在文末。

---

### ✅ 可复现的部分
- H₂O/6-31G 对称拉伸与稿件完全一致。2.80 Å 处 v2 比 FCI 高 0.062 mHa，v2(T) 比 FCI 低 0.052 mHa；整条曲线平滑，⟨S²⟩ = 0。
- H₂O/cc-pVDZ 的 `E_v2` 与 `cpp_cuda_perf_results.json` 一致到约 3 μHa。

| H₂O/6-31G，R(O–H)/Å | 0.96 | 1.5 | 2.0 | 2.8 |
|---|---|---|---|---|
| v2 − FCI (mHa) | +2.63 | +2.79 | +2.03 | +0.06 |
| v2(T) − FCI (mHa) | +2.34 | +2.46 | +1.86 | −0.05 |
| RCCSD(T) − FCI (mHa) | +0.53 | +1.07 | −9.02 | −79.81 |

---

### 🔴 P0：核心主张不成立

#### 1. “变分保护 / 0 / 164 个构型低于 FCI”被反例否定
在稿件 21 组基准之外的标准强关联体系上，PC-FMT 收敛（|g| ≈ 1e-12，⟨S²⟩ = 0）到了**低于精确基态**的能量：

| 体系 | R/Å | v2 − FCI (mHa) | v2(T) − FCI (mHa) |
|---|---|---|---|
| 线形 H₆ / 6-31G | 2.0 | +1.56 | **−2.16** |
| 线形 H₆ / 6-31G | 2.5 | **−4.26** | **−6.20** |
| 线形 H₆ / 6-31G | 3.0 | **−6.17** | **−6.67** |
| H₈ 环 / STO-3G | 1.5 | +2.44 | **−0.76** |

- FCI 用 4 个根复核，最低根 ⟨S²⟩ = 0，是全局基态。例如 R = 3.0 Å 时 E_FCI = −2.992497 Ha，而 `E_v2` = −2.998666 Ha。
- 以 R = 3.0 Å 为例：L1+2 能量 −2.991822 Ha 仍高于 FCI 0.68 mHa，L3 动态层却贡献了 −6.84 mHa，冲过了 FCI。可见非变分性来自 L3。
- 原因在结构上。L3 用 Bayati–Nair cavity / Kikuchi-3 边际（`solver.py:217`）近似匹配多项式，这是 Bethe 型近似，只在树状图上精确。泛函里还含有局域分母和位移。JCP 稿件 §“Non-Variationality of Unconstrained Outer L1+2+3 Minimization”自己也承认整体泛函不变分。
- 因此 “0/164” 只反映测试集的选择，不是方法本身的性质。摘要、正文和 cover letter 中“eliminates sub-FCI collapse”“variational stability”的表述需要删除或改写。

#### 2. 计算成本与标度：没有优势，且稿件的拟合有问题
- **理论标度**为 O(N⁶) 计算 + O(N⁴) 内存，(T) 为 O(N⁷)，与 CCSD / CCSD(T) 同级，渐近上没有优势。
- **实测**（同一台机器、同样 4 线程；两边计时都包含 RHF）：

| 体系 | N_AO | PC-FMT v2(T) | RCCSD(T) | 倍数 |
|---|---|---|---|---|
| H₂O / cc-pVDZ | 24 | 7.8 s / 0.27 GB | 0.27 s / 0.13 GB | 29× |
| C₂H₄ / cc-pVDZ | 48 | 142.6 s / 1.42 GB | 2.16 s / 0.18 GB | 66× |
| H₄ 链 / cc-pVDZ (R = 1.0 Å) | 20 | 0.94 s | 0.21 s | 4.5× |
| H₈ | 40 | 13.1 s | 0.49 s | 27× |
| H₁₂ | 60 | 111.2 s | 1.52 s | 73× |
| H₁₄ | 70 | 225.8 s | 2.62 s | 86× |

  H 链上 PC-FMT 耗时约 ∝ N^4.3（只看最后 4 点为 N^5.3），参数数 `n_dyn` ∝ N^4.3。与 CCSD(T) 的倍数随体系增大持续上升。
- **`cpp_cuda_perf_results.json` / Fig. 5 本身的问题：**
  - 10 个体系的 L3 迭代次数全部是 56–60 次，很可能被迭代上限截断（`theory_proposal/code/test_pcfmt_v2_parity.py:522` 用的正是 `maxiter=60`），会把大体系的耗时压低。
  - L1+2 耗时不单调：C₃H₄（62 AO）415 s，比它大的 C₄H₆（86 AO）只要 137 s；(H₂O)₃ 478 s，(H₂O)₄ 只要 216 s。
  - 收敛阈值随体系增大而放宽：|∇E₁₂|∞ 在 ≤ 86 AO 时 ≤ 8e-8，到 114 AO 苯放宽为 1.7e-5。
  - 由此得到的“总耗时 ∝ N^2.77”没有物理意义。可比的指标是 L3 求解 ∝ N^3.99（受迭代上限影响）和 (T) ∝ N^5.93。
  - “比 v1 稠密 H 省 17,386× / 23,365× 内存”是稻草人对比：没有任何方法会在双激发空间构造稠密 H。CCSD 处理同样的体系只需不到 1 GB。
  - **生成该 JSON 的脚本不在仓库中**，只有画图脚本 `manuscript/figures/make_fig5.py` 读取它，所以 Fig. 5 和 120 AO 的结论无法复现。

#### 3. PGFT v2 被作者自己的 GSCDB137 报告否定
数据来自 `benchmarks/gscdb137/GSCDB137_BENCHMARK_REPORT.md`：
- 20 个子集、463 个反应（def2-SVP）的 overall RelMetric：PGFT **17.06**，PBE 6.32，CF22D 4.62。MAE：PGFT **32.4** kcal/mol，PBE 13.8，CF22D 10.0。
- 802 个分子总耗时 36.7 h，是 PBE 的 **27.5×**。
- README 和徽章写的是“Strictly O(N³)”，实测总标度指数却是 **3.5–4.7**，静态 SCF 部分为 4.0–4.8。
- 25 个分子的 E_stat 比 E_HF 还高，最多高 **+324 mHa**（CuBr），说明 ISDF-THC 拟合在重元素上本身就非变分。
- README 的“Key Accuracy Breakthroughs”表（5 个反应、STO-3G/6-31G 小体系）与这份报告直接矛盾。

---

### 🟠 P1：主要问题

#### 4. 多对强关联体系精度不足
H₁₀ / STO-3G 线形链与 FCI 的误差（mHa）：

| R/Å | 0.8 | 1.0 | 1.4 | 1.8 | 2.2 | 2.6 | 3.2 |
|---|---|---|---|---|---|---|---|
| v2 | 5.90 | 13.24 | 15.31 | **24.16** | 9.85 | 2.69 | 0.06 |
| v2(T) | 5.63 | 13.05 | 15.03 | 19.52 | 7.07 | 1.87 | 0.06 |

非平行误差约 24 mHa（约 15 kcal/mol）。稿件的测试集中，同时强关联的电子对最多只有 2–3 个。另外，N₂/cc-pVDZ 的 Dₑ 比 NEVPT2 低 11–13 kcal/mol，F₂ 低 4–5 kcal/mol，与稿件“accurately describes triple-bond dissociation”的说法不符。

#### 5. 平衡构型精度低于 CCSD(T)，误差随体系线性增长
- H₂O/cc-pVDZ：v2(T) 比 CCSD(T) 高 2.8 mHa；C₂H₄/cc-pVDZ 高 4.2 mHa。
- H 链（cc-pVDZ，R = 1.0 Å，这一区域 CCSD(T) 可靠，在 H₁₀/STO-3G 上与 FCI 只差约 0.1–0.2 mHa）：v2(T) − CCSD(T) 从 H₄ 的 +1.4 mHa 增长到 H₁₄ 的 **+18.9 mHa**，每个 H 原子约多漏 1.35 mHa 关联能。体系越大，误差越大。
- 4 个反应的热化学测试中，三键加氢的误差为 3.7–5.9 kcal/mol。

#### 6. “零经验参数”不成立，存在在测试集上调参的问题
- `pcfmt_pkg/src/pcfmt/solver.py` 中至少有 9 处分母下限 `max(h_d, 0.1)` 一类，13 处 `np.maximum(0.0, …)` 截断，初值用 0.05 / 0.1 位移（`solver.py:6298`），还有 5/6–1/6 加权和 1e-10 零模阈值等硬编码常数。
- 代码里有 26 处 “Finding P2-x / Patch A / Auditor #… / Round-3” 补丁标记，并有专门针对 `BeH2/6-31G z = 3.00` 的处理（`localization.py`）。这些都是在看到基准失败之后加入的，等于在验证集上做隐式拟合。
- PGFT 中同样有 `c_thc = 18`、`n_rad = 28`、4 个种子的多起点优化，以及不连续的 `C_ovlp > 1e-4` 阈值（`src/pgft/dynamic_acfd.py:79`）。作者自己的报告也指出，这个阈值会在异核二聚体上造成 ±12–17 kcal/mol 的跳变。

#### 7. 对照方法与基准集选择
- 主要对照是 RCCSD(T)，而且是在它众所周知会失效的区域，属于稻草人对比。
- 缺少同类方法对比：UCCSD(T)/破缺对称解、pCCD(+LCC) / 冻结对 CC、CCVB-SD、DOCI、v2RDM、MRCI+Q、DMRG / SHCI、AFQMC。成本方面应对比 DLPNO-CCSD(T)。
- 164 个“FCI”点全部是 STO-3G / 6-31G 下的极小体系。缺少大基组或 CBS 结果、标准测试集（W4-11、GMTKN55 子集、Simons H 链基准），也没有几何结构或梯度测试。

---

### 🟡 P2：稿件与仓库层面
8. **稿件尚未完成，行文像自动生成：** 有 20 处 `[AUTHOR_INPUT_NEEDED]`；正文夹着内部开发标签（“Finding P2-6”“Referee #2 torture audit”“Adversarial testing caught …”）；术语过度堆砌。Springer Nature 和 AIP 都要求披露 AI 使用，作者也需要能独立讲清每一步推导。
9. **重复发表风险：** cover letter 计划同时向 *Nature Chemistry* 和 *JCP* 投内容大量重叠的两篇稿件。
10. **CI 覆盖范围：** GitHub Actions 只构建和测试 PGFT（`cpp/` 与 `tests/test_pgft_pytest.py`），**完全不覆盖论文所依据的 `pcfmt_pkg`**。README 上的 “CI Passing” 是一张静态 shields 徽章。我在本地运行 `pcfmt_pkg/tests`：22 个通过，7 个跳过（跳过的是需要 JAX 或 CUDA 的对拍测试）。也就是说这些测试能跑通，只是没有接入 CI。
11. **历史与可追溯性：** 一次提交加入了约 45 MB 的代码、数据、图和两篇稿件，看不出每次修改与基准结果之间的对应关系。

---

### 建议（如果要发表）
1. **重新定位**为 JCTC / JCP 级别的方法论文：一个自旋纯、尺寸一致、无需选活性空间、基于电子对的方法，主打少数几根键的离解，局限性如实写明。PGFT 不要放进同一篇论文，或者如实报告它的失败。
2. **删除或严格证明**“变分保护”和“零参数”；把 H₆ / H₈ 这类低于 FCI 的反例和 H₁₀ 的误差写进论文。
3. **补测**：H 链（H₁₀–H₅₀，含大基组）、N₂ / Cr₂ 大基组、标准多参考测试集；与 pCCD-LCC、CCVB-SD、DMRG / SHCI 等同类方法对比。
4. **如实对比成本**：与 CCSD(T)、DLPNO-CCSD(T) 在同一硬件上比较；去掉迭代上限，统一收敛阈值；按同类分子族拟合标度；公开所有生成数据的脚本。
5. **补齐工程**：把 `pcfmt_pkg` 的测试加入 CI；拆分提交；去掉静态徽章。

<details><summary>复现脚本（H₆ 低于 FCI 的反例 + 耗时对比）</summary>

```python
# pip install pyscf；然后在 pcfmt_pkg/ 下执行 PCFMT_ENABLE_CUDA=OFF pip install -e . --no-build-isolation
# 运行前设置 OPENBLAS_NUM_THREADS=1
from pyscf import gto, scf, fci, cc
from pcfmt import run_pcfmt
import time

# 1) 线形 H6/6-31G：PC-FMT 低于 FCI 基态
for R in (2.5, 3.0):
    mol = gto.M(atom="; ".join(f"H 0 0 {i*R}" for i in range(6)), basis="6-31g", verbose=0)
    mf = scf.RHF(mol).run()
    s = fci.FCI(mf); s.nroots = 4; s.conv_tol = 1e-12
    e, v = s.kernel()
    r = run_pcfmt(mol, method="v2_t", backend="cpp", n_threads=4)
    print(R, "v2-FCI = %.2f mHa" % ((r.energy_v2 - e[0]) * 1e3),
          "v2(T)-FCI = %.2f mHa" % ((r.energy - e[0]) * 1e3),
          "S2(FCI root0) = %.1e" % s.spin_square(v[0], mol.nao, mol.nelectron)[0])
# 期望输出：2.5 -> -4.26 / -6.20；3.0 -> -6.17 / -6.67

# 2) H 链 cc-pVDZ：与 CCSD(T) 的耗时和能量对比
for n in (4, 8, 12, 14):
    mol = gto.M(atom="; ".join(f"H 0 0 {i*1.0}" for i in range(n)), basis="cc-pvdz", verbose=0)
    t = time.time(); r = run_pcfmt(mol, method="v2_t", backend="cpp", n_threads=4); tp = time.time() - t
    t = time.time(); m = cc.CCSD(scf.RHF(mol).run()).run(); et = m.ccsd_t(); tc = time.time() - t
    print(n, mol.nao, "%.1fs vs %.2fs" % (tp, tc), "dE = %.2f mHa" % ((r.energy - m.e_tot - et) * 1e3))
```
</details>

---

### 复现文件索引（本 PR 的 `review/` 目录）
| 脚本 | 内容 | 记录的输出 |
|---|---|---|
| `scripts/01_h2o_631g_vs_fci.py h2o` | H₂O/6-31G 对称拉伸，对比 FCI 与 CCSD(T) | `results/01_h2o_631g_vs_fci.jsonl` |
| `scripts/02_timing_vs_ccsdt.py {h2o,c2h4} {pcfmt,cc}` | H₂O、C₂H₄ / cc-pVDZ 的耗时与内存 | `results/02_timing_vs_ccsdt.jsonl` |
| `scripts/03_hchain_ring_vs_fci.py chain 10 sto-3g 0.8,1.0,…` 等 | H₁₀ 链、H₈ 环、H₆ 链，对比 FCI | `results/03_hchain_ring_vs_fci.jsonl` |
| `scripts/04_h6_subfci_verify.py` | H₆/6-31G 低于 FCI 的复核（4 个 FCI 根 + ⟨S²⟩） | `results/04_h6_subfci_verify.jsonl` |
| `scripts/05_hchain_scaling_vs_ccsdt.py` | H₄–H₁₄ 链 / cc-pVDZ，与 CCSD(T) 的耗时标度对比 | `results/05_hchain_scaling_vs_ccsdt.jsonl` |

运行方式：先 `pip install numpy scipy pyscf pybind11 pytest`，再在 `pcfmt_pkg/` 下执行 `PCFMT_REQUIRE_CPP=1 PCFMT_ENABLE_CUDA=OFF pip install --no-build-isolation -e .`，然后用 `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 python review/scripts/<脚本>` 运行。脚本 03 的完整参数见上表；04 和 05 不需要参数。
