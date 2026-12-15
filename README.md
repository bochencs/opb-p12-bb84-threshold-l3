# Positive coherent information for BB84 and two-Pauli noise

OpenPhysics-Bench **Problem 12** · `bb84-capacity-threshold-v2`

The official numerical checker certifies **A / L2, score 16.504383711755494** at 64 uses. Separately, finite-block interval proofs cross the BB84 0.130 line, and a fixed-profile limit proves positive capacity at **BB84 0.130925** and **two-Pauli 0.130570**. These are achievable noise points, not optimality claims.

In Pauli order $(I,X,Y,Z)$ the probabilities are $((1-q)^2,q(1-q),q^2,q(1-q))$ and $(1-2q,q,0,q)$ respectively. In particular, two-Pauli total error is **twice** the tabulated $q$. For a purification with reference $R$ and channel output $B$, $I_c=S(B)-S(RB)$ in bits. A positive value on $n$ uses gives $Q(\mathcal N_q)\ge I_c/n>0$. We make no two-Pauli monotonicity assumption.

## 1. Official numerical result

Only the two files in [`submission/`](submission/) enter this verdict. Both are the original checked bytes. The unmodified checker uses the built-in frozen ledger `59241df312c0`.

| Channel | Uses | Exact $q$ | Decimal $q$ | Certified $I_c$ interval (bits per block) |
|---|---:|---:|---:|---:|
| BB84 | 64 | 1206979/9768329 | ≈ 0.123560437 | [0.000000000000811, 0.000000000046485] |
| Two-Pauli | 64 | 1569/12800 | 0.122578125 | [0.000000000001195, 0.000000000047020] |

Exact score: **340624687817960655/20638437264115814** (16.504384 rounded). See [stdout](results/official_check_output.txt) and its [verbatim final JSON line](results/verdict.json). This is a successful checker replay, not a claim of publication, acceptance or a bot label.

The numerical route enforces $n\le64$ and $n\times\text{rows}\le128$. The separate general proof route is not subject to that mathematical cap; no Lean submission is made here. **Neither of the next two sections is checker output.**

## 2. Finite blocks beyond the numerical cap

Each entry is an exact decimal noise point, evaluated separately with `high_n/project.py` at 224 bits. $W$ retains output weights $0,\ldots,W-1$ in every Schur sector. The final `Ic` line of each [paired witness and log](high_n/finite/) includes spectral errors and omitted mass. A dash means no claim here.

| Uses | BB84 $q$ | $W$ | BB84 $10^{12}I_c$ | Two-Pauli $q$ | $W$ | Two-Pauli $10^{12}I_c$ |
|---:|---:|---:|---:|---:|---:|---:|
| 600 | 0.1295477 | 192 | > 8.46 | 0.1289707 | 192 | > 11.30 |
| 900 | 0.1301374 | 192 | > 55.24 | — | — | — |
| 1000 | — | — | — | 0.1293789 | 192 | > 281.68 |
| 1200 | 0.1301805 | 192 | > 202.31 | **0.1298827** | 224 | > 66.17 |
| 1500 | **0.1304872** | 208 | > 4.70 | — | — | — |

The bounds are rounded down from the printed midpoint minus radius, in units of $10^{-12}$ bits per block. All seven logs are verbatim full-sector replays with relative input paths. No partial progress line or early sector closure is used here. For example, the [1500-use run](high_n/finite/bb84-1500-0.1304872-wide.log) ends with $I_c=(5.8968222354225698079\pm1.19)\times10^{-12}$ bits. Its much coarser progress display alone would not resolve the sign.

BB84 already exceeds the benchmark's **0.130 L3 noise line** at 900 uses. That comparison does not upgrade the official L2 verdict. The two-Pauli L3 line is 0.135. These independently optimized states do not establish monotonicity in block length.

## 3. Fixed-profile theorem

Keep the two rows of each [limiting input](high_n/limit/) fixed at their original weights, padding with zeros. The [proof](high_n/ASYMPTOTICS.md) identifies the limit of **block** coherent information with that of a bosonic loss channel followed by a quantum-limited amplifier. Direct Arb evaluation at width 240 gives:

| Channel | Exact $q$ | Conservative lower bound on limiting $I_c$ (bits) | Replay |
|---|---:|---:|---|
| BB84 | 0.130925 | $>4.42\times10^{-12}$ | [log](high_n/limit/bb84-0.130925.log) |
| Two-Pauli | 0.130570 | $>3.97\times10^{-12}$ | [log](high_n/limit/2pauli-0.130570.log) |

Consequently $\sup\{q:Q(\mathcal N_q)>0\}$ is at least **0.130925** and **0.130570**, respectively. Each limit is strictly positive, so sufficiently large finite blocks work at that point. The theorem supplies neither an explicit first block nor a nonzero limiting rate per use. Noise values in the limiting **array filenames** identify search seeds, not finite-block claims. In particular `0.1299787` is not certified here as a 1200-use two-Pauli point.

## Construction and error control

The purification has two reference rows of nonuniform amplitudes on normalized Y-basis Dicke vectors. Row $i$ uses weights $k\equiv i\pmod3$, $i=0,1$. A shifted initialization and reoptimization improve on merely padding an earlier profile. At 64 uses we rotate back to Z and certify the actual rounded JSON, not an idealized comb. Higher-block arrays are exact dyadics divided by their common norm.

Schur–Weyl decomposition replaces the tensor power of a generating matrix $A$ by $\det(A)^s\operatorname{Sym}^{n-2s}(A)$. Equal sector traces cancel the multiplicity terms in the entropy difference. The residue rule splits the resulting joint and marginal matrices further. Floating eigenvectors are proposals only: interval Gram and off-diagonal residuals bound the spectrum, and the entropy calculation includes a continuity allowance even near zero. The trace defect bounds discarded weight, not a fitted tail. For the limit, output pinching bounds the missing contribution by $\delta(1-\ln\delta+\ln 2)$ nats, independently of output dimension. See [derivation and error budget](high_n/ASYMPTOTICS.md).

## Reproduction

**Integrity** (standard library, Python 3.10+). Run in a clean checkout. The manifest covers all release files except itself; Git administration is outside the release. Additional files, including caches, fail the inventory check. This audit checks data and logs, not the spectral proof.

```sh
python3 -B verify.py
python3 -BO verify.py
python3 -BOO verify.py
```

**Official route** (Linux). Use the original Problem 12 package, not an edited checker. The gated benchmark is not redistributed. Set `TASK` to the task directory containing `tests/check.py`. The replay used the built-in ledger, no private override. The supervisor calls Linux `prctl`.

```sh
echo "add9e502cd6e5275a4217d92f5c0eceddae4f47e541257f08c9049b2ecc2f085  $TASK/tests/check.py" | sha256sum -c -
python3 -B "$TASK/tests/check.py" submission
```

**Standalone proofs** (from the repository root). Use Python 3.12 with an environment outside the checkout. Assertions are required by the numerical verifiers; they reject optimization flags. Search additionally uses SciPy; it is not a proof dependency.

```sh
envdir=$(mktemp -d)
python3.12 -m venv "$envdir"
. "$envdir/bin/activate"
python -m pip install numpy==1.26.4 python-flint==0.9.0
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
cd high_n
LIMIT_WIDTH=240 python -B limit_proof.py bb84 0.130925 limit/bb84-1500-0.1304872.npy
LIMIT_WIDTH=240 python -B limit_proof.py 2pauli 0.130570 limit/2pauli-1200-0.1299787.npy
CUTOFF=192 python -B project.py bb84 0.1295477 finite/bb84-600-0.1295477-wide.npy 3 2
CUTOFF=192 python -B project.py 2pauli 0.1289707 finite/2pauli-600-0.1289707-wide.npy 3 2
```

For the larger runs, continue in `high_n/`. The last arguments are period and worker count. Check the input SHA-256 and the **final** `positive True`, not elapsed times or identical last digits: LAPACK proposals can change interval widths.

```sh
CUTOFF=192 python -B project.py bb84 0.1301374 finite/bb84-900-0.1301374-wide.npy 3 1
CUTOFF=192 python -B project.py 2pauli 0.1293789 finite/2pauli-1000-0.1293789-wide.npy 3 1
CUTOFF=192 python -B project.py bb84 0.1301805 finite/bb84-1200-0.1301805-wide.npy 3 1
CUTOFF=224 python -B project.py 2pauli 0.1298827 finite/2pauli-1200-0.1298827-wide.npy 3 1
CUTOFF=208 python -B project.py bb84 0.1304872 finite/bb84-1500-0.1304872-wide.npy 3 1
```

## Provenance and compute

This is a **community improvement**, not a blind benchmark run or a claim of first discovery of the code family. The initial request supplied prior thresholds, block sizes and the suggestion to use rank-two permutation symmetry and Schur blocks. The session records show a three-weight pattern emerging in the independent optimization. No earlier submission's amplitudes or solver were used as seeds. The literature actions and post-cutoff comparisons are disclosed in the [trajectory guide](trace/README.md) and [timestamped excerpts](trace/solver_trace.jsonl). Earlier issue bodies were checked during packaging. This work should not be scored as an isolated run under the original no-community-access protocol.

- [Physics Commons #629](https://github.com/OpenRSI-Foundation/physics-commons/issues/629), accepted via checker: 0.122900 / 0.121430 at 64, score 16.161951 rounded. Our official pair improves both.
- [Physics Commons #532](https://github.com/OpenRSI-Foundation/physics-commons/issues/532), accepted via written review: 0.12582 / 0.12520 at 180, also rank-two mod-3 Y-Dicke combs. Our **official pair is lower**; both 600-use results exceed these points.

The original CPU-only campaign used up to 20 logical CPUs, Python 3.10, NumPy 1.26.4, SciPy 1.13.1, a C recurrence and python-flint 0.9.0. Search and certification overlapped; jobs continued after the recorded sessions. No aggregate CPU-hour or cost estimate is claimed. The official replay reports 47.707 and 38.774 seconds by channel. The separate Python 3.12 replays used NumPy 1.26.4 and python-flint 0.9.0; the two 600-use runs took about five minutes each concurrently. Large proofs are CPU- and memory-intensive. [Search and reconstruction](src/README.md) are optional; install `scipy==1.13.1` for the original optimizer environment.

AI models and settings: GPT-6 series (xhigh)

## References

The search sessions recorded actions on [Agarwal et al., arXiv:2605.09138v2](https://arxiv.org/abs/2605.09138v2) and [Huang et al., arXiv:2610.24944v1](https://arxiv.org/abs/2610.24944v1). The checker freezes the latter's 40-use comparison points at 0.1198803 / 0.1193415. Further background, not sources of our arrays:

1. G. Smith and J. A. Smolin, [Degenerate Quantum Codes for Pauli Channels](https://doi.org/10.1103/PhysRevLett.98.030501), *Phys. Rev. Lett.* **98**, 030501 (2007).
2. J. Fern and K. B. Whaley, [Lower bounds on the nonzero capacity of Pauli channels](https://doi.org/10.1103/PhysRevA.78.062335), *Phys. Rev. A* **78**, 062335 (2008).
3. F. Leditzky, D. Leung and G. Smith, [Dephrasure Channel and Superadditivity of Coherent Information](https://doi.org/10.1103/PhysRevLett.121.160501), *Phys. Rev. Lett.* **121**, 160501 (2018).
4. J. Bausch and F. Leditzky, [Error Thresholds for Arbitrary Pauli Noise](https://doi.org/10.1137/20M1337375), *SIAM J. Comput.* **50**, 1410–1460 (2021), [arXiv:1910.00471](https://arxiv.org/abs/1910.00471).
5. V. Siddhu, [Entropic singularities give rise to quantum transmission](https://doi.org/10.1038/s41467-021-25954-0), *Nature Communications* **12**, 5750 (2021).
