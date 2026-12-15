# Floating-point search and reconstruction

Run from a **scratch copy** of the repository, with the NumPy and SciPy versions in the root README. `verify.py` intentionally rejects extra files. Search is optional; no search executable or compiled extension is loaded by the proof scripts.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
mkdir -p out
python3 -B src/export_pair.py out/reconstructed
cmp submission/bb84.json out/reconstructed/bb84.json
cmp submission/2pauli.json out/reconstructed/2pauli.json
```

The final `seeds/*-64.npy` are flattened Y-basis checkpoints. `export_pair.py` applies the conjugate Dicke rotation and the final rational noise choices. Matrix multiplication can round differently across libraries. The distributed JSON, not a regenerated neighbor, is the checked state.

## Search path

`search.py` builds a sparse channel map by the normalized symmetric embedding and convolves with determinant powers. Entropy log matrices give the adjoint derivative. Multistart L-BFGS used cosine/sine packets, then `refine.py` tested BFGS restarts with full, half and mirrored support. `modular.py` restricts the row residues, splits the matrices again by residue, and advances noise by a local slope estimate. Example invocations, not a deterministic transcript:

```sh
python3 -B src/search.py bb84 40 1:0.5 0.117,0.119 100
python3 -B src/refine.py 2pauli src/seeds/2pauli-64.npy half 0.122
python3 -B src/modular.py bb84 64 3 0 1 0.123559 src/seeds/bb84-64.npy 2
```

`step.c` accelerates the real polynomial recurrence. `push.py` includes period/rank tests and continuation from the supplied intermediate 160-use checkpoints through 600 uses. `large.py` scales the determinant and symmetric powers by $\alpha\beta$ and $\alpha$ respectively, moving the compensating factors into the sector weight. `sweep.py` starts from the 600-use checkpoints, including a shift by three and increased support at 1200. `transfer.py` starts from that shifted BB84 result on both channels. `limit.py` only estimates roots. The rank-two searches free every allowed coefficient after initialization; the shift does not impose a hard exclusion at low weights.

```sh
cc -O3 -fPIC -shared src/step.c -o src/step.so
export WORKERS=1
python3 -B src/push.py
python3 -B src/sweep.py
python3 -B src/transfer.py
python3 -B src/limit.py
```

The sweeps can take hours and require substantial memory. They use selected sectors, output cutoffs, sparse pruning, an eigenvalue floor for gradients and (in the large search) stride-five optimization followed by stride-one evaluation in the selected window. None of these are proof tolerances. Restarts deliberately use archived checkpoints rather than assuming a previous run regenerated identical bits. The portable sources replace machine-specific launch settings and checkpoint paths, and compute the rotation directly by binomial expansion.
