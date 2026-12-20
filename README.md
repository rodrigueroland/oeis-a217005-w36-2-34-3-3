# Exact Mixed van der Waerden Number `W(36; 2^34, 3, 3) = 77` (OEIS A217005)

**Author:** Rodrigue ROLAND ([ORCID 0009-0007-1319-7083](https://orcid.org/0009-0007-1319-7083))  
**Date:** December 20, 2026  

## Main Result

We establish the exact value of the 35th term (`j = 34`, 0-indexed) of [OEIS A217005](https://oeis.org/A217005), extending the published values `a(0)..a(33)` of Marek Ochocki (2026, Zenodo `10.5281/zenodo.20631841`):

$$a(34) = W(36; \underbrace{2, \dots, 2}_{34}, 3, 3) = 77.$$

- **Lower bound (`a(34) >= 77`):** Witnessed by the explicit coloring of `[1..76]` using 34 singleton (`0`) positions and two 3-AP-free colors (`1`, `2`):
  ```text
  2211221010020220011220101100012200010100000022000021221000110102202201102011
  ```
  Independently verified by both `verify_a217005_a34.py` (Python 3, zero dependencies) and `VdW_A217005_a34_ge_77.lean` (formal Lean 4.36.0 proof via `decide +kernel`).
- **Upper bound (`a(34) <= 77`):** Proved by exhaustive, zero-leaf-omitted 128-bit register-bitboard search on an NVIDIA GeForce RTX 3090 (`sm_86`, 82 SMs):
  - **Total nodes explored:** `66,816,754,887,523` (`45.93` effective bits)
  - **Wall-clock time:** `44,694.54 s` (`12 h 24 m 55 s`) at `~1.495 Gnodes/s`
  - **Calibration:** Exact agreement on published terms `a(0)..a(33)` (`a(0)=9`, `a(5)=24`, `a(10)=35`, `a(20)=54`, ..., `a(33)=75`).

## Repository Contents

| File | Description |
| :--- | :--- |
| `verify_a217005_a34.py` | Zero-dependency Python 3 verifier for the maximal `N = 76` witness |
| `VdW_A217005_a34_ge_77.lean` | Formal Lean 4 certificate (`decide +kernel`) proving `a(34) >= 77` |
| `a217005_128bit_gpu_prover.py` | Standalone 128-bit CUDA NVRTC exhaustive prover (calibration + exact UNSAT proof) |
| `certificate_a34_77.json` | Machine-readable certificate with witness and exhaustive search metrics |
| `SHA256SUMS.txt` | SHA-256 integrity hashes for all release files |

## Quick Verification

```bash
# 1. Verify the N = 76 lower-bound witness in Python (< 10 ms)
python3 verify_a217005_a34.py

# 2. Verify the formal Lean 4 lower-bound theorem (~ 1 s, Lean 4.36.0)
lean VdW_A217005_a34_ge_77.lean

# 3. Calibrate the 128-bit GPU prover on known terms j = 0, 5, 10, 20 (~ 3 s on RTX 3090)
python3 a217005_128bit_gpu_prover.py --calibrate-only

# 4. Reproduce the exact UNSAT proof for j = 34, N = 77 (~ 12.4 h on RTX 3090)
python3 a217005_128bit_gpu_prover.py --prove-j 34 --prove-n 77
```

## Method Summary

The 128-bit GPU prover (`a217005_128bit_gpu_prover.py`) enforces four mathematically sound reductions without omitting any valid coloring:
1. **O(1) 128-bit reversed-history 3-AP propagation** in GPU registers.
2. **Future-forced-singleton counting (`Hall-0`):** if `popcount(forb1 & forb2 & future_mask) > s_rem`, the branch is pruned immediately.
3. **Zero-singleton gap & tail bound:** when `needed == s_rem`, any remaining contiguous gap of length `>= W(2; 3, 3) = 9` forces a monochromatic 3-AP and is pruned.
4. **Known subvalue prefix/suffix pruning** using exact `a(0)..a(33)` together with `Z_2` color-swap symmetry breaking (`1` appears before `2`).

## Citation

```bibtex
@misc{roland2026a217005,
  author       = {Roland, Rodrigue},
  title        = {Exact Mixed van der Waerden Number W(36; 2^{34}, 3, 3) = 77 (OEIS A217005)},
  year         = {2026},
  month        = dec,
  publisher    = {Zenodo},
  note         = {ORCID: 0009-0007-1319-7083}
}
```
