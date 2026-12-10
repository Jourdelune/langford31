# langford8 — odd-gap shift (about 2x langford6 at n=31, n=32 support)

`langford8.cu` is derived from `langford6.cu`. `langford6.cu` itself is untouched, so the published
n=31 computation stays reproducible bit for bit.

**Partial sums are not compatible.** langford8 slices sum to the same total, but each slice differs
from the langford6 slice. PART lines are tagged `PART=L8:` and `--merge` only accepts that tag.

## The idea
Godfrey: 2L = 2^{-2n} Σ_x Πx · Π_i A_i(x). Replacing a factor A_i by A_i + c changes nothing: the
constant has degree 0, so a term that uses it can never cover all 2n positions.

- Every **odd** gap is shifted by 1. All factors are then even, so the odd factors can vanish too
  (langford6 only skips points where an even gap vanishes).
- The shift breaks the single-row negations. Pairing e with ¬e restores the orbit sums:

      U(o,e) = ½[T'(o,e) + T'(o,¬e)] = sign · 2^{N-1} · Π(E/2) · [Π(b+1) + Π(b)],   b = (B-1)/2

  Domain, reflection predicate, diagonal kernel and weights are those of langford6.
- A point is skipped when an even gap is 0, or when both Π(b+1) and Π(b) contain a zero factor.
  At n=31 this removes about two thirds of the points langford6 had to evaluate.
- A sign per gap for the shift was tried by Monte Carlo (`l8_surv2.c`): no gain, the gaps behave
  independently.

## Implementation
- Odd gaps are tested with per-block bitmaps over e_lo, indexed by the thread's partial sum.
  Cross terms that only involve the word index are corrected per word. All odd gaps are tested
  at n=31 and n=32.
- The Q table and the even-gap bitmaps depend only on vhi: `tab_kernel` builds them once per vhi,
  the blocks load them.
- The scan reads a whole 128-point row with one LDS.128. Survivors are queued in one pass per vhi
  (warp prefix sum) for N ≥ 31, by rounds of two per lane otherwise.
- The product is evaluated on halves; fast path 64×64 → 160 bits, 96-bit slow path otherwise.
- nvcc does not always fold `constexpr` functions containing loops, even with constant arguments.
  The per-gap constants are therefore kept in one `constexpr` object (`L8Tab`); without it the
  kernel was 3.8x slower.
- n=32: with 16 odd gaps the 16 SWAR bytes are full, so the sign is taken as `popc(o ^ e) & 1` in
  the drain (`-DL8_SIGNPOPC` forces this path for every n).

## Build
    nvcc -O3 -arch=native -std=c++17 -o langford8 langford8.cu
    g++ -O2 -std=c++17 -pthread -o l8_ref l8_ref.cpp

Options are those of langford6, plus `--raw B0 NB` (with `--from/--count`): one launch over blocks
[B0, B0+NB), printed as `RAW=`, to compare with `l8_ref N V0 VC B0 NB`.
`-DL8_SLOW` forces the 96-bit product path.

## Measurements (RTX 5000 Ada, sm_89, CUDA 12.8)
| run | langford6 | langford8 |
|---|---|---|
| n=31, vhi 2387857+716 (slice 4000 of 8192) | 128.4 s | 61.4 s (2.09x) |
| n=31 `--bench 48` | 0.1312 s/vhi | 0.0658 s/vhi |
| n=24 full | 99 s | 64 s |
| n=27 full | — | 2803 s |

The card runs at its 250 W cap in both cases, so the gain is a gain in work per joule.
n=32 has not been timed on an idle GPU; the estimate is about 4x n=31.

## Verification
| check | result |
|---|---|
| shift identity by brute force (`l8_shift_check.c`), n = 3, 4, 7, 8, 11 | exact |
| 4ΣU over the pinned domain (`l8_check_u.c`), n = 3..12 | exact |
| n = 20, 23, 24, 27 full | L(2,n) correct (L(2,27) = 111683611098764903232) |
| n=31 `--raw` vs `l8_ref` | equal |
| n=32 `--raw` vs `l8_ref`: 7 targeted samples (first and last blocks, u ≥ 2^30, vhi ≥ 2^23, vhi = Fvhi boundaries), fast and slow path; 16 random samples | all equal |
| n=32 `--diag` vs `l8_ref 32 diag` (all 2^31 fixed points) | equal |
| `-DL8_SIGNPOPC`: n = 20, 23, 24 full; n=31 PART at 5 vhi ranges vs the default build | correct / identical |

n=32 has not been run in full: its support rests on the sampled agreement with the CPU reference
and on the forced-path runs at smaller n.

## Files
| file | purpose |
|---|---|
| `langford8.cu` | the program |
| `l8_ref.cpp` | independent CPU reference (±1 arrays, 64-bit rows) for `--raw` and `--diag` |
| `l8_shift_check.c`, `l8_check_u.c` | brute-force checks of the identity and of U |
| `l8_surv.c`, `l8_surv2.c` | Monte Carlo survival rates |
