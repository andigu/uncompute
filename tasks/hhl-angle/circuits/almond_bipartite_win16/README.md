# almond_bipartite_win16 — bipartite GF(2) phase repair and 16-bit windowed Horner evaluator

This folder holds the `almond_bipartite_win16` circuit for the `hhl-angle` task.
Its certified cost is **1,060 Toffolis** and **112 peak qubits**, a **TQ-cost of 118,720**
with **10,532 Cliffords** — reducing TQ-cost by **23.4%**, Toffolis by **21.4%**, peak
qubits by **3**, and Cliffords by **5.36×** relative to `discovered` (1,348 × 115 = 155,020,
56,419 Cliffords).

```text
g₂, sh, g₁+2¹², g₀ ← common_ones_qrom(X[8:21])              ▷ lookup     (351 T, 112 Q)
k ← k + g₀; measure & recycle g₀ (26 wires)                  ▷ c0add      (44 T,  112 Q)
dx ← X[3:18] <<< sh                                          ▷ rotate     (41 T,   78 Q)
v ← (g₁ << 2) + 2¹⁴ − quad_booth(g₂, dx) in WIN16 (vq[:16])  ▷ vcompute   (86 T,  105 Q)
v ← v − 2¹⁴ (4-wire bias fold on vq[14..17])                 ▷ bias_sub   (2 T,    81 Q)
k ← k − product_booth(X[1:15], v) mod 2³³                    ▷ product    (364 T, 112 Q)
v ← v + 2¹⁴                                                  ▷ bias_add   (2 T,    81 Q)
restore vq via quad_booth mirror                             ▷ vuncompute (86 T,  105 Q)
unrotate dx; HMR (g₁, sh, g₂) -> 50 measured bits            ▷ unrotate   (41 T,   78 Q)
bipartite 6×7 GF(2) tensor-core CZ/Z phase repair            ▷ fixup      (43 T,   97 Q)
```

| Phase | Toffoli | Clifford | Peak qubits | Role in pipeline |
|---|---:|---:|---:|---|
| `init` | 0 | 0 | 54 | Declared IO: $X$ (21), accumulator $k$ (33) |
| `lookup` | 351 | 6,126 | 112 | Common-ones factored 353-leaf QROM (`W_PL = 50` output bits) |
| `c0add` | 44 | 192 | 112 | Add 26-bit intercept $g_0$ into `k[6:32]` and X-measure $g_0$ early |
| `rotate` | 41 | 82 | 78 | Conditional left-rotate of $X[3..17]$ into normalized `dx` word |
| `vcompute` | 86 | 540 | 105 | 3-row Radix-4 Booth slope curvature subtracted inside 16-bit `tgtv` |
| `bias_sub` | 2 | 5 | 81 | Decrement `vq[14..17]` by `2^14` so $v \ge 0$ without carry compensation |
| `product` | 364 | 1,899 | 112 | 7-row signed Radix-4 Booth polynomial product into $k$ |
| `bias_add` | 2 | 5 | 81 | Restore `+2^14` bias on `vq[14..17]` before `vuncompute` |
| `vuncompute` | 86 | 542 | 105 | Reverse 3-row Radix-4 Booth slope update and free 2 `guard` bits |
| `unrotate` | 41 | 130 | 78 | Unrotate `dx` and HMR-measure `wslope`, `shift`, `g2` (`24` wires) |
| `fixup` | 43 | 1,011 | 97 | Bipartite `6 × 7` GF(2) bilinear phase repair over all `50` HMR bits |
| **Total** | **1,060** | **10,532** | **112** | **TQ-cost = 118,720** |

---

## 1. Bipartite `6 × 7` GF(2) Tensor-Core Phase Fixup (`fixup` 43 T, `1,011` Cliffords)

Every leaf in the 353-leaf dyadic partition ([constants.json](constants.json)) has width
at least $2^8$, so the 50-bit QROM payload (`g2`: 5, `shift`: 3, `wslope`: 16, `intercept`: 26)
depends exclusively on the **13 upper address bits** `X[8..20]`.
Rather than uncomputing the lookup with an unfactored unary tree or synthesizing general
high-degree Reed–Muller monomials over all 13 bits:
1. Partition the 13 address bits into two small disjoint groups:
   `BITS_A = [8, 9, 14, 15, 16, 17]` (**6 bits**) and
   `BITS_B = [10, 11, 12, 13, 18, 19, 20]` (**7 bits**).
2. Each of the `50` X-basis measurement outcomes $p \in \{0,\dots,49\}$ defines a $64 \times 128$
   binary matrix $M_p \in \mathbb{F}_2^{64 \times 128}$.
3. Extracting compact $\mathbb{F}_2$ row/column spanning bases via `_gf2_basis_and_synth`
   synthesizes a 24-dimensional basis on `BITS_A` using **`17` temporary ANDs** and a
   34-dimensional basis on `BITS_B` using **`26` temporary ANDs** (`43` Toffolis total).
4. Rewriting all 50 matrices $M_p = U_A C_p U_B^{\top}$ repairs all 50 HMR syndromes
   simultaneously using classically bit-conditioned `neg`, `Z`, and bipartite `CZ` gates
   across the two tiny bases before releasing them cleanly.

---

## 2. Subtree Common-Ones QROM & Adaptive Leaf Fanout (`lookup` 351 T, `6,126` Cliffords)

The 353 dyadic leaves are stored in a binary unary-iteration tree where every internal node
hoists `node.common = left.common & right.common`:
- Any bit shared across an entire subtree is emitted **once** at the highest valid ancestor
  (`diff = my_c ^ inherited`), stripping redundant CNOT fanouts out of deeper leaves and
  reducing total circuit Cliffords by **5.36×** (`56,419` down to `10,532`).
- At `(Leaf, Leaf)` parents (`walk_opt`), when allocating the remaining unallocated payload
  wires exceeds `PCAP = 112`, the walker automatically falls back to shared target-CNOT
  fanout with a single `CCX` flip between siblings — holding `lookup` to `351 = 353 - 2`
  Toffolis at `112` peak qubits.

---

## 3. `c0add`-Before-`rotate` Peak-Qubit Scheduling (`rotate` 78 Q, global peak `112 Q`)

Immediately after `lookup`, `c0add` (`44 T`) adds the 26-bit intercept `c0q` (`g0 >> 6`)
into `k[6:32]` and X-measures + recycles all 26 `intercept` qubits (`c0q`) right away.
Releasing those 26 wires before `rotate` keeps `rotate` at just `78` live qubits,
allowing the rest of the Horner pipeline (`vcompute`, `product`, `vuncompute`) to execute
under a hard **112-qubit** ceiling.

---

## 4. `GUARD = 2` 16-Bit Curvature Window (`WIN16`) & `4`-Toffoli Slope-Bias Fold

Fitting the 353-leaf table under `WIN_MODE = "all_w16"` (`GUARD = 2`, `QCAP = 14`,
`G1W = 16`, `VW = 18`, `RPROD = 9`, `RQ = 6`, `TAU = 3`, `J0 = 2`, `B4 = [5, 5, 5, 6, 6, 6, 7]`):
- QROM stores biased slope `g1 + 2^12` in `wslope`, seeding `vq = [guards, wsl]` at
  `(g1 << 2) + 2^14`.
- All 3 quadratic Radix-4 Booth rows (`VORD = [2, 1, 0]`) stay strictly confined to the
  conjugated 16-bit target slice `tgtv = vq[:16]` (`WIN16`) with zero borrow wraps
  on every prefix and every $X \in [2^{16}, 2^{21}-1]$.
- **`bias_sub` / `bias_add` (`2 T + 2 T`):** Before `product`, subtracting `1` from the
  4 high bits `vq[14..17]` removes the `+2^14` offset cleanly in 2 Toffolis, leaving
  $v \ge 0$ directly so signed 7-row Booth `product` (`364 T`) needs **zero** separate
  carry-compensation stage (`comp = 0 T`). After `product`, `bias_add` (`2 T`) restores
  the offset before `vuncompute`.

---

## 5. Symmetric `1.5`-T/Column Chained Booth & Known-Bit Entry (`vcompute` `86 T`, `product` `364 T`)

Inside both `vcompute`/`vuncompute` (`3` curvature rows) and `product` (`7` Horner rows),
adjacent Radix-4 Booth pairs use `_chained_booth_opt` (~`1.5` Toffolis/column), row `s = 2`
uses `_add_bit0_known1`, and `product` keeps `m2` live when ancilla slack inside `PCAP = 112`
allows (`keep_m2`), trimming recomputation Toffolis inside the 112-qubit budget.

---

## Verification

1. **Standard graded certification (`tools/certify.py` / `tools/eval.py`):**
   - `Toffoli = 1,060`, `peak_qubits = 112`, `tq_cost = 118,720`, `clifford = 10,532`.
   - `h_ops = 5fc268579a9a5e0deae3ce88b5cf9a937dae24bb665df7cb607488db847d539d`.
   - `8,731` seeded grader shots, `0` failures.
2. **Standalone exhaustive + carry-boundary suite ([checks.py](checks.py)):**
   - **Algebraic proof (`2,031,616` inputs):** Verifies exact dyadic coverage over all
     $X \in [2^{16}, 2^{21}-1]$, the per-prefix `WIN16` window bound, $v \ge 0$ after `bias_sub`,
     and worst-case error `429 <= 429 ULP`.
   - **Exhaustive op-stream replay (`12,189,696` shots):** Executes [circuit.ops.xz](circuit.ops.xz)
     across all `2,031,616` inputs under mixed $k$, wrap-around $k = 2^{33}-1$, and all four
     accumulator carry boundaries (`0`, `2^30`, `2^31`, and `2^32`, cf. `#1`) with `0` wrong-output,
     `0` wrong-sign, and `0` dirty-qubit errors.
