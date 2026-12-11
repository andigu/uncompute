# almond_anf_booth — diagonal-folded ANF squarer and centered Booth interpolator

This folder holds the `almond_anf_booth` circuit for the `coulomb-potential` task.
Its certified cost is **980 Toffolis** and **138 peak qubits**, a **TQ-cost of 135,240**
with **6,133 Cliffords** — reducing TQ-cost by **16.5%**, Toffolis by **14.0%**, peak
qubits by **4**, and Cliffords by **15.4%** relative to `discovered` (1,140 × 142 = 161,880,
7,253 Cliffords).

```text
d ← rᵢ − rⱼ (signed periodic diff + SGN[0] birth)              ▷ diffs       (15 T,  81 Q)
n₂ ← d[x]² + d[y]² + d[z]²  (diagonal-folded + 3-group add)    ▷ squarer     (230 T, 134 Q)
e ← ⌊log₂ n₂⌋; m ← n₂ · 2^min(17 − e, 15)                      ▷ normalize   (61 T, 100 Q)
s, g₀ ← SelectSwap_borrow_pair(parity(e), m[16:11]) + 6b HMR   ▷ qrom        (93 T, 138 Q)
p ← centered_3row_booth(s, m[10:5]); v ← g₀ − p                ▷ mulsub      (74 T, 138 Q)
v ← corrected value if n₂ ∈ {1, 2, 3}                          ▷ patch       (2 T,  132 Q)
w ← round(v · 2^(6 − ⌊e/2⌋))  (KnownOneCSWAP + early recycle)  ▷ shift       (60 T, 138 Q)
k ← k + w mod 2²⁵                                              ▷ accumulate  (48 T, 138 Q)
reverse rescaling                                              ▷ un-shift    (52 T, 138 Q)
reverse exceptional-input correction                           ▷ un-patch    (2 T,  132 Q)
restore s, g₀ and uncompute Booth rows + p                     ▷ un-mulsub   (63 T, 138 Q)
measure (g₀, s) in X basis; 4+3 ANF phase repair               ▷ un-qrom     (15 T, 121 Q)
reverse normalization of m into n₂                             ▷ un-normalize(58 T, 100 Q)
mirror axes 1–2; HMR n₂[2..15] + 4+4 ANF_DX2 phase repair      ▷ un-squarer  (193 T, 133 Q)
release axis-0 sign carry via radd_release_top_carry           ▷ un-diffs    (14 T,  81 Q)
```

| Phase | Toffoli | Clifford | Peak qubits | Role in pipeline |
|---|---:|---:|---:|---|
| `init` | 0 | 0 | 73 | Declared IO: $r_i$ (24), $r_j$ (24), accumulator $k$ (25) |
| `diffs` | 15 | 110 | 81 | Axis-0 in-place periodic difference + sign bit `SGN[0]` |
| `squarer` | 230 | 1,500 | 134 | Axis-0 diagonal-folded squarer + axes 1 & 2 diffs and 3-group sum |
| `normalize` | 61 | 126 | 100 | Top-2-bit mutex leading-one detector + shift flags `ereg[3..0]` |
| `qrom` | 93 | 1,525 | 138 | Borrow-pair 64-entry unary walk + 6-bit ANF repair on 11 scratch wires |
| `mulsub` | 74 | 298 | 138 | Centered 3-row Radix-4 Booth product + signed subtraction from $g_0$ |
| `patch` | 2 | 28 | 132 | Exact correction on $n_2 \in \{1, 2, 3\}$ |
| `shift` | 60 | 112 | 138 | Conditional rescaling with `KnownOneCSWAP` and early `sreg[0]` recycle |
| `accumulate` | 48 | 97 | 138 | 25-bit mixed Cuccaro/And-cascade addition into $k$ |
| `un-shift` | 52 | 135 | 138 | Exact mirror of rescaling |
| `un-patch` | 2 | 28 | 132 | Exact mirror of small-$n_2$ patch |
| `un-mulsub` | 63 | 316 | 138 | Reverse signed add + `booth_columns_release` teardown |
| `un-qrom` | 15 | 196 | 121 | X-basis measurement of $(g_0, s)$ + `4+3` Reed–Muller phase repair |
| `un-normalize` | 58 | 136 | 100 | Exact mirror of normalization |
| `un-squarer` | 193 | 1,413 | 133 | Mirror axes 1–2 + HMR `n2b[2..15]` + `4+4` `ANF_DX2` phase fixup |
| `un-diffs` | 14 | 113 | 81 | `radd_release_top_carry` uncomputation of axis-0 difference |
| **Total** | **980** | **6,133** | **138** | **TQ-cost = 135,240** |

---

## 1. Direct Sign-Carry Differences (`diffs` 15 T, `un-diffs` 14 T)

Because `n_2` depends only on $\lvert r_{i,\text{ax}} - r_{j,\text{ax}}\rvert$,
each 8-bit coordinate difference subtracts $r_i$ in-place by bitwise-complementing
$r_i$, adding $r_j$ with `keep_top_carry=True` to birth the axis sign bit `SGN[ax]`
directly, complementing $r_i$ again, CNOTing `SGN[ax]` across $r_i$, and adding
`SGN[ax]` back into $r_i$. In `un-diffs`, the explicit `radd_release_top_carry` helper
uncomputes the 8-bit addition and releases `SGN[0]` cleanly, while axes 1 and 2 are
deferred into `squarer`/`un-squarer` to balance peak register liveness.

---

## 2. All-7 Diagonal-Folded Squarer & Axis-0 `4+4` `ANF_DX2` HMR Demolition (`squarer` 230 T, `un-squarer` 193 T)

For an 8-bit unsigned operand $d \in \{0,\dots,255\}$, boolean idempotence $d_k^2 = d_k$
folds all 7 higher diagonal terms ($k=1\dots 7$) directly into cross-product columns
at bit weights $2k$:
- **Axis 0:** Cross products $d_i d_j$ ($i < j$) are materialized once, adjacent pairs
  $d_{k-1} d_k$ for $k \in \{2,\dots,6\}$ are XOR-folded in-place onto `D0[k]`, bit 14
  is formed directly as $q_{14} = d_7 \oplus d_6 d_7$, a short Wallace tree reduces columns
  5–13, and `n2b[2..15]` is populated directly in-place without uncomputing the partial
  products via a mirror walk of Axis 0.
- **Axes 1 and 2 (`emit_3group_ax`):** Partition each axis square into three disjoint
  bit-weight groups so addition into `n2b` needs only compact Toffoli compression,
  releasing intermediate ancillas cleanly before returning.
- **Measurement-based Axis-0 teardown (`un-squarer`):** Instead of running the
  Axis-0 squarer backward, `un-squarer` mirrors only axes 1–2 (`_MSQ_AX12`), leaving
  `n2b[2..15]` holding $\lfloor d_{x}^2 / 4 \rfloor$. Those 14 wires are measured in the
  X basis (`hmr`) and recycled; the resulting bit-conditioned phase sign depends purely
  on `D0[0..7]`. Computing the Walsh–Hadamard / Algebraic Normal Form (`ANF_DX2`) of
  $\lfloor d_x^2 / 4 \rfloor$ and splitting the 8 bits into two 4-bit monomial banks
  (`D0[0..3]` and `D0[4..7]`, constructed by `mkb` in 11 + 11 = 22 temporary ANDs)
  repairs all 14 measurement syndromes simultaneously with classically controlled `CZ`/`Z`
  gates before running `_undiff_ax(0)` on an unentangled difference word.

---

## 3. Top-2-Bit Mutex Binary Normalization (`normalize` 61 T, `un-normalize` 58 T)

Since $0 < n_2 \le 3 \cdot 255^2 = 195{,}075 < 2^{17} + 2^{16} = 196{,}608$, bits `n2b[17]`
and `n2b[16]` can never simultaneously equal `1`. `normalize` exploits this top-2-bit
mutual exclusion (`b.cx(n2b[17], n2b[16])`) inside the coarse shift detectors and births
the 4 exponential shift flags `ereg[3..0]` directly as ladder terminals before applying
8-, 4-, 2-, and 1-bit `CSWAP` stages.

---

## 4. Borrow-Pair `SelectSwap` + HMR QROM (`qrom` 93 T, `un-qrom` 15 T)

The fitted 128-entry line table ($A = 6$ mantissa bits + $e \bmod 2$, outputting an 18-bit
odd intercept encoded as 16 payload bits `sreg_init` above implicit LSB `1` and `HBIT = 2^17`,
plus a 7-bit slope `slope`) is compressed to a **64-leaf unary walk** over the upper 6
address bits with a shared 11-qubit temporary register `tmp_lo` (`K_TMP = 11`):
- On **58 of the 64** `(even, odd)` address pairs, the optimizer finds a shared pair
  whose low 9 intercept-difference bits (`diff_9`), single 4-bit high-block carry (`bg`,
  into `sreg_init[10:14]`), and 1-bit slope step (`ds`, `s0 - s1 in {0, 1}`, into
  `slope[0:4]`) are loaded into `tmp_lo` and conditionally added via the LSB address bit
  `addr_bits[6]`. Only 6 pairs (`IS_CH6`) fall back to direct conditionally toggled XORs.
- Immediately after applying the pair difference, `tmp_lo` is demolished in the X basis
  (`hmr`) and repaired via a 6-bit `3+3` ANF table before `mulsub` begins, keeping the
  global qubit peak capped at **138 qubits**.
- In `un-qrom`, both `sreg_init` (16 qubits) and `slope` (7 qubits) are measured in the
  X basis (`hmr`) and repaired in **15 Toffolis** via a `4+3` Reed–Muller split over the
  7 address wires.

---

## 5. Centered 3-Row Radix-4 Booth Interpolation (`mulsub` 74 T, `un-mulsub` 63 T)

Rather than multiplying the 7-bit slope $s$ by a 6-bit unsigned remainder $r \in \{0,\dots,63\}$
over 6 shift-and-add rows, the remainder is centered ($r_s = r - 32$, complementing `rem[5]`)
and Radix-4 Booth recoded into **3 signed digit rows** (`d2, d1, d0`):
- **Row 2 (`t = 2`):** Directly initializes the 9-bit signed product `prod` using
  `_chained_booth_opt` without an initial zero-initialized adder forward, and tears
  down via the `booth_columns_release` gadget backward.
- **Rows 1 & 0:** Generate signed Radix-4 booth multiples via symmetric `1.5`-Toffoli/column
  `_chained_booth_opt` (sharing adjacent carry parity across columns) and accumulate
  into `prod` using adaptive ancilla-budget ripple/Maj-Uma addition (`_add_opt`),
  followed by signed subtraction of `prod` from `T_sub = sreg_init[1:]` and appending
  a fixed leading `1` wire (`widen_msb`) before the `n2 ∈ {1, 2, 3}` `patch` (`2 + 2 T`).

---

## 6. `KnownOneCSWAP` Rescaling & Early Wire Recycling (`shift` 60 T, `accumulate` 48 T, `un-shift` 52 T)

To keep peak live qubits at **138** while accumulating the 25-bit result into `k`:
- Because the unshifted intercept always has odd LSB (`1`), `shift` allocates `sreg[0]`
  using a known-`1` controlled gate from `ereg[1]` and `sreg[1]` instead of an extra
  CSWAP wire.
- In the 4-bit conditional shift (`ereg[3]`), the `p % 4 == 0` lane runs first and
  immediately uncomputes/recycles `sreg[0]` before emitting the upper extended shift wires
  (`shift_ext`), leaving exact headroom for the 25-bit mixed Toffoli/Cuccaro `accumulate`
  stage at **138 peak qubits**.

---

## Verification

1. **Standard graded certification (`tools/certify.py` / `tools/eval.py`):**
   - `Toffoli = 980`, `peak_qubits = 138`, `tq_cost = 135,240`, `clifford = 6,133`.
   - `h_ops = 6286251ae89ec834f2c043ad3e351b704bdf1ab84ceeb26b7a6aafc597aff5f1`.
   - `9,018` seeded grader shots, `0` failures.
2. **Standalone exhaustive + carry-boundary suite ([checks.py](checks.py)):**
   Executes sibling [circuit.ops.xz](circuit.ops.xz) across **18,173,585 shots** (`0` wrong-output,
   `0` wrong-sign, `0` dirty qubits):
   - All `139,637 × 2 = 279,274` signed achievable squared-distance representatives tested at
     `k = 0`, wrap-around `k = 2^25 - 1`, and accumulator carry boundaries near `0`, `2^23`,
     and `2^24` (`1,396,370` shots).
   - All $256^3 - 1 = 16{,}777{,}215$ nonzero 3D coordinate offsets `(dx, dy, dz)`
     with mixed 25-bit accumulators (`16,777,215` shots).
