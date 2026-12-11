#!/usr/bin/env python3
"""hhl-angle circuits/almond_bipartite_win16:
Bipartite GF(2) tensor-core phase repair and 16-bit windowed Horner evaluator (1,060 T x 112 Q = 118,720 TQ, 10,532 Cliffords):
1. GUARD=2 + WIN16 (`WIN_MODE="all_w16"`, 16-bit `tgtv`, `B4=[5,5,5,6,6,6,7]`, 353 leaves):
   Eliminates the 25-T carry-only compensation stage via a 4-T slope-bias fold
   (`bias_sub` 2 T + `bias_add` 2 T) and reduces `product` to 364 T.
2. Subtree common-ones QROM factoring (`nd.common = l.common & r.common`) + adaptive
   depth-8 `(Leaf, Leaf)` fanout within `PCAP=112` (`lookup` 351 T, `6,126` Cliffords).
3. `c0add`-before-`rotate` peak-width scheduling (`c0add` 44 T before `rotate` 41 T @ 78 Q),
   symmetric `1.5`-T/col `chained_booth_opt`, top-tail `_add_opt`, `_add_bit0_known1` on `s=2`,
   and persistent `m2` across `product` additions at `112` peak qubits.
4. Bipartite `6x7` GF(2) tensor-core phase fixup on the 50 measured QROM bits
   (`BITS_A=[8,9,14,15,16,17]` -> 17 ANDs, `BITS_B=[10,11,12,13,18,19,20]` -> 26 ANDs;
   `fixup` = 43 T).
"""
import json
import math
import pathlib

import numpy as np

from uncompute import Builder
from uncompute.gadgets import (
    booth_columns_release,
    declare_registers,
    maj,
    uma,
)
from uncompute.testing import assert_metrics, emit_and_report, load_contract

CONTRACT = load_contract(__file__)
EPS = CONTRACT["eps_ulp"]

_CONST = json.loads((pathlib.Path(__file__).resolve().parent / "constants.json").read_text())
CFG = _CONST["cfg"]
TAB = {k: [int(x) for x in v] for k, v in _CONST["leaves"].items()}

NDN = CFG["NDN"]
GUARD = CFG["GUARD"]
RPROD = CFG["RPROD"]
G1W = CFG["G1W"]
TAU = CFG["TAU"]
RQ = CFG["RQ"]
G2W = CFG["G2W"]
J0 = CFG["J0"]
C0D = CFG["C0DROP"]
QCAP = CFG["QCAP"]
B4 = CFG["B4"]
VORD = CFG["VORD"]
WIN_MODE = CFG.get("WIN_MODE", "all_w16")
PCAP = CFG["PCAP"]

VW = G1W + GUARD
NDQ = NDN - TAU
C0W = 32 - C0D
W_PL = G2W + 3 + G1W + C0W
BIAS = 1 << QCAP
SIG = [B4[t] + RPROD - J0 - 2 * t for t in range(7)]


class Leaf:
    __slots__ = ("bb", "coef", "common", "lo", "word")

    def __init__(self, lo, bb, coef):
        self.lo, self.bb, self.coef = lo, bb, coef
        g0, g1, g2, sh = coef
        w, pos = 0, 0
        for word, width in ((g2, G2W), (sh, 3), (g1 + (BIAS >> GUARD), G1W), (g0 >> C0D, C0W)):
            w |= word << pos
            pos += width
        self.word = w
        self.common = w


class Node:
    __slots__ = ("bit", "common", "left", "right")

    def __init__(self, bit, left, right):
        self.bit, self.left, self.right = bit, left, right
        self.common = left.common & right.common


LSET = {
    (lo, bb): (g0, g1, g2, sh)
    for lo, bb, g0, g1, g2, sh in zip(
        TAB["lo"], TAB["bb"], TAB["g0"], TAB["g1"], TAB["g2"], TAB["sh"]
    )
}


def tree_from_leafset(lset):
    def go(lo, bb):
        if (lo, bb) in lset:
            return Leaf(lo, bb, lset[(lo, bb)])
        assert bb > 7, "frozen table is not a dyadic partition"
        h = 1 << (bb - 1)
        return Node(bb - 1, go(lo, bb - 1), go(lo + h, bb - 1))

    ts = [go(1 << (16 + e), 16 + e) for e in range(5)]
    return Node(20, Node(19, Node(18, Node(17, ts[0], ts[1]), ts[2]), ts[3]), ts[4]), ts


def collect(nd, out=None):
    if out is None:
        out = []
    if isinstance(nd, Leaf):
        out.append(nd)
    else:
        collect(nd.left, out)
        collect(nd.right, out)
    return out


def max_depth(nd):
    return 0 if isinstance(nd, Leaf) else 1 + max(max_depth(nd.left), max_depth(nd.right))


ROOT, OCTAVES = tree_from_leafset(LSET)
LEAVES = collect(ROOT)

TT = [0] * (1 << 13)
for _lf in LEAVES:
    _w = _lf.word
    _base = _lf.lo >> 8
    for _d in range(1 << (_lf.bb - 8)):
        TT[_base + _d] = _w
for _idx in range(256):
    TT[_idx] = TT[256 + _idx]

BITS_A = [8, 9, 14, 15, 16, 17]
BITS_B = [10, 11, 12, 13, 18, 19, 20]

MAP_A = []
for _ua in range(64):
    _va = 0
    for _ia in range(6):
        if (_ua >> _ia) & 1:
            _va |= 1 << (BITS_A[_ia] - 8)
    MAP_A.append(_va)

MAP_B = []
for _ub in range(128):
    _vb = 0
    for _ib in range(7):
        if (_ub >> _ib) & 1:
            _vb |= 1 << (BITS_B[_ib] - 8)
    MAP_B.append(_vb)

M_PL = np.zeros((W_PL, 64, 128), dtype=np.uint8)
for _ia in range(64):
    for _ib in range(128):
        _w = TT[MAP_A[_ia] | MAP_B[_ib]]
        for _p in range(W_PL):
            if (_w >> _p) & 1:
                M_PL[_p, _ia, _ib] = 1

TVECS_A, TVECS_B = [], []
for _p in range(W_PL):
    for _ib in range(128):
        _va = 0
        for _ia in range(64):
            if M_PL[_p, _ia, _ib]:
                _va |= 1 << _ia
        if _va:
            TVECS_A.append(_va)
    for _ia in range(64):
        _vb = 0
        for _ib in range(128):
            if M_PL[_p, _ia, _ib]:
                _vb |= 1 << _ib
        if _vb:
            TVECS_B.append(_vb)


def _chained_booth_opt(b, s1, s2, pairs, neg=None):
    L = len(pairs)
    cols = [None] * L
    reps = [
        [(s1, va)] + ([(s2, vb)] if vb is not None else []) if va is not None else [(s2, vb)]
        for va, vb in pairs
    ]
    if L % 2 == 1 and pairs[0][1] is not None and pairs[-1][0] is None:
        for idx in range(L):
            cols[idx] = b.and_compute(s2 if idx % 2 == 0 else s1, pairs[idx][1])
        b.cx(s2, s1)
        for k in range((L - 1) // 2):
            ev, od, nev = 2 * k, 2 * k + 1, 2 * k + 2
            q_od, q_nev = pairs[od][1], pairs[od][0]
            b.cx(cols[od], cols[ev])
            b.cx(cols[nev], cols[od])
            b.cx(q_od, q_nev)
            b.ccx(s1, q_nev, cols[od])
            b.cx(q_od, q_nev)
        b.cx(s2, s1)
    elif L % 2 == 0 and pairs[0][1] is not None and pairs[-1][0] is None:
        cols[0] = b.and_compute(s1, pairs[0][1])
        for i in range(0, L, 2):
            va, vb = pairs[i]
            va2, _ = pairs[i + 1]
            cols[i + 1] = b.and_compute(s2, va)
            b.cx(cols[i + 1], cols[i])
            b.cx(s2, s1)
            b.cx(vb, va)
            b.ccx(s1, va, cols[i])
            b.cx(vb, va)
            b.cx(s2, s1)
            if va2 is not None:
                cols[i + 2] = b.and_compute(s1, va2)
                b.cx(cols[i + 2], cols[i + 1])
    else:
        raise AssertionError(f"Unhandled Booth pair layout for L={L}")
    if neg is not None:
        for c in cols:
            b.cx(neg, c)
    return cols, reps


def _add_opt(b, T, A, *, neg=None, gl=None, cout=None):
    n, m = len(T), len(A)
    if gl is None:
        gl = n
    recs, c, c0 = [], neg, None
    for p in range(n):
        ai = A[p] if p < m else None
        if p == m and neg is not None:
            cxs = [(neg, T[t]) for t in range(m, n)] + [(neg, c)]
            for u, v in cxs:
                b.cx(u, v)
            recs.append(("fold", cxs))
        if p == n - 1 and cout is None:
            if ai is not None:
                b.cx(ai, T[p])
            if c is not None:
                b.cx(c, T[p])
            break
        if p == n - 2 and cout is None and ai is None and (n - 1 >= m or A[n - 1] is None):
            if c is not None:
                b.ccx(c, T[n - 2], T[n - 1])
                b.cx(c, T[n - 2])
            break
        if ai is None:
            if c is None:
                continue
            anc = b.and_compute(c, T[p])
            recs.append(("g2", p, None, c, anc))
            c = anc
        elif p >= gl:
            if c is None or c == neg:
                c0 = b.qubit()
                if neg is not None:
                    b.cx(neg, c0)
                c = c0
            maj(b, c, T[p], ai)
            recs.append(("maj", p, c, ai))
            c = ai
        elif c is None:
            anc = b.and_compute(ai, T[p])
            recs.append(("g0", p, ai, None, anc))
            c = anc
        else:
            b.cx(c, ai)
            b.cx(c, T[p])
            anc = b.and_compute(ai, T[p])
            b.cx(c, anc)
            recs.append(("g1", p, ai, c, anc))
            c = anc
    if cout is not None:
        b.cx(c, cout)
    for rec in reversed(recs):
        kind = rec[0]
        if kind == "maj":
            _, p, prev, ai = rec
            uma(b, prev, T[p], ai)
        elif kind == "fold":
            for u, v in reversed(rec[1]):
                b.cx(u, v)
        elif kind == "g1":
            _, p, ai, cw, anc = rec
            b.cx(cw, anc)
            b.and_release(anc, ai, T[p])
            b.cx(cw, ai)
            b.cx(ai, T[p])
        elif kind == "g0":
            _, p, ai, _cw, anc = rec
            b.and_release(anc, ai, T[p])
            b.cx(ai, T[p])
        else:
            _, p, _ai, cw, anc = rec
            b.and_release(anc, cw, T[p])
            b.cx(cw, T[p])
    if c0 is not None:
        if neg is not None:
            b.cx(neg, c0)
        b.recycle(c0)


def _add_bit0_known1(b, T, cols):
    n1, m1 = len(T) - 1, len(cols) - 1
    recs, c = [], cols[0]
    for p in range(n1):
        tp = T[1 + p]
        ai = cols[1 + p] if p < m1 else None
        if p == n1 - 1:
            if ai is not None:
                b.cx(ai, tp)
            b.cx(c, tp)
            break
        if p == n1 - 2 and ai is None and (p + 1 >= m1):
            b.ccx(c, tp, T[1 + n1 - 1])
            b.cx(c, tp)
            break
        if ai is None:
            anc = b.and_compute(c, tp)
            recs.append(("g2", tp, None, c, anc))
            c = anc
        else:
            b.cx(c, ai)
            b.cx(c, tp)
            anc = b.and_compute(ai, tp)
            b.cx(c, anc)
            recs.append(("g1", tp, ai, c, anc))
            c = anc
    for rec in reversed(recs):
        if rec[0] == "g1":
            _, tp, ai, cw, anc = rec
            b.cx(cw, anc)
            b.and_release(anc, ai, tp)
            b.cx(cw, ai)
            b.cx(ai, tp)
        else:
            _, tp, _, cw, anc = rec
            b.and_release(anc, cw, tp)
            b.cx(cw, tp)
    b.cx(cols[0], T[0])


def _gf2_basis_and_synth(b, bit_wires, target_vecs):
    k = len(bit_wires)
    N = 1 << k
    U_vecs = [(1 << N) - 1]
    for t in range(k):
        vt = 0
        for uu in range(N):
            if (uu >> t) & 1:
                vt |= 1 << uu
        U_vecs.append(vt)
    U_wires = [None] + list(bit_wires)

    def span_rank_add(basis, v):
        x = v
        for piv, bv in basis:
            if (x >> piv) & 1:
                x ^= bv
        if x == 0:
            return False, basis
        piv = (x & -x).bit_length() - 1
        nb = [(p2, bv ^ x if (bv >> piv) & 1 else bv) for p2, bv in basis]
        nb.append((piv, x))
        return True, nb

    cur_basis = []
    for uv in U_vecs:
        _, cur_basis = span_rank_add(cur_basis, uv)
    full_basis = list(cur_basis)
    for tv in target_vecs:
        _, full_basis = span_rank_add(full_basis, tv)
    needed = len(full_basis) - len(cur_basis)
    piv_set = {p for p, _ in full_basis}
    H_masks = []
    for fb in range(N):
        if fb in piv_set:
            continue
        h = 1 << fb
        for p, bv in full_basis:
            if (bv >> fb) & 1:
                h |= 1 << p
        H_masks.append(h)

    rels = []
    for _ in range(needed):
        m_w = len(U_wires) - 1
        W_tt = U_vecs[1:]
        found = None
        cand_m1 = (
            [1 << i for i in range(m_w)]
            + [(1 << i) | (1 << j) for i in range(m_w) for j in range(i + 1, m_w)]
            + [
                (1 << i) | (1 << j) | (1 << l)
                for i in range(m_w)
                for j in range(i + 1, m_w)
                for l in range(j + 1, m_w)
            ]
        )
        for m1 in cand_m1:
            f1 = 0
            for idx in range(m_w):
                if (m1 >> idx) & 1:
                    f1 ^= W_tt[idx]
            cols_sys = [
                sum(
                    (1 << r_i)
                    for r_i, h in enumerate(H_masks)
                    if ((f1 & W_tt[j] & h).bit_count() & 1)
                )
                for j in range(m_w)
            ]
            pivs, null_vecs = [], []
            for j in range(m_w):
                cv, mm = cols_sys[j], 1 << j
                for pb, pcv, pmm in pivs:
                    if (cv >> pb) & 1:
                        cv ^= pcv
                        mm ^= pmm
                if cv == 0:
                    null_vecs.append(mm)
                else:
                    pivs.append(((cv & -cv).bit_length() - 1, cv, mm))
            check_list = sorted(
                list(null_vecs)
                + [
                    null_vecs[a] ^ null_vecs[c]
                    for a in range(len(null_vecs))
                    for c in range(a + 1, len(null_vecs))
                ],
                key=lambda x: (x | m1).bit_count() + x.bit_count(),
            )
            for m2 in check_list:
                f2 = 0
                for idx in range(m_w):
                    if (m2 >> idx) & 1:
                        f2 ^= W_tt[idx]
                is_new, next_basis = span_rank_add(cur_basis, f1 & f2)
                if is_new:
                    found = (m1, m2, f1 & f2, next_basis)
                    break
            if found is not None:
                break
        assert found is not None
        m1, m2, f_new, cur_basis = found
        s1_i = [idx for idx in range(m_w) if (m1 >> idx) & 1]
        s2_i = [idx for idx in range(m_w) if (m2 >> idx) & 1]
        d1 = [x for x in s1_i if x not in s2_i]
        d2 = [x for x in s2_i if x not in s1_i]
        cxs = []
        if d1:
            p1 = d1[0]
            for x in s1_i:
                if x != p1:
                    cxs.append((U_wires[1 + x], U_wires[1 + p1]))
            p2 = d2[0] if d2 else [x for x in s2_i if x != p1][0]
            for x in s2_i:
                if x != p2:
                    cxs.append((U_wires[1 + x], U_wires[1 + p2]))
        else:
            p2 = d2[0]
            for x in s2_i:
                if x != p2:
                    cxs.append((U_wires[1 + x], U_wires[1 + p2]))
            p1 = s1_i[0]
            for x in s1_i:
                if x != p1:
                    cxs.append((U_wires[1 + x], U_wires[1 + p1]))
        for u_w, v_w in cxs:
            b.cx(u_w, v_w)
        w_new = b.and_compute(U_wires[1 + p1], U_wires[1 + p2])
        for u_w, v_w in reversed(cxs):
            b.cx(u_w, v_w)
        rels.append((w_new, U_wires[1 + p1], U_wires[1 + p2], cxs))
        U_wires.append(w_new)
        U_vecs.append(f_new)
    return U_wires, U_vecs, rels


def _decompose_matrix(M_bin, UvA, UvB, kA, kB):
    BA = np.array([[(v >> r) & 1 for v in UvA] for r in range(1 << kA)], dtype=np.uint8)
    BB = np.array([[(v >> r) & 1 for v in UvB] for r in range(1 << kB)], dtype=np.uint8)

    def gf2_solve(Am, Rm):
        Aug = np.concatenate([Am.copy(), Rm.copy()], axis=1)
        nr, nc = Am.shape
        r = 0
        for c in range(nc):
            piv = next(rr for rr in range(r, nr) if Aug[rr, c])
            Aug[[r, piv]] = Aug[[piv, r]]
            for rr in range(nr):
                if rr != r and Aug[rr, c]:
                    Aug[rr] ^= Aug[r]
            r += 1
        return Aug[:nc, nc:]

    return gf2_solve(BB, gf2_solve(BA, M_bin).T).T


def build():  # noqa: C901, PLR0915
    b = Builder()
    _r = declare_registers(b, [("X", 21), ("k", 33)])
    XQ, KQ = _r["X"], _r["k"]
    b.claim("X", XQ)
    b.claim("k", KQ)

    g2q, shq, wsl, c0q = [None] * G2W, [None] * 3, [None] * G1W, [None] * C0W

    def _mat_idx(idx):
        if idx < G2W:
            if g2q[idx] is None:
                g2q[idx] = b.qubit()
                b.claim("g2", [g2q[idx]])
            return g2q[idx]
        idx -= G2W
        if idx < 3:
            if shq[idx] is None:
                shq[idx] = b.qubit()
                b.claim("shift", [shq[idx]])
            return shq[idx]
        idx -= 3
        if idx < G1W:
            if wsl[idx] is None:
                wsl[idx] = b.qubit()
                b.claim("wslope", [wsl[idx]])
            return wsl[idx]
        idx -= G1W
        if c0q[idx] is None:
            c0q[idx] = b.qubit()
            b.claim("intercept", [c0q[idx]])
        return c0q[idx]

    def _is_alloc(idx):
        if idx < G2W:
            return g2q[idx] is not None
        idx -= G2W
        if idx < 3:
            return shq[idx] is not None
        idx -= 3
        if idx < G1W:
            return wsl[idx] is not None
        idx -= G1W
        return c0q[idx] is not None

    def emit_mask(ctrl, mask):
        if ctrl is None:
            for i in range(W_PL):
                if (mask >> i) & 1:
                    b.x(_mat_idx(i))
        else:
            for i in range(W_PL):
                if (mask >> i) & 1:
                    b.cx(ctrl, _mat_idx(i))

    def walk_opt(nd, ctrl, trail, inherited):
        my_c = nd.common
        diff = my_c ^ inherited
        if isinstance(nd, Leaf):
            emit_mask(ctrl, diff)
            return
        if isinstance(nd.left, Leaf) and isinstance(nd.right, Leaf):
            alloc_mask = sum((1 << i) for i in range(W_PL) if _is_alloc(i))
            wL = nd.left.word ^ my_c
            wR = nd.right.word ^ my_c
            all_new = ((wL | wR | diff) & ~alloc_mask).bit_count()
            if b.active_qubits + all_new + 1 > PCAP:
                delta = wL ^ wR
                bits = [i for i in range(W_PL) if (delta >> i) & 1]
                emit_mask(ctrl, wL)
                if bits:
                    p0 = _mat_idx(bits[0])
                    ps = [_mat_idx(i) for i in bits[1:]]
                    for pj in ps:
                        b.cx(p0, pj)
                    b.ccx(ctrl, XQ[nd.bit], p0)
                    for pj in ps:
                        b.cx(p0, pj)
                emit_mask(ctrl, diff)
                return
        first_left = max_depth(nd.left) >= max_depth(nd.right)
        c1, pol1, c2, pol2 = (
            (nd.left, (True, False), nd.right, (True, True))
            if first_left
            else (nd.right, (True, True), nd.left, (True, False))
        )
        bq = XQ[nd.bit]
        a = b.and_compute(ctrl, bq, pol=pol1)
        trail.append((a, ctrl, bq, pol1))
        walk_opt(c1, a, trail, my_c)
        cur_ctrl = trail[-2][0] if len(trail) >= 2 else ctrl
        b.cx(cur_ctrl, a)
        trail[-1] = (a, cur_ctrl, bq, pol2)
        walk_opt(c2, a, trail, my_c)
        _, cur_ctrl2, _, _ = trail.pop()
        b.and_release(a, cur_ctrl2, bq, pol=pol2)
        emit_mask(ctrl, diff)

    with b.phase("lookup"):
        rc = ROOT.common
        b.x(XQ[20])
        walk_opt(ROOT.left, XQ[20], [], rc)
        b.x(XQ[20])
        walk_opt(ROOT.right, XQ[20], [], rc)
        emit_mask(None, rc)
        for i in range(W_PL):
            _mat_idx(i)

    def demolish(rset, qs):
        mb = [None] * len(qs)
        for i in range(len(qs) - 1, -1, -1):
            mb[i] = b.hmr(qs[i])
            b.release_recycle(rset, [qs[i]])
        return mb

    with b.phase("c0add"):
        _add_opt(
            b,
            KQ[C0D : C0D + len(c0q)],
            c0q,
            gl=min(len(c0q), PCAP - b.active_qubits),
            cout=KQ[C0D + len(c0q)],
        )
        mb_c0 = demolish("intercept", c0q)

    def crotl(ctrl, amt, skip_last=False):
        n = NDN
        amt %= n
        if amt == 0:
            return
        assert math.gcd(n, amt) == 1
        seen = [False] * n
        for s in range(n):
            if seen[s]:
                continue
            cyc, i = [], s
            while not seen[i]:
                seen[i] = True
                cyc.append(i)
                i = (i + amt) % n
            stop = 1 if (skip_last and amt == 1 and s == 0) else 0
            for j in range(len(cyc) - 1, stop, -1):
                b.cswap(ctrl, XQ[cyc[j - 1]], XQ[cyc[j]])

    def crotl_inv(ctrl, amt, skip_first=False):
        n = NDN
        amt %= n
        if amt == 0:
            return
        assert math.gcd(n, amt) == 1
        seen, swaps = [False] * n, []
        for s in range(n):
            if seen[s]:
                continue
            cyc, i = [], s
            while not seen[i]:
                seen[i] = True
                cyc.append(i)
                i = (i + amt) % n
            stop = 1 if (skip_first and amt == 1 and s == 0) else 0
            for j in range(len(cyc) - 1, stop, -1):
                swaps.append((XQ[cyc[j - 1]], XQ[cyc[j]]))
        for qa, qb in reversed(swaps):
            b.cswap(ctrl, qa, qb)

    with b.phase("rotate"):
        crotl(shq[2], 4)
        crotl(shq[1], 2)
        crotl(shq[0], 1, skip_last=True)

    dqb = [XQ[TAU + t] for t in range(NDQ)]

    def prod_row_spec(t):
        lo = XQ[2 * t + 1]
        mid = XQ[2 * t + 2]
        hi = XQ[2 * t + 3] if 2 * t + 3 <= NDN - 1 else None
        if t == 0:
            return [], mid, hi, hi
        if hi is None:
            return [(mid, lo)], lo, mid, None
        return [(mid, lo), (hi, mid)], lo, mid, hi

    def prod_pairs(t):
        sig = SIG[t]
        return [
            (vq[sig + c] if sig + c <= VW - 1 else None, vq[sig - 1 + c])
            for c in range(VW - sig + 1)
        ]

    def q_row_spec(s):
        if s == 0:
            return [], g2q[0], g2q[1], g2q[1]
        if s == 2:
            return [(g2q[4], g2q[3])], g2q[3], g2q[4], None
        return [(g2q[2], g2q[1]), (g2q[3], g2q[2])], g2q[1], g2q[2], g2q[3]

    def q_pairs(s):
        return [
            (
                dqb[c + RQ - 2 * s] if 0 <= c + RQ - 2 * s <= NDQ - 1 else None,
                dqb[c + RQ - 2 * s - 1] if 0 <= c + RQ - 2 * s - 1 <= NDQ - 1 else None,
            )
            for c in range(NDQ - RQ + 2 * s + 1)
        ]

    def brow_v(s, tgt):
        cxs, s1w, m1w, signw = q_row_spec(s)
        for u_w, v_w in cxs:
            b.cx(u_w, v_w)
        m2 = b.and_compute(s1w, m1w, pol=(False, True))
        cols, reps = _chained_booth_opt(b, s1w, m2, q_pairs(s), neg=signw)
        if s == 2:
            _add_bit0_known1(b, tgt, cols)
        else:
            _add_opt(b, tgt, cols, neg=signw, gl=None)
        booth_columns_release(b, cols, reps, neg=signw)
        b.and_release(m2, s1w, m1w, pol=(False, True))
        for u_w, v_w in reversed(cxs):
            b.cx(u_w, v_w)

    with b.phase("vcompute"):
        guards = [b.qubit() for _ in range(GUARD)]
        b.claim("guard", guards)
        vq = list(guards) + list(wsl)
        tgtv = vq[: QCAP + 2] if WIN_MODE == "all_w16" else vq[: QCAP + 1]
        for q in tgtv:
            b.x(q)
        for s in VORD:
            brow_v(s, tgtv)
        for q in tgtv:
            b.x(q)

    with b.phase("bias_sub"):
        q0, q1, q2, q3 = vq[QCAP], vq[QCAP + 1], vq[QCAP + 2], vq[QCAP + 3]
        b.x(q0)
        b.cx(q0, q1)
        a01 = b.and_compute(q0, q1)
        b.cx(a01, q2)
        b.ccx(a01, q2, q3)
        b.and_release(a01, q0, q1)

    with b.phase("product"):
        for q in KQ:
            b.x(q)
        for t in range(7):
            cxs, s1w, m1w, signw = prod_row_spec(t)
            for u_w, v_w in cxs:
                b.cx(u_w, v_w)
            m2 = b.and_compute(s1w, m1w, pol=(False, True))
            cols, reps = _chained_booth_opt(b, s1w, m2, prod_pairs(t), neg=signw)
            T_sl = KQ[B4[t] :]
            m, n = len(cols), len(T_sl)
            tail_anc = max(0, n - m - 2)
            keep_m2 = PCAP - b.active_qubits >= m + tail_anc
            if not keep_m2:
                b.and_release(m2, s1w, m1w, pol=(False, True))
            free_q = PCAP - b.active_qubits
            gl = min(m, max(1, free_q - tail_anc))
            if m >= n - 1 and gl >= n - 1 and free_q < n - 1:
                gl = free_q
            _add_opt(b, T_sl, cols, neg=signw, gl=gl)
            if not keep_m2:
                m2 = b.and_compute(s1w, m1w, pol=(False, True))
            booth_columns_release(b, cols, reps, neg=signw)
            b.and_release(m2, s1w, m1w, pol=(False, True))
            for u_w, v_w in reversed(cxs):
                b.cx(u_w, v_w)
        for q in KQ:
            b.x(q)

    with b.phase("bias_add"):
        q0, q1, q2, q3 = vq[QCAP], vq[QCAP + 1], vq[QCAP + 2], vq[QCAP + 3]
        a01 = b.and_compute(q0, q1)
        b.ccx(a01, q2, q3)
        b.cx(a01, q2)
        b.and_release(a01, q0, q1)
        b.cx(q0, q1)
        b.x(q0)

    with b.phase("vuncompute"):
        for s in reversed(VORD):
            brow_v(s, tgtv)
            if s == VORD[0]:
                b.release_recycle("guard", guards)

    with b.phase("unrotate"):
        crotl_inv(shq[0], 1, skip_first=True)
        crotl_inv(shq[1], 2)
        crotl_inv(shq[2], 4)
        mb_g1 = demolish("wslope", vq[GUARD:])
        mb_sh = demolish("shift", shq)
        mb_g2 = demolish("g2", g2q)

    all_mbs = mb_g2 + mb_sh + mb_g1 + mb_c0
    with b.phase("fixup"):
        UwA, UvA, relA = _gf2_basis_and_synth(b, [XQ[i] for i in BITS_A], TVECS_A)
        UwB, UvB, relB = _gf2_basis_and_synth(b, [XQ[j] for j in BITS_B], TVECS_B)
        dA, dB = len(UwA), len(UwB)
        pm = [[0] * dB for _ in range(dA)]
        for p in range(W_PL):
            Cp = _decompose_matrix(M_PL[p], UvA, UvB, 6, 7)
            bp = 1 << p
            for i in range(dA):
                for j in range(dB):
                    if Cp[i, j]:
                        pm[i][j] |= bp
        for i in range(dA):
            for j in range(dB):
                val = pm[i][j]
                if val == 0:
                    continue
                cond = None
                for idx in range(W_PL):
                    if (val >> idx) & 1:
                        cond = all_mbs[idx] if cond is None else (cond ^ all_mbs[idx])
                if i == 0 and j == 0:
                    b.neg(cond=cond)
                elif i == 0:
                    b.z(UwB[j], cond=cond)
                elif j == 0:
                    b.z(UwA[i], cond=cond)
                else:
                    b.cz(UwA[i], UwB[j], cond=cond)
        for wn, w1, w2, cxs in reversed(relB):
            for u_w, v_w in cxs:
                b.cx(u_w, v_w)
            b.and_release(wn, w1, w2)
            for u_w, v_w in reversed(cxs):
                b.cx(u_w, v_w)
        for wn, w1, w2, cxs in reversed(relA):
            for u_w, v_w in cxs:
                b.cx(u_w, v_w)
            b.and_release(wn, w1, w2)
            for u_w, v_w in reversed(cxs):
                b.cx(u_w, v_w)

    return b, _r


if __name__ == "__main__":
    b, _ = build()
    assert_metrics(b, __file__)
    emit_and_report(b)
