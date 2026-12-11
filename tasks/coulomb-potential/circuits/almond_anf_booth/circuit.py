#!/usr/bin/env python3
"""coulomb-potential circuits/almond_anf_booth:
Diagonal-folded ANF squarer and centered Radix-4 Booth interpolator (980 T x 138 Q = 135,240 TQ, 6,133 Cliffords):
1. Direct `SGN[ax]` carry birth in `diffs` (15 T) and 7-T `radd_release_top_carry` in `un-diffs` (14 T).
2. All-7-diagonal-folded Wallace squarer with in-place Axis-0 `D0[2..6]` folding + `q14`,
   3-group `emit_3group_ax` on Axes 1 & 2 (`squarer` 230 T), and `4+4` `ANF_DX2` HMR demolition
   plus phase fixup of Axis-0 `n2b[2..15]` in `un-squarer` (193 T).
3. Top-2-bit mutex normalization (`3 * 255^2 < 2^17 + 2^16`) + direct `ereg[3..0]` birth
   (`normalize` 61 T + `un-normalize` 58 T = 119 T).
4. Borrow-pair `K_TMP=11` (`9` g_lo + `bg` + `ds`) `SelectSwap + HMR` QROM (`qrom` 93 T + `un-qrom` 15 T = 108 T, peak 138 Q).
5. Centered 3-row Radix-4 Booth interpolation (`rem_s = rem - 32`): Row 2 initializes signed
   9-bit `prod` directly forward and releases via `booth_columns_release` backward;
   Rows 1 & 0 accumulate with symmetric `chained_booth_opt` and `add_opt`, followed by signed
   subtraction (`mulsub` 74 T + `un-mulsub` 63 T = 137 T, `patch` 2 + 2 = 4 T).
6. `KnownOneCSWAP` `sreg[0]` birth in `shift` + `0-mod-4` early `sreg[0]` recycle in `shift` Row 3
   to stay <= 138 Q (`shift` 60 T + `accumulate` 48 T + `un-shift` 52 T = 160 T).
"""
import math

from uncompute import Builder
from uncompute.gadgets import (
    booth_columns_release,
    cdkm_add_co,
    declare_registers,
    maj,
    uma,
    xor_word,
)
from uncompute.testing import assert_metrics, emit_and_report, load_contract

_CONTRACT = load_contract(__file__)
B_C = _CONTRACT["B"]
M_K = _CONTRACT["M"]
N2_MAX = _CONTRACT["N2_MAX"]
C_SCALE = _CONTRACT["C_SCALE"]
EPS = _CONTRACT["EPS"]

A, Q, R, RL, SH, KT = 6, 6, 6, 5, 2, 2
GW, GMAX, HBIT, GLOW = 18, (1 << 18) - 1, 1 << 17, 17
NF, NR = 128, 64
SREG_W = GLOW - 1  # 16
K_TMP = 11
PCAP = 138


def _round_half_away(v):
    f = math.floor(v)
    return f + 1 if v - f >= 0.5 else f


def _ref(n2):
    return _round_half_away(C_SCALE / math.sqrt(n2))


def _booth_prod_signed(s, r):
    r0, r1, r2, r3, r4, r5 = [(r >> k) & 1 for k in range(6)]
    r5i = 1 - r5
    d2 = r3 + r4 - 2 * r5i
    v2 = (abs(d2) * s) if r5i == 0 else (-(abs(d2) * s) - 1)
    d1 = r1 + r2 - 2 * r3
    m1 = (s << 1) >> 2 if abs(d1) == 2 else ((s >> 2) if abs(d1) == 1 else 0)
    v1 = m1 if d1 >= 0 else -m1
    d0 = r0 - 2 * r1
    m0 = (s << 1) >> 4 if abs(d0) == 2 else ((s >> 4) if abs(d0) == 1 else 0)
    v0 = m0 if d0 >= 0 else -m0
    return v2 + v1 + v0


def _fit_tables():
    fidx, msh = [0] * (N2_MAX + 1), [0] * (N2_MAX + 1)
    for n in range(1, N2_MAX + 1):
        e = n.bit_length() - 1
        m = n << (17 - e)
        msh[n] = m
        fidx[n] = ((e & 1) << A) | ((m >> 11) & 63)

    psub_all = [[_booth_prod_signed(s, r) << KT for r in range(NR)] for s in range(128)]
    lo_tbl = [[0] * NR for _ in range(NF)]
    hi_tbl = [[GMAX] * NR for _ in range(NF)]
    for n2 in range(4, N2_MAX + 1):
        e = n2.bit_length() - 1
        h = e >> 1
        t = _ref(n2)
        d = h - Q
        hi_eps = EPS - 1 if h >= 7 else EPS
        lo = max(0, ((t - EPS) << d) if d >= 0 else ((t - EPS + (1 << -d) - 1) >> -d))
        hi = min(GMAX, (((t + hi_eps + 1) << d) - 1) if d >= 0 else ((t + hi_eps) >> -d))
        f = fidx[n2]
        rem = (msh[n2] >> RL) & (NR - 1)
        if lo > lo_tbl[f][rem]:
            lo_tbl[f][rem] = lo
        if hi < hi_tbl[f][rem]:
            hi_tbl[f][rem] = hi

    valid_fg = [[] for _ in range(NF)]
    for f in range(NF):
        lf, hf = lo_tbl[f], hi_tbl[f]
        act = [r for r in range(NR) if not (lf[r] == 0 and hf[r] == GMAX)]
        for s in range(128):
            tb = psub_all[s]
            glo, ghi = HBIT, GMAX
            ok = True
            for r in act:
                lo_need = max(lf[r], HBIT) + tb[r]
                hi_need = min(hf[r], GMAX) + tb[r]
                if lo_need > glo:
                    glo = lo_need
                if hi_need < ghi:
                    ghi = hi_need
                if glo > ghi:
                    ok = False
                    break
            if ok:
                if f in {0, 32, 64, 96}:
                    glo = max(glo, HBIT + tb[0])
                    ghi = min(ghi, GMAX + tb[0])
                o_lo = glo if (glo & 1) else glo + 1
                o_hi = ghi if (ghi & 1) else ghi - 1
                if o_lo <= o_hi:
                    valid_fg[f].append((s, o_lo, o_hi))

    slf, g0f = [0] * NF, [0] * NF
    is_ch6, bg_tbl, ds_tbl = [False] * 64, [0] * 64, [0] * 64
    for h in range(64):
        f0, f1 = 2 * h, 2 * h + 1
        d0 = {s: ((olo - HBIT) >> 1, (ohi - HBIT) >> 1) for s, olo, ohi in valid_fg[f0]}
        d1 = {s: ((olo - HBIT) >> 1, (ohi - HBIT) >> 1) for s, olo, ohi in valid_fg[f1]}
        best = None
        for s0, (l0, h0) in d0.items():
            for s1, (l1, h1) in d1.items():
                if not (0 <= s0 - s1 <= 1):
                    continue
                slsb = 0 if s0 == s1 else (s0 & -s0).bit_length()
                if slsb > 4:
                    continue
                for blk in range(l1 >> 10, (h1 >> 10) + 1):
                    for b0_idx, glsb in [(blk, 0), (blk + 1, ((blk + 1) & -(blk + 1)).bit_length())]:
                        if glsb > 4:
                            continue
                        a0, b0 = max(l0, b0_idx << 10), min(h0, ((b0_idx + 1) << 10) - 1)
                        a1, b1 = max(l1, blk << 10), min(h1, ((blk + 1) << 10) - 1)
                        if a0 <= b0 and a1 <= b1:
                            for g0_s in range(a0, b0 + 1):
                                g1_s = a1 + ((g0_s - a1) & 1)
                                if g1_s <= b1:
                                    score = (slsb + glsb, max(slsb, glsb), (g0_s ^ g1_s) & 0x3FE)
                                    if best is None or score < best[0]:
                                        best = (score, s0, g0_s, s1, g1_s, b0_idx - blk, s0 - s1)
        if best is not None:
            _, s0, g0_s, s1, g1_s, bg, ds = best
            slf[f0], slf[f1] = s0, s1
            g0f[f0], g0f[f1] = HBIT + 2 * g0_s + 1, HBIT + 2 * g1_s + 1
            bg_tbl[h], ds_tbl[h] = bg, ds
        else:
            is_ch6[h] = True
            s0, (l0, h0) = next(iter(d0.items()))
            s1, (l1, h1) = next(iter(d1.items()))
            slf[f0], slf[f1] = s0, s1
            g0f[f0], g0f[f1] = HBIT + 2 * ((l0 + h0) // 2) + 1, HBIT + 2 * ((l1 + h1) // 2) + 1

    return slf, g0f, psub_all, is_ch6, bg_tbl, ds_tbl


SLF, G0F, PSUB_ALL, IS_CH6, BG_TBL, DS_TBL = _fit_tables()
SW = max(SLF).bit_length()
PW = 9


def _leaf_f(v):
    return ((v << 15) >> (17 - A)) & ((1 << A) - 1)


# For n2 in {1, 2, 3}, rem == 0 so centered Booth subtracts PSUB_ALL[SLF[f]][0] before patch!
GV = {v: G0F[_leaf_f(v)] - PSUB_ALL[SLF[_leaf_f(v)]][0] for v in (1, 2, 3)}
assert all(HBIT <= GV[v] <= GMAX and (GV[v] & 1) == 1 for v in (1, 2, 3))
QV = {
    v: min(
        (qv for qv in range(1 << GW) if (qv & 1) == 1 and abs(((qv << 5) + (1 << 23)) - _ref(v)) <= EPS),
        key=lambda qv: abs(((qv << 5) + (1 << 23)) - _ref(v)),
    )
    for v in (1, 2, 3)
}
AV = {v: GV[v] ^ QV[v] for v in (1, 2, 3)}
XE_C, XB_C, XC_C = AV[1] ^ AV[2] ^ AV[3], AV[2] ^ AV[3], AV[1] ^ AV[3]

ANF_DX2 = [((dx_v * dx_v) >> 2) for dx_v in range(256)]
for _bit in range(8):
    _st = 1 << _bit
    for _m in range(256):
        if _m & _st:
            ANF_DX2[_m] ^= ANF_DX2[_m ^ _st]


def _chained_booth_opt(b, s1, s2, pairs, neg=None):
    if pairs[0][1] is None and pairs[0][0] is not None:
        c0 = b.and_compute(s1, pairs[0][0])
        if neg is not None:
            b.cx(neg, c0)
        sub_cols, sub_reps = _chained_booth_opt(b, s1, s2, pairs[1:], neg=neg)
        return [c0] + sub_cols, [[(s1, pairs[0][0])]] + sub_reps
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


def _add_opt(b, T, A_w, *, neg=None, gl=None, sign_ext_w=None, signed_a=False):
    n, m = len(T), len(A_w)
    if gl is None:
        gl = n
    recs, c, c0 = [], neg, None
    for p in range(n):
        ai = A_w[p] if p < m else None
        if p == m and neg is not None:
            cxs = [(neg, T[t]) for t in range(m, n)] + [(neg, c)]
            for u, v in cxs:
                b.cx(u, v)
            recs.append(("fold", cxs))
        if p == m and sign_ext_w is not None:
            cxs = [(sign_ext_w, T[t]) for t in range(m, n)] + [(sign_ext_w, c)]
            for u, v in cxs:
                b.cx(u, v)
            recs.append(("fold", cxs))
        if p == n - 1:
            if ai is not None:
                b.cx(ai, T[p])
            if c is not None:
                b.cx(c, T[p])
            break
        if p == n - 2 and ai is None and (n - 1 >= m or A_w[n - 1] is None):
            if c is not None:
                b.ccx(c, T[n - 2], T[n - 1])
                b.cx(c, T[n - 2])
            break
        if signed_a and p == m - 1:
            assert neg is None and sign_ext_w is None and c is not None
            b.cx(ai, c)
            b.cx(ai, T[p])
            anc = b.and_compute(c, T[p])
            cxs_se = [(ai, T[t]) for t in range(m, n)]
            for u, v in cxs_se:
                b.cx(u, v)
            recs.append(("sg1", p, ai, c, anc, cxs_se))
            c = anc
            continue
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
    for rec in reversed(recs):
        kind = rec[0]
        if kind == "maj":
            _, p, prev, ai = rec
            uma(b, prev, T[p], ai)
        elif kind == "fold":
            for u, v in reversed(rec[1]):
                b.cx(u, v)
        elif kind == "sg1":
            _, p, ai, cw, anc, cxs_se = rec
            for u, v in reversed(cxs_se):
                b.cx(u, v)
            b.and_release(anc, cw, T[p])
            b.cx(ai, cw)
            b.cx(cw, T[p])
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


def build():  # noqa: C901, PLR0915
    b = Builder()
    _r = declare_registers(
        b, [(n, B_C) for n in ("rix", "riy", "riz", "rjx", "rjy", "rjz")] + [("k", M_K)]
    )
    RI = [_r["rix"], _r["riy"], _r["riz"]]
    RJ = [_r["rjx"], _r["rjy"], _r["rjz"]]
    KQ = _r["k"]
    b.claim("ri", RI[0] + RI[1] + RI[2])
    b.claim("rj", RJ[0] + RJ[1] + RJ[2])
    b.claim("k", KQ)

    def radd(acc, addend, keep_top_carry=False, cap_q=None):
        n, m = len(acc), len(addend)
        while m > 0 and addend[m - 1] is None:
            m -= 1
        if not keep_top_carry and cap_q is not None:
            tail = max(0, n - m - 2)
            free_r = cap_q - b.active_qubits
            gl_r = min(m, max(1, free_r - tail))
            while gl_r < m and any(addend[p] is None for p in range(gl_r, m)):
                gl_r += 1
            if m >= n - 1 and gl_r >= n - 1 and free_r < n - 1:
                gl_r = max(1, free_r)
            if gl_r < m:
                recs_h, ch = [], None
                for p in range(n):
                    bi = addend[p] if p < m else None
                    ai = acc[p]
                    if p == n - 1:
                        if bi is not None:
                            b.cx(bi, ai)
                        if ch is not None:
                            b.cx(ch, ai)
                        break
                    if p == n - 2 and bi is None and p >= m:
                        if ch is not None:
                            b.ccx(ch, ai, acc[n - 1])
                            b.cx(ch, ai)
                        break
                    if bi is None:
                        if ch is None:
                            continue
                        t = b.and_compute(ch, ai)
                        b.cx(ch, ai)
                        recs_h.append(("u", t, ch, ai))
                        ch = t
                    elif p >= gl_r:
                        maj(b, ch, ai, bi)
                        recs_h.append(("maj", ch, ai, bi))
                        ch = bi
                    elif ch is None:
                        t = b.and_compute(ai, bi)
                        b.cx(bi, ai)
                        recs_h.append(("f", t, ai, bi))
                        ch = t
                    else:
                        b.cx(ch, ai)
                        b.cx(ch, bi)
                        t = b.and_compute(ai, bi)
                        b.cx(ch, t)
                        recs_h.append(("m", t, ai, bi, ch))
                        ch = t
                for rec_ in reversed(recs_h):
                    if rec_[0] == "maj":
                        _, cp, ai, bi = rec_
                        uma(b, cp, ai, bi)
                    elif rec_[0] == "u":
                        _, t, cp, ai = rec_
                        b.cx(cp, ai)
                        b.and_release(t, cp, ai)
                        b.cx(cp, ai)
                    elif rec_[0] == "f":
                        _, t, ai, bi = rec_
                        b.cx(bi, ai)
                        b.and_release(t, ai, bi)
                        b.cx(bi, ai)
                    else:
                        _, t, ai, bi, cp = rec_
                        b.cx(cp, t)
                        b.and_release(t, ai, bi)
                        b.cx(cp, bi)
                        b.cx(bi, ai)
                return None

        recs, c = [], None
        for i in range(n):
            bi = addend[i] if i < m else None
            ai = acc[i]
            if i == n - 1 and not keep_top_carry:
                if bi is not None:
                    b.cx(bi, ai)
                if c is not None:
                    b.cx(c, ai)
                break
            if i == n - 2 and not keep_top_carry and bi is None and i >= m:
                if c is not None:
                    b.ccx(c, ai, acc[n - 1])
                    b.cx(c, ai)
                break
            if bi is None and c is None:
                continue
            if bi is None:
                t = b.and_compute(c, ai)
                b.cx(c, ai)
                recs.append(("u", t, c, ai))
            elif c is None:
                t = b.and_compute(ai, bi)
                b.cx(bi, ai)
                recs.append(("f", t, ai, bi))
            else:
                b.cx(c, ai)
                b.cx(c, bi)
                t = b.and_compute(ai, bi)
                b.cx(c, t)
                recs.append(("m", t, ai, bi, c))
            c = t
        top_c = None
        if keep_top_carry:
            last = recs.pop()
            top_c = last[1]
            if last[0] == "m":
                _, _t, ai, bi, cp = last
                b.cx(cp, bi)
                b.cx(bi, ai)
        for rec_ in reversed(recs):
            if rec_[0] == "u":
                _, t, cp, ai = rec_
                b.cx(cp, ai)
                b.and_release(t, cp, ai)
                b.cx(cp, ai)
            elif rec_[0] == "f":
                _, t, ai, bi = rec_
                b.cx(bi, ai)
                b.and_release(t, ai, bi)
                b.cx(bi, ai)
            else:
                _, t, ai, bi, cp = rec_
                b.cx(cp, t)
                b.and_release(t, ai, bi)
                b.cx(cp, bi)
                b.cx(bi, ai)
        return top_c

    def radd_release_top_carry(acc, addend, top_c):
        n = len(acc)
        recs, c = [], None
        for i in range(n - 1):
            ai, bi = acc[i], addend[i]
            if i == 0:
                t = b.and_compute(ai, bi)
                b.cx(bi, ai)
                recs.append(("f", t, ai, bi))
            else:
                b.cx(c, ai)
                b.cx(c, bi)
                t = b.and_compute(ai, bi)
                b.cx(c, t)
                recs.append(("m", t, ai, bi, c))
            c = t
        ai7, bi7 = acc[n - 1], addend[n - 1]
        b.cx(c, ai7)
        b.cx(c, bi7)
        b.cx(c, top_c)
        b.and_release(top_c, ai7, bi7)
        b.cx(c, bi7)
        b.cx(bi7, ai7)
        for rec_ in reversed(recs):
            if rec_[0] == "f":
                _, t, ai, bi = rec_
                b.cx(bi, ai)
                b.and_release(t, ai, bi)
                b.cx(bi, ai)
            else:
                _, t, ai, bi, cp = rec_
                b.cx(cp, t)
                b.and_release(t, ai, bi)
                b.cx(cp, bi)
                b.cx(bi, ai)

    def _diff_ax(ax):
        riq, rjq = RI[ax], RJ[ax]
        for q in riq:
            b.x(q)
        sg = radd(riq, rjq, keep_top_carry=True)
        for q in riq:
            b.x(q)
        for q in riq:
            b.cx(sg, q)
        radd(riq, [sg])
        return sg

    with b.phase("diffs"):
        sg0 = _diff_ax(0)

    n2b = [None] * 18
    with b.phase("squarer"):
        D0 = RI[0]
        a0_map, a0_list = {}, []
        for i in range(8):
            for j in range(i + 1, 8):
                w = b.and_compute(D0[i], D0[j])
                a0_map[i, j] = w
                a0_list.append((w, D0[i], D0[j]))
        mut_ks = {2, 3, 4, 5, 6}
        for k in mut_ks:
            b.cx(a0_map[k - 1, k], D0[k])
        d0_set = set(D0)
        adj0_set = {a0_map[k - 1, k] for k in mut_ks}
        fa0_log, used0 = [], set()

        def fa0(x, y, z):
            used0.update([x, y, z])
            b.cx(z, x)
            b.cx(z, y)
            c = b.and_compute(x, y)
            b.cx(z, c)
            b.cx(z, y)
            b.cx(y, x)
            fa0_log.append((c, x, y, z))
            return x, c

        q14 = b.qubit()
        b.cx(D0[7], q14)
        b.cx(a0_map[6, 7], q14)
        cols0 = {
            3: [a0_map[0, 1], a0_map[0, 2]],
            4: [D0[2], a0_map[0, 3]],
            5: [a0_map[1, 2], a0_map[0, 4], a0_map[1, 3]],
            6: [D0[3], a0_map[0, 5], a0_map[1, 4]],
            7: [a0_map[2, 3], a0_map[0, 6], a0_map[1, 5], a0_map[2, 4]],
            8: [D0[4], a0_map[0, 7], a0_map[1, 6], a0_map[2, 5]],
            9: [a0_map[3, 4], a0_map[1, 7], a0_map[2, 6], a0_map[3, 5]],
            10: [D0[5], a0_map[2, 7], a0_map[3, 6]],
            11: [a0_map[4, 5], a0_map[3, 7], a0_map[4, 6]],
            12: [D0[6], a0_map[4, 7]],
            13: [a0_map[5, 6], a0_map[5, 7]],
            14: [q14],
            15: [a0_map[6, 7]],
        }
        for col in range(5, 14):
            while len(cols0[col]) >= 3:
                cols0[col].sort(
                    key=lambda w: (0 if w in used0 else (1 if w in d0_set else (2 if w in adj0_set else 3)))
                )
                tr = cols0[col][:3]
                nd_l = [w for w in tr if w not in d0_set]
                do_l = [w for w in tr if w in d0_set]
                sw, cw = fa0(nd_l[0], (nd_l[1:] + do_l)[0], (nd_l[1:] + do_l)[1])
                cols0[col] = [sw] + cols0[col][3:]
                cols0[col + 1].append(cw)
        kept0 = {a0_map[0, 1], q14}
        xb2_0 = []
        for col in range(3, 16):
            if col == 14:
                n2b[14] = q14
                rem_w = [w for w in cols0[14] if w != q14]
            else:
                sinks = [
                    w
                    for w in cols0[col]
                    if (w not in d0_set)
                    and (w not in used0)
                    and (w not in kept0)
                    and (w not in adj0_set)
                ]
                if sinks:
                    kw = sinks[0]
                    n2b[col] = kw
                    kept0.add(kw)
                    rem_w = [w for w in cols0[col] if w != kw]
                else:
                    qw = b.qubit()
                    b.cx(cols0[col][0], qw)
                    n2b[col] = qw
                    rem_w = cols0[col][1:]
            xb2_0.append(rem_w[0] if rem_w else None)
        radd(n2b[3:16], xb2_0, False, PCAP)
        for c, x, y, z in reversed(fa0_log):
            if c in kept0:
                b.cx(y, x)
                b.cx(z, x)
            else:
                b.cx(y, x)
                b.cx(z, y)
                b.cx(z, c)
                b.and_release(c, x, y)
                b.cx(z, y)
                b.cx(z, x)
        for k in [6, 5, 4, 3, 2]:
            b.cx(a0_map[k - 1, k], D0[k])
        b.cx(D0[1], a0_map[0, 1])
        n2b[2] = a0_map[0, 1]
        for w, u, v in reversed(a0_list):
            if w not in kept0:
                b.and_release(w, u, v)

        sg1 = _diff_ax(1)
        sg2 = _diff_ax(2)
        SGN = [sg0, sg1, sg2]
        b.claim("sign", SGN)
        dx0, dy0, dz0 = RI[0][0], RI[1][0], RI[2][0]
        n2b[0] = b.qubit()
        b.cx(dx0, n2b[0])
        b.cx(dy0, n2b[0])
        b.cx(dz0, n2b[0])
        b.cx(dz0, dx0)
        b.cx(dz0, dy0)
        n2b[1] = b.and_compute(dx0, dy0)
        b.cx(dz0, n2b[1])
        b.cx(dz0, dy0)
        b.cx(dz0, dx0)

        _MSQ_AX12 = b.checkpoint()

        def emit_3group_ax(D, cur_len):
            aks = []
            for k in range(1, 8):
                ak = b.and_compute(D[k - 1], D[k])
                aks.append((ak, D[k - 1], D[k]))
            xb1 = []
            for ak, _u, vk in aks:
                b.cx(ak, vk)
                xb1.extend([vk, ak])
            new_top = radd(n2b[2:cur_len], xb1, keep_top_carry=True)
            n2b[cur_len] = new_top
            cur_len += 1
            for ak, _u, vk in reversed(aks):
                b.cx(ak, vk)
            for ak, u, vk in reversed(aks):
                b.and_release(ak, u, vk)
            ap, ap_l = {}, []
            for i in range(8):
                for j in range(i + 2, 8):
                    w = b.and_compute(D[i], D[j])
                    ap[i, j] = w
                    ap_l.append((w, D[i], D[j]))
            fal = []

            def fas(x, y, z):
                b.cx(z, x)
                b.cx(z, y)
                c = b.and_compute(x, y)
                b.cx(z, c)
                b.cx(z, y)
                b.cx(y, x)
                fal.append((c, x, y, z))
                return x, c

            s7, c8 = fas(ap[0, 6], ap[1, 5], ap[2, 4])
            s8, c9 = fas(ap[0, 7], ap[1, 6], ap[2, 5])
            s9, c10 = fas(ap[1, 7], ap[2, 6], ap[3, 5])
            s10, c11 = fas(ap[2, 7], ap[3, 6], c10)
            s11, c12 = fas(ap[3, 7], ap[4, 6], c11)
            radd(
                n2b[3:cur_len],
                [ap[0, 2], ap[0, 3], ap[0, 4], ap[0, 5], s7, s8, s9, s10, s11, ap[4, 7], ap[5, 7]],
                False,
                PCAP,
            )
            radd(n2b[5:cur_len], [ap[1, 3], ap[1, 4], None, c8, c9, None, None, c12], False, PCAP)
            for c, x, y, z in reversed(fal):
                b.cx(y, x)
                b.cx(z, y)
                b.cx(z, c)
                b.and_release(c, x, y)
                b.cx(z, y)
                b.cx(z, x)
            for w, u, v in reversed(ap_l):
                b.and_release(w, u, v)
            return cur_len

        cl = emit_3group_ax(RI[1], 16)
        cl = emit_3group_ax(RI[2], cl)
        b.claim("n2", n2b)

    _MNORM = b.checkpoint()
    ereg = [None] * 4
    with b.phase("normalize"):
        b.cx(n2b[17], n2b[16])
        for t in range(10, 17):
            b.x(n2b[t])
        lad8 = [b.and_compute(n2b[16], n2b[15])]
        for q in [n2b[14], n2b[13], n2b[12], n2b[11], n2b[10]]:
            lad8.append(b.and_compute(lad8[-1], q))
        ereg[3] = lad8.pop()
        for i in range(len(lad8) - 1, -1, -1):
            b.and_release(lad8[i], n2b[16] if i == 0 else lad8[i - 1], n2b[15 - i])
        for t in range(10, 17):
            b.x(n2b[t])
        b.cx(n2b[17], n2b[16])
        for i in reversed(range(0, 10)):
            b.cswap(ereg[3], n2b[i], n2b[i + 8])
        for t in range(14, 18):
            b.x(n2b[t])
        l4_0 = b.and_compute(n2b[17], n2b[16])
        l4_1 = b.and_compute(l4_0, n2b[15])
        ereg[2] = b.and_compute(l4_1, n2b[14])
        b.and_release(l4_1, l4_0, n2b[15])
        b.and_release(l4_0, n2b[17], n2b[16])
        for t in range(14, 18):
            b.x(n2b[t])
        for i in reversed(range(0, 14)):
            b.cswap(ereg[2], n2b[i], n2b[i + 4])
        ereg[1] = b.and_compute(n2b[17], n2b[16], pol=(False, False))
        for i in reversed(range(RL - 3, 16)):
            b.cswap(ereg[1], n2b[i], n2b[i + 2])
        ereg[0] = b.qubit()
        b.x(n2b[17])
        b.cx(n2b[17], ereg[0])
        b.x(n2b[17])
        for i in reversed(range(RL - 1, 17)):
            b.cswap(ereg[0], n2b[i], n2b[i + 1])
        b.claim("exp-flag", ereg)

    _MQROM = b.checkpoint()

    def mkb(bw):
        k = len(bw)
        ws = [None] * (1 << k)
        rels = []
        for t in range(k):
            ws[1 << t] = bw[t]
        for mm in range(1, 1 << k):
            if mm & (mm - 1):
                lb = mm & -mm
                rest = mm ^ lb
                w = b.and_compute(ws[rest], ws[lb])
                ws[mm] = w
                rels.append((w, ws[rest], ws[lb]))
        return ws, rels

    with b.phase("qrom"):
        slope = [b.qubit() for _ in range(SW)]
        sreg_init = [b.qubit() for _ in range(SREG_W)]
        b.claim("slope", slope)
        b.claim("intercept", sreg_init)
        tmp_lo = [b.qubit() for _ in range(K_TMP)]
        addr_bits = [ereg[0]] + [n2b[16 - i] for i in range(A)]
        tmp_word_tbl = [0] * 64
        for h in range(64):
            if not IS_CH6[h]:
                g_ev = (G0F[2 * h] - HBIT) >> 1
                g_od = (G0F[2 * h + 1] - HBIT) >> 1
                diff_9 = ((g_ev ^ g_od) >> 1) & 0x1FF
                tmp_word_tbl[h] = diff_9 | (BG_TBL[h] << 9) | (DS_TBL[h] << 10)

        def walk_q64(flag, depth, prefix):
            if depth == 6:
                h = prefix
                g_ev = (G0F[2 * h] - HBIT) >> 1
                sl_ev = SLF[2 * h]
                xor_word(b, flag, g_ev, sreg_init)
                xor_word(b, flag, sl_ev, slope)
                if IS_CH6[h]:
                    g_od = (G0F[2 * h + 1] - HBIT) >> 1
                    sl_od = SLF[2 * h + 1]
                    ch6 = b.and_compute(flag, addr_bits[6])
                    xor_word(b, ch6, g_ev ^ g_od, sreg_init)
                    xor_word(b, ch6, sl_ev ^ sl_od, slope)
                    b.and_release(ch6, flag, addr_bits[6])
                else:
                    xor_word(b, flag, tmp_word_tbl[h], tmp_lo)
                return
            bq = addr_bits[depth]
            ch = b.and_compute(flag, bq)
            walk_q64(ch, depth + 1, 2 * prefix + 1)
            b.cx(flag, ch)
            walk_q64(ch, depth + 1, 2 * prefix)
            b.cx(flag, ch)
            b.and_release(ch, flag, bq)

        b.x(ereg[0])
        walk_q64(ereg[0], 1, 1)
        b.x(ereg[0])
        walk_q64(ereg[0], 1, 0)
        for j in range(9):
            b.ccx(addr_bits[6], tmp_lo[j], sreg_init[1 + j])
        bw = b.and_compute(addr_bits[6], tmp_lo[9])
        for q in sreg_init[10:14]:
            b.x(q)
        radd(sreg_init[10:14], [bw])
        for q in sreg_init[10:14]:
            b.x(q)
        b.and_release(bw, addr_bits[6], tmp_lo[9])
        sw_q = b.and_compute(addr_bits[6], tmp_lo[10])
        for q in slope[0:4]:
            b.x(q)
        radd(slope[0:4], [sw_q])
        for q in slope[0:4]:
            b.x(q)
        b.and_release(sw_q, addr_bits[6], tmp_lo[10])
        m_t = [None] * K_TMP
        for j in reversed(range(K_TMP)):
            m_t[j] = b.hmr(tmp_lo[j])
            b.recycle(tmp_lo[j])
        anf6 = list(tmp_word_tbl)
        for bit in range(6):
            st = 1 << bit
            for m in range(64):
                if m & st:
                    anf6[m] ^= anf6[m ^ st]
        b.x(ereg[0])
        wl3, rl3 = mkb([n2b[12], n2b[13], n2b[14]])
        wh3, rh3 = mkb([n2b[15], n2b[16], ereg[0]])
        for mh in range(8):
            for ml in range(8):
                val = anf6[(mh << 3) | ml]
                if val == 0:
                    continue
                cd = None
                for j in range(K_TMP):
                    if (val >> j) & 1:
                        cd = m_t[j] if cd is None else (cd ^ m_t[j])
                if mh == 0 and ml == 0:
                    b.neg(cond=cd)
                elif mh == 0:
                    b.z(wl3[ml], cond=cd)
                elif ml == 0:
                    b.z(wh3[mh], cond=cd)
                else:
                    b.cz(wl3[ml], wh3[mh], cond=cd)
        for w, u, v in reversed(rh3):
            b.and_release(w, u, v)
        for w, u, v in reversed(rl3):
            b.and_release(w, u, v)
        b.x(ereg[0])

    T_sub = sreg_init[1:]
    rem = [n2b[RL + i] for i in range(R)]
    pairs2 = [(slope[0], None)] + [(slope[c] if c < SW else None, slope[c - 1]) for c in range(1, SW + 1)]
    pairs1 = [(slope[c + 2] if c + 2 < SW else None, slope[c + 1]) for c in range(SW - 1)]
    pairs0 = [(slope[c + 4] if c + 4 < SW else None, slope[c + 3]) for c in range(SW - 3)]

    with b.phase("mulsub"):
        b.x(rem[5])
        b.cx(rem[4], rem[3])
        b.cx(rem[5], rem[4])
        m2_2 = b.and_compute(rem[3], rem[4], pol=(False, True))
        cols2, _ = _chained_booth_opt(b, rem[3], m2_2, pairs2, neg=rem[5])
        b.and_release(m2_2, rem[3], rem[4], pol=(False, True))
        b.cx(rem[5], rem[4])
        b.cx(rem[4], rem[3])
        p8 = b.qubit()
        b.cx(rem[5], p8)
        prod = list(cols2) + [p8]
        b.x(rem[5])
        b.claim("prod", prod)

        b.cx(rem[2], rem[1])
        b.cx(rem[3], rem[2])
        m2_1 = b.and_compute(rem[1], rem[2], pol=(False, True))
        cols1, reps1 = _chained_booth_opt(b, rem[1], m2_1, pairs1, neg=rem[3])
        b.and_release(m2_1, rem[1], rem[2], pol=(False, True))
        free1 = PCAP - b.active_qubits
        gl1 = min(len(cols1), max(1, free1 - max(0, PW - len(cols1) - 2)))
        _add_opt(b, prod, cols1, neg=rem[3], gl=gl1)
        m2_1 = b.and_compute(rem[1], rem[2], pol=(False, True))
        booth_columns_release(b, cols1, reps1, neg=rem[3])
        b.and_release(m2_1, rem[1], rem[2], pol=(False, True))
        b.cx(rem[3], rem[2])
        b.cx(rem[2], rem[1])

        m2_0 = b.and_compute(rem[0], rem[1], pol=(False, True))
        cols0_b, reps0_b = _chained_booth_opt(b, rem[0], m2_0, pairs0, neg=rem[1])
        b.and_release(m2_0, rem[0], rem[1], pol=(False, True))
        free0 = PCAP - b.active_qubits
        gl0 = min(len(cols0_b), max(1, free0 - max(0, PW - len(cols0_b) - 2)))
        _add_opt(b, prod, cols0_b, neg=rem[1], gl=gl0)
        m2_0 = b.and_compute(rem[0], rem[1], pol=(False, True))
        booth_columns_release(b, cols0_b, reps0_b, neg=rem[1])
        b.and_release(m2_0, rem[0], rem[1], pol=(False, True))

        for q in T_sub:
            b.x(q)
        free_s = PCAP - b.active_qubits
        tail_sg1 = 1 + max(0, len(T_sub) - PW - 2)
        gl_s = min(PW - 1, max(1, free_s - tail_sg1))
        _add_opt(b, T_sub, prod, gl=gl_s, signed_a=True)
        for q in T_sub:
            b.x(q)

        msb_w = b.qubit()
        b.claim("widen_msb", [msb_w])
        b.x(msb_w)
        sreg = [None] + list(sreg_init) + [msb_w]

    _MPATCH = b.checkpoint()
    with b.phase("patch"):
        e4 = n2b[17]
        b.x(e4)
        t3f = b.and_compute(e4, n2b[15])
        xor_word(b, t3f, XB_C >> 1, sreg[1:GW])
        b.and_release(t3f, e4, n2b[15])
        t3c = b.and_compute(e4, n2b[16])
        xor_word(b, t3c, XC_C >> 1, sreg[1:GW])
        b.and_release(t3c, e4, n2b[16])
        xor_word(b, e4, XE_C >> 1, sreg[1:GW])
        b.x(e4)

    _MSHIFT = b.checkpoint()
    shift_new = []
    with b.phase("shift"):
        for s_amt, jz, lim in [(1, 1, GW), (2, 2, GW + 1)]:
            fq = ereg[jz]
            top_cur, new_top = len(sreg), lim + s_amt
            sreg.extend([None] * (new_top - top_cur))
            for p in reversed(range(lim)):
                if p + s_amt >= top_cur:
                    w = b.and_compute(fq, sreg[p])
                    b.cx(w, sreg[p])
                    sreg[p + s_amt] = w
                    shift_new.append(w)
                elif p == 0 and s_amt == 1:
                    s0_w = b.and_compute(fq, sreg[1], pol=(True, False))
                    b.cx(s0_w, sreg[1])
                    b.x(s0_w)
                    sreg[0] = s0_w
                else:
                    b.cswap(fq, sreg[p + s_amt], sreg[p])
        fq3 = ereg[3]
        top_cur = len(sreg)
        sreg.extend([None] * 4)
        for p in [20, 16, 12, 8, 4, 0]:
            if p + 4 >= top_cur:
                w = b.and_compute(fq3, sreg[p])
                b.cx(w, sreg[p])
                sreg[p + 4] = w
                shift_new.append(w)
            else:
                b.cswap(fq3, sreg[p + 4], sreg[p])
        a12 = b.and_compute(ereg[1], ereg[2], pol=(False, False))
        b.x(ereg[3])
        b.ccx(a12, ereg[3], sreg[0])
        b.x(ereg[3])
        b.and_release(a12, ereg[1], ereg[2], pol=(False, False))
        b.recycle(sreg[0])
        sreg[0] = None
        for p in reversed(range(21)):
            if p % 4 == 0:
                continue
            if p + 4 >= top_cur:
                w = b.and_compute(fq3, sreg[p])
                b.cx(w, sreg[p])
                sreg[p + 4] = w
                shift_new.append(w)
            else:
                b.cswap(fq3, sreg[p + 4], sreg[p])
        b.claim("shift_ext", shift_new)

    _MFWD = b.checkpoint()
    with b.phase("accumulate"):
        b.x(n2b[17])
        A_acc = sreg[2:25] + [n2b[17]]
        T_acc, cout_acc, cin_acc = KQ[0:24], KQ[24], sreg[1]
        gl_a = min(24, max(0, PCAP - b.active_qubits))
        recs_a, ca = [], cin_acc
        for i in range(gl_a):
            ai, bi = T_acc[i], A_acc[i]
            b.cx(ca, ai)
            b.cx(ca, bi)
            t = b.and_compute(ai, bi)
            b.cx(ca, t)
            recs_a.append((t, ai, bi, ca))
            ca = t
        cdkm_add_co(b, A_acc[gl_a:], T_acc[gl_a:], cout_acc, ca)
        for t, ai, bi, cp in reversed(recs_a):
            b.cx(cp, t)
            b.and_release(t, ai, bi)
            b.cx(cp, bi)
            b.cx(bi, ai)
        b.x(n2b[17])

    with b.phase("un-shift"):
        b.release("shift_ext", shift_new)
        b.mirror(_MSHIFT, until=_MFWD)
    with b.phase("un-patch"):
        b.mirror(_MPATCH, until=_MSHIFT)

    with b.phase("un-mulsub"):
        b.x(msb_w)
        b.release("widen_msb", [msb_w])
        b.recycle(msb_w)
        free_s = PCAP - b.active_qubits
        tail_sg1 = 1 + max(0, len(T_sub) - PW - 2)
        gl_s = min(PW - 1, max(1, free_s - tail_sg1))
        _add_opt(b, T_sub, prod, gl=gl_s, signed_a=True)

        for q in prod:
            b.x(q)
        m2_0 = b.and_compute(rem[0], rem[1], pol=(False, True))
        cols0_b, reps0_b = _chained_booth_opt(b, rem[0], m2_0, pairs0, neg=rem[1])
        b.and_release(m2_0, rem[0], rem[1], pol=(False, True))
        free0 = PCAP - b.active_qubits
        gl0 = min(len(cols0_b), max(1, free0 - max(0, PW - len(cols0_b) - 2)))
        _add_opt(b, prod, cols0_b, neg=rem[1], gl=gl0)
        m2_0 = b.and_compute(rem[0], rem[1], pol=(False, True))
        booth_columns_release(b, cols0_b, reps0_b, neg=rem[1])
        b.and_release(m2_0, rem[0], rem[1], pol=(False, True))

        b.cx(rem[2], rem[1])
        b.cx(rem[3], rem[2])
        m2_1 = b.and_compute(rem[1], rem[2], pol=(False, True))
        cols1, reps1 = _chained_booth_opt(b, rem[1], m2_1, pairs1, neg=rem[3])
        b.and_release(m2_1, rem[1], rem[2], pol=(False, True))
        free1 = PCAP - b.active_qubits
        gl1 = min(len(cols1), max(1, free1 - max(0, PW - len(cols1) - 2)))
        _add_opt(b, prod, cols1, neg=rem[3], gl=gl1)
        m2_1 = b.and_compute(rem[1], rem[2], pol=(False, True))
        booth_columns_release(b, cols1, reps1, neg=rem[3])
        b.and_release(m2_1, rem[1], rem[2], pol=(False, True))
        b.cx(rem[3], rem[2])
        b.cx(rem[2], rem[1])
        for q in prod:
            b.x(q)

        b.release("prod", prod)
        b.x(rem[5])
        b.cx(rem[5], p8)
        b.recycle(p8)
        b.cx(rem[4], rem[3])
        b.cx(rem[5], rem[4])
        m2_2 = b.and_compute(rem[3], rem[4], pol=(False, True))
        reps2 = [[(rem[3], pairs2[0][0])]] + [
            [(rem[3], va)] + ([(m2_2, vb)] if vb is not None else [])
            if va is not None
            else [(m2_2, vb)]
            for va, vb in pairs2[1:]
        ]
        booth_columns_release(b, prod[:8], reps2, neg=rem[5])
        b.and_release(m2_2, rem[3], rem[4], pol=(False, True))
        b.cx(rem[5], rem[4])
        b.cx(rem[4], rem[3])
        b.x(rem[5])

    with b.phase("un-qrom"):
        b.release("intercept", sreg_init)
        b.release("slope", slope)
        m_sr = [None] * SREG_W
        m_sl = [None] * SW
        for j in reversed(range(SREG_W)):
            m_sr[j] = b.hmr(sreg_init[j])
            b.recycle(sreg_init[j])
        for j in reversed(range(SW)):
            m_sl[j] = b.hmr(slope[j])
            b.recycle(slope[j])
        anf = [((G0F[f] - HBIT) >> 1) | (SLF[f] << SREG_W) for f in range(NF)]
        for bit in range(7):
            st = 1 << bit
            for m in range(NF):
                if m & st:
                    anf[m] ^= anf[m ^ st]
        all_m = m_sr + m_sl
        nb = SREG_W + SW

        def ox(val):
            if val == 0:
                return None
            acc = None
            for j in range(nb):
                if (val >> j) & 1:
                    acc = all_m[j] if acc is None else (acc ^ all_m[j])
            return acc

        b.x(ereg[0])
        w_lo, r_lo = mkb([n2b[11], n2b[12], n2b[13], n2b[14]])
        w_hi, r_hi = mkb([n2b[15], n2b[16], ereg[0]])
        for mh in range(8):
            for ml in range(16):
                cd = ox(anf[(mh << 4) | ml])
                if cd is None:
                    continue
                if mh == 0 and ml == 0:
                    b.neg(cond=cd)
                elif mh == 0:
                    b.z(w_lo[ml], cond=cd)
                elif ml == 0:
                    b.z(w_hi[mh], cond=cd)
                else:
                    b.cz(w_lo[ml], w_hi[mh], cond=cd)
        for w, u, v in reversed(r_hi):
            b.and_release(w, u, v)
        for w, u, v in reversed(r_lo):
            b.and_release(w, u, v)
        b.x(ereg[0])

    with b.phase("un-normalize"):
        b.release("exp-flag", ereg)
        b.mirror(_MNORM, until=_MQROM)

    def _undiff_ax(ax):
        riq, rjq, sg = RI[ax], RJ[ax], SGN[ax]
        for q in riq:
            b.x(q)
        radd(riq, [sg])
        for q in riq:
            b.x(q)
        for q in riq:
            b.cx(sg, q)
        radd_release_top_carry(riq, rjq, sg)

    with b.phase("un-squarer"):
        b.release("n2", n2b)
        b.mirror(_MSQ_AX12, until=_MNORM)
        dx0, dy0, dz0 = RI[0][0], RI[1][0], RI[2][0]
        b.cx(dz0, dx0)
        b.cx(dz0, dy0)
        b.cx(dz0, n2b[1])
        b.and_release(n2b[1], dx0, dy0)
        b.cx(dz0, dy0)
        b.cx(dz0, dx0)
        b.cx(dz0, n2b[0])
        b.cx(dy0, n2b[0])
        b.cx(dx0, n2b[0])
        b.recycle(n2b[0])
        b.release("sign", SGN)
        _undiff_ax(2)
        _undiff_ax(1)
        m_dx2 = [None] * 14
        for j in reversed(range(14)):
            m_dx2[j] = b.hmr(n2b[2 + j])
            b.recycle(n2b[2 + j])
        w_dlo, r_dlo = mkb(RI[0][0:4])
        w_dhi, r_dhi = mkb(RI[0][4:8])
        for mh in range(16):
            for ml in range(16):
                val = ANF_DX2[(mh << 4) | ml]
                if val == 0:
                    continue
                cd = None
                for j in range(14):
                    if (val >> j) & 1:
                        cd = m_dx2[j] if cd is None else (cd ^ m_dx2[j])
                if mh == 0 and ml == 0:
                    b.neg(cond=cd)
                elif mh == 0:
                    b.z(w_dlo[ml], cond=cd)
                elif ml == 0:
                    b.z(w_dhi[mh], cond=cd)
                else:
                    b.cz(w_dlo[ml], w_dhi[mh], cond=cd)
        for w, u, v in reversed(r_dhi):
            b.and_release(w, u, v)
        for w, u, v in reversed(r_dlo):
            b.and_release(w, u, v)

    with b.phase("un-diffs"):
        _undiff_ax(0)

    return b, RI, RJ, KQ, n2b


if __name__ == "__main__":
    b, RI, RJ, KQ, n2b = build()
    assert_metrics(b, __file__)
    emit_and_report(b)
