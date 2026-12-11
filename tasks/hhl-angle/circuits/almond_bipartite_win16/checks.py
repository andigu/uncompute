#!/usr/bin/env python3
"""Exhaustive verification suite for hhl-angle/circuits/almond_bipartite_win16.

Performs two independent exhaustive checks over the entire 2,031,616-input domain
X in [2^16, 2^21 - 1]:
  1. Algebraic table & WIN16 window certification across all 353 dyadic leaves in
     constants.json (disjoint coverage, per-prefix WIN16 no-borrow bound, v >= 0
     after 2^14 bias subtraction, and worst-case error <= 429 ULP).
  2. Exhaustive op-stream execution of sibling ``circuit.ops.xz`` via
     ``uncompute.evalcore.protocol.run_task`` across 6 passes totaling 12,189,696 shots:
     mixed k, wrap-around k = 2^33 - 1, and accumulator carry boundaries near
     0, 2^30, 2^31, and 2^32.
"""

import argparse
import json
import lzma
import os
import pathlib
import sys
import tempfile

import numpy as np

CIRCUIT_DIR = pathlib.Path(__file__).resolve().parent
TASK_DIR = CIRCUIT_DIR.parents[1]
REPO_ROOT = CIRCUIT_DIR.parents[3]
sys.path.insert(0, str(REPO_ROOT))

from uncompute.evalcore import TestCase
from uncompute.evalcore.protocol import ops_hash, run_task
from uncompute.testing import load_module

g = load_module(TASK_DIR / "grader.py", "hhl_grader")

TOTAL_X = g.X_MAX - g.X_MIN + 1  # 2,031,616


def _booth_digits(val, n_rows):
    ds = []
    for s in range(n_rows):
        b_m = ((val >> (2 * s - 1)) & 1) if s > 0 else 0
        b_0 = (val >> (2 * s)) & 1
        b_p = (val >> (2 * s + 1)) & 1
        ds.append(b_m + b_0 - 2 * b_p)
    return ds


def certify_table():
    const = json.loads((CIRCUIT_DIR / "constants.json").read_text())
    cfg = const["cfg"]
    tab = const["leaves"]
    ndn, guard, rprod, g1w = cfg["NDN"], cfg["GUARD"], cfg["RPROD"], cfg["G1W"]
    tau, rq, g2w, j0, c0d, qcap = cfg["TAU"], cfg["RQ"], cfg["G2W"], cfg["J0"], cfg["C0DROP"], cfg["QCAP"]
    b4, vord = cfg["B4"], cfg["VORD"]
    win_mode = cfg.get("WIN_MODE", "all_w16")
    assert win_mode == "all_w16" and len(b4) == 7 and sorted(vord) == [0, 1, 2]

    vw = g1w + guard
    bias = 1 << qcap
    win16 = 1 << (qcap + 2)
    sig = [b4[t] + rprod - j0 - 2 * t for t in range(7)]

    xs_all = np.arange(g.X_MIN, g.X_MAX + 1, dtype=np.int64)
    ff_all = np.array([g.ideal_h(int(x)) for x in xs_all], dtype=np.int64)

    def q_row(dn, e, s):
        if e == 0:
            return np.zeros_like(dn)
        dq = dn >> tau
        return np.sign(e) * ((dq << (2 * s + (abs(e) == 2))) >> rq)

    def model_P(dn, v):
        y = dn >> j0
        out = np.zeros_like(dn)
        for t in range(7):
            ya = (y >> (2 * t - 1)) & 1 if t > 0 else np.zeros_like(y)
            yb = (y >> (2 * t)) & 1
            yc = (y >> (2 * t + 1)) & 1
            d = ya + yb - 2 * yc
            a1 = (v >> sig[t]) << b4[t]
            a2 = (v >> (sig[t] - 1)) << b4[t]
            out = out + np.sign(d) * np.where(np.abs(d) == 2, a2, a1)
        return out

    addend = np.zeros(TOTAL_X, dtype=np.int64)
    cover = np.zeros(TOTAL_X, dtype=bool)
    worst = 0
    worst_x = -1
    leaves = list(
        zip(tab["lo"], tab["bb"], tab["g0"], tab["g1"], tab["g2"], tab["sh"])
    )
    for lo, bb, g0, g1, g2, shv in leaves:
        lo, bb, g0, g1, g2, shv = map(int, (lo, bb, g0, g1, g2, shv))
        assert bb >= 8 and lo % (1 << bb) == 0, (lo, bb)
        w = 1 << bb
        sh = ndn - bb
        assert shv == sh and 0 <= sh <= 7
        assert g0 % (1 << c0d) == 0 and 0 <= g0 < (1 << 32)
        assert 0 <= g2 < (1 << g2w)
        i0 = lo - g.X_MIN
        xs = xs_all[i0 : i0 + w]
        fixed = (lo & ((1 << ndn) - 1)) >> bb
        dn = (((xs & (w - 1)) << sh) | fixed).astype(np.int64)
        assert not cover[i0 : i0 + w].any(), "leaf overlap"
        cover[i0 : i0 + w] = True

        v_init = (g1 + (bias >> guard)) << guard
        block_lo = v_init % win16
        ee = _booth_digits(g2, 3)
        sp = np.zeros_like(dn)
        for s in vord:
            sp = sp + q_row(dn, ee[s], s)
            assert int(sp.max()) <= block_lo and int(sp.min()) > block_lo - win16, (lo, bb, s)
        v_after = v_init - sp
        assert int(v_after.min()) >= bias and int(v_after.max()) < (1 << vw)
        v = v_after - bias
        assert int(v.min()) >= 0 and int(v.max()) < (1 << vw) - bias

        addend[i0 : i0 + w] = (np.int64(g0) - model_P(dn, v)) % g.MOD
        err = np.abs(
            np.mod(addend[i0 : i0 + w] - ff_all[i0 : i0 + w] + (1 << 32), g.MOD) - (1 << 32)
        )
        m_err = int(err.max())
        if m_err > worst:
            worst = m_err
            worst_x = int(xs[int(np.argmax(err))])

    assert cover.all(), "partition gap"
    assert worst <= g.EPS, f"worst ULP error {worst} > {g.EPS}"
    print(
        f"table_certified: leaves={len(leaves)} domain={TOTAL_X:,} "
        f"worst_ulp={worst} (band={g.EPS}) at X={worst_x}",
        flush=True,
    )


class ExhaustiveHhlMixed(g.HhlAngle):
    name = "hhl-angle-exhaustive-mixed"
    seed_domain = b"hhl-angle-exhaustive-mixed"
    num_tests = TOTAL_X

    def gen_test_indexed(self, shot, xof):
        xpat = g.X_MIN + shot
        k = ((shot * 0x9E3779B97F4A7C15 + 0x123456789) >> 31) & g.MASK33
        return TestCase(
            inputs=[xpat, k],
            expected=[xpat, g.ideal_k_out(xpat, k)],
            expected_phase=False,
        )


class ExhaustiveHhlWrap(g.HhlAngle):
    name = "hhl-angle-exhaustive-wrap"
    seed_domain = b"hhl-angle-exhaustive-wrap"
    num_tests = TOTAL_X

    def gen_test_indexed(self, shot, xof):
        xpat = g.X_MIN + shot
        k = g.MASK33
        return TestCase(
            inputs=[xpat, k],
            expected=[xpat, g.ideal_k_out(xpat, k)],
            expected_phase=False,
        )


def _make_boundary_cls(label_sfx, b_val):
    class ExhaustiveHhlBoundary(g.HhlAngle):
        name = f"hhl-angle-boundary-{label_sfx}"
        seed_domain = f"hhl-angle-boundary-{label_sfx}".encode()
        num_tests = TOTAL_X

        def gen_test_indexed(self, shot, xof):
            xpat = g.X_MIN + shot
            k = (b_val + ((xpat * 2654435761) & 255) - 128 - g.ideal_h(xpat)) & g.MASK33
            return TestCase(
                inputs=[xpat, k],
                expected=[xpat, g.ideal_k_out(xpat, k)],
                expected_phase=False,
            )

    return ExhaustiveHhlBoundary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=os.cpu_count() or 8)
    args = parser.parse_args()

    certify_table()

    xz_path = CIRCUIT_DIR / "circuit.ops.xz"
    if not xz_path.exists():
        raise FileNotFoundError(
            f"missing {xz_path}; run tools/certify.py hhl-angle first"
        )

    passes = [
        ("pass1_mixed_k", ExhaustiveHhlMixed),
        ("pass2_wrap_k", ExhaustiveHhlWrap),
        ("pass3_boundary_0", _make_boundary_cls("0", 0)),
        ("pass4_boundary_2_30", _make_boundary_cls("2_30", 1 << 30)),
        ("pass5_boundary_2_31", _make_boundary_cls("2_31", 1 << 31)),
        ("pass6_boundary_2_32", _make_boundary_cls("2_32", 1 << 32)),
    ]

    total_shots = 0
    results = {}
    with tempfile.TemporaryDirectory() as td:
        ops_path = pathlib.Path(td) / "circuit.ops"
        with lzma.open(xz_path, "rb") as src, open(ops_path, "wb") as dst:
            dst.write(src.read())
        h_ops = ops_hash(str(ops_path))

        for label, cls in passes:
            task = cls()
            eval_dir = pathlib.Path(td) / label
            eval_dir.mkdir(parents=True, exist_ok=True)
            with open(ops_path, "rb") as stream:
                rc, rep = run_task(
                    task,
                    str(TASK_DIR),
                    stream,
                    h_ops,
                    out_dir=str(eval_dir),
                    emit_json=False,
                    batch_shots=32768,
                    jobs=args.jobs,
                    stream_path=str(ops_path),
                )
            assert rc == 0 and rep["verdict"] == "OK", f"{label} FAILED: rc={rc} rep={rep}"
            assert rep["metrics"]["shots"] == TOTAL_X
            assert rep["counters"]["wrong_output_shots"] == 0
            assert rep["counters"]["wrong_sign_shots"] == 0
            assert rep["counters"]["dirty_qubits"] == 0
            assert rep["counters"]["failed_shots"] == 0
            shots = rep["metrics"]["shots"]
            total_shots += shots
            results[label] = {
                "verdict": rep["verdict"],
                "shots": shots,
                "toffoli": rep["metrics"]["toffoli"],
                "qubits": rep["metrics"]["qubits"],
                "tq_cost": rep["metrics"]["tq_cost"],
                "timing_s": round(rep["timing"]["total_s"], 3),
            }
            print(f"{label}: {json.dumps(results[label])}", flush=True)

    print(
        f"ALL PASSES OK: {len(passes)} passes, {total_shots:,} total shots, "
        f"0 wrong_output, 0 wrong_sign, 0 dirty_qubits, h_ops={h_ops.hex()}"
    )


if __name__ == "__main__":
    main()
