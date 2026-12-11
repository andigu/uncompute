#!/usr/bin/env python3
"""Exhaustive verification suite for coulomb-potential/circuits/almond_anf_booth.

Verifies sibling ``circuit.ops.xz`` via ``uncompute.evalcore.protocol.run_task`` across
six deterministic full-domain passes totaling 18,173,585 shots:
  1. All 279,274 signed achievable squared-distance representatives at k = 0.
  2. All 279,274 signed achievable representatives at k = 2^25 - 1 (wrap-around).
  3-5. Carry-boundary sweeps near k + f(n2) = 0, 2^23, and 2^24 (mod 2^25).
  6. All 256^3 - 1 = 16,777,215 nonzero 3D coordinate offset triples (dx, dy, dz).
"""

import argparse
import json
import lzma
import os
import pathlib
import sys
import tempfile

CIRCUIT_DIR = pathlib.Path(__file__).resolve().parent
TASK_DIR = CIRCUIT_DIR.parents[1]
REPO_ROOT = CIRCUIT_DIR.parents[3]
sys.path.insert(0, str(REPO_ROOT))

from uncompute.evalcore import TestCase
from uncompute.evalcore.protocol import ops_hash, run_task
from uncompute.testing import load_module

g = load_module(TASK_DIR / "grader.py", "coulomb_grader")

ach_rep = {}
for dx in range(256):
    x2 = dx * dx
    for dy in range(dx, 256):
        s2 = x2 + dy * dy
        for dz in range(dy, 256):
            n2 = s2 + dz * dz
            if n2 > 0 and n2 not in ach_rep:
                ach_rep[n2] = (dx, dy, dz)

ACH_LIST = [ach_rep[n2] for n2 in sorted(ach_rep)]
assert len(ACH_LIST) == 139637


def _signed_case(shot):
    idx = shot >> 1
    neg = shot & 1
    dx, dy, dz = ACH_LIST[idx]
    if neg == 0:
        rx0, ry0, rz0 = 0, 0, 0
        rx1, ry1, rz1 = dx, dy, dz
    else:
        rx0, ry0, rz0 = 13, 27, 41
        rx1 = (rx0 + dz) & 255
        ry1 = (ry0 + dx) & 255
        rz1 = (rz0 + dy) & 255
        rx0, rx1 = rx1, rx0
        ry0, ry1 = ry1, ry0
        rz0, rz1 = rz1, rz0
    return rx0, ry0, rz0, rx1, ry1, rz1, dx * dx + dy * dy + dz * dz


def _make_ach_cls(label_sfx, k_fn):
    class ExhaustiveAch(g.CoulombPotential):
        name = f"coulomb-ach-{label_sfx}"
        seed_domain = f"coulomb-ach-{label_sfx}".encode()
        num_tests = len(ACH_LIST) * 2

        def gen_test_indexed(self, shot, xof):
            rx0, ry0, rz0, rx1, ry1, rz1, n2 = _signed_case(shot)
            k = k_fn(shot, n2)
            return TestCase(
                inputs=[rx0, ry0, rz0, rx1, ry1, rz1, k],
                expected=[rx0, ry0, rz0, rx1, ry1, rz1, (k + g.ideal_f(n2)) & g.MASK25],
                expected_phase=False,
            )

    return ExhaustiveAch


class ExhaustiveGrid3D(g.CoulombPotential):
    name = "coulomb-exhaustive-all-256cubed-diffs"
    seed_domain = b"coulomb-exhaustive-all-256cubed-diffs"
    num_tests = (1 << 24) - 1

    def gen_test_indexed(self, shot, xof):
        vec = shot + 1
        dx = vec & 255
        dy = (vec >> 8) & 255
        dz = (vec >> 16) & 255
        base_x = (shot * 73) & 255
        base_y = (shot * 137) & 255
        base_z = (shot * 197) & 255
        rjx = (base_x + dx) & 255
        rjy = (base_y + dy) & 255
        rjz = (base_z + dz) & 255
        sx = abs(base_x - rjx)
        sy = abs(base_y - rjy)
        sz = abs(base_z - rjz)
        n2 = sx * sx + sy * sy + sz * sz
        k = ((shot * 0x9E3779B97F4A7C15) >> 39) & g.MASK25
        return TestCase(
            inputs=[base_x, base_y, base_z, rjx, rjy, rjz, k],
            expected=[base_x, base_y, base_z, rjx, rjy, rjz, (k + g.ideal_f(n2)) & g.MASK25],
            expected_phase=False,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=os.cpu_count() or 8)
    args = parser.parse_args()

    xz_path = CIRCUIT_DIR / "circuit.ops.xz"
    if not xz_path.exists():
        raise FileNotFoundError(
            f"missing {xz_path}; run tools/certify.py coulomb-potential first"
        )

    passes = [
        ("pass1_ach_k0", _make_ach_cls("k0", lambda shot, n2: 0), 16384),
        ("pass2_ach_kwrap", _make_ach_cls("kwrap", lambda shot, n2: g.MASK25), 16384),
        (
            "pass3_ach_b0",
            _make_ach_cls(
                "b0",
                lambda shot, n2: (0 + ((shot * 2654435761) & 255) - 128 - g.ideal_f(n2))
                & g.MASK25,
            ),
            16384,
        ),
        (
            "pass4_ach_b2_23",
            _make_ach_cls(
                "b2_23",
                lambda shot, n2: ((1 << 23) + ((shot * 2654435761) & 255) - 128 - g.ideal_f(n2))
                & g.MASK25,
            ),
            16384,
        ),
        (
            "pass5_ach_b2_24",
            _make_ach_cls(
                "b2_24",
                lambda shot, n2: ((1 << 24) + ((shot * 2654435761) & 255) - 128 - g.ideal_f(n2))
                & g.MASK25,
            ),
            16384,
        ),
        ("pass6_all_16777215_3d_diffs", ExhaustiveGrid3D, 65536),
    ]

    total_shots = 0
    results = {}
    with tempfile.TemporaryDirectory() as td:
        ops_path = pathlib.Path(td) / "circuit.ops"
        with lzma.open(xz_path, "rb") as src, open(ops_path, "wb") as dst:
            dst.write(src.read())
        h_ops = ops_hash(str(ops_path))

        for label, cls, bs in passes:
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
                    batch_shots=bs,
                    jobs=args.jobs,
                    stream_path=str(ops_path),
                )
            assert rc == 0 and rep["verdict"] == "OK", f"{label} FAILED: rc={rc} rep={rep}"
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
