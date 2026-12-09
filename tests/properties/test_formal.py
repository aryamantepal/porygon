"""Z3 proofs and CrossHair runs. Strength of each claim is stated in its docstring and in docs/invariants.md."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest
import z3
from hypothesis import settings

ROOT = Path(__file__).resolve().parents[2]


def proved(*assumptions, goal) -> bool:
    """True when `assumptions` and not `goal` is unsatisfiable, i.e. `goal` follows."""
    solver = z3.Solver()
    solver.set("timeout", 60000)
    solver.add(*assumptions, z3.Not(goal))
    answer = solver.check()
    assert answer != z3.unknown, "Z3 gave up"
    return answer == z3.unsat


def test_q_update_stays_in_the_hull_of_q_and_reward_over_the_reals():
    """PROVED (Z3, real arithmetic): for alpha in (0, 1], Q + alpha(r - Q) lies between Q and r, hence in [lo, hi] whenever Q and r do.
    This is the algebra of retrieval.Policy.update; floating-point rounding is the next test."""
    q, r, alpha, lo, hi = z3.Reals("q r alpha lo hi")
    new = q + alpha * (r - q)
    domain = [0 < alpha, alpha <= 1]
    assert proved(*domain, goal=z3.And(new >= z3.If(q < r, q, r), new <= z3.If(q < r, r, q)))
    assert proved(*domain, lo <= q, q <= hi, lo <= r, r <= hi, goal=z3.And(lo <= new, new <= hi))


@pytest.mark.parametrize("exponent_bits, significand_bits", [(5, 11), pytest.param(8, 24, marks=pytest.mark.skipif(settings().max_examples < 1000, reason="about 20 s; runs under the thorough profile"))])
def test_q_update_with_rounding_never_leaves_0_1(exponent_bits, significand_bits):
    """PROVED (Z3, IEEE-754 with round-to-nearest-even, binary16 and binary32): with Q in [0, 1], r in {0, 1} and alpha in (0, 1], the computed
    `Q + alpha * (r - Q)` is in [0, 1] exactly, with no rounding slack. binary64 (what Python uses) is too big for Z3 to finish in a minute; it is
    property-tested in test_invariants.py instead (see docs/invariants.md for whether a longer Z3 run finished)."""
    fp = z3.FPSort(exponent_bits, significand_bits)
    rne = z3.RNE()
    q, alpha = z3.FPs("q alpha", fp)
    zero, one = z3.FPVal(0.0, fp), z3.FPVal(1.0, fp)
    domain = [z3.fpGEQ(q, zero), z3.fpLEQ(q, one), z3.fpGT(alpha, zero), z3.fpLEQ(alpha, one)]
    for reward in (zero, one):
        new = z3.fpAdd(rne, q, z3.fpMul(rne, alpha, z3.fpSub(rne, reward, q)))
        assert proved(*domain, goal=z3.And(z3.fpGEQ(new, zero), z3.fpLEQ(new, one)))


def test_retention_ordering_over_the_reals():
    """PROVED (Z3, real arithmetic) for the exponent of R = exp(-t/S): more time never raises -t/S, more strength never lowers it, so with exp
    increasing, retention falls with t and rises with S. Hence 'forgotten' (R < threshold, ln threshold < 0) once true stays true as t grows. exp itself is not
    modelled (Z3 has no transcendental functions); the exp-monotone step is a library fact, and test_invariants checks the float implementation."""
    t1, t2, s1, s2, log_threshold = z3.Reals("t1 t2 s1 s2 log_threshold")
    positive = [s1 > 0, s2 > 0, t1 >= 0, t2 >= 0]
    assert proved(*positive, t1 <= t2, goal=-t2 / s1 <= -t1 / s1)
    assert proved(*positive, s1 <= s2, goal=-t1 / s2 >= -t1 / s1)
    forgotten = lambda t, s: -t / s < log_threshold
    assert proved(*positive, t1 <= t2, forgotten(t1, s1), goal=forgotten(t2, s1))
    # a recall multiplies S by growth >= 1 and restarts t at 0: the exponent becomes 0, the maximum
    growth = z3.Real("growth")
    assert proved(*positive, growth >= 1, goal=-0 / (s1 * growth) >= -t1 / s1)


def test_press_counts_are_exact_for_pick_option():
    """PROVED (exhaustive over cursor and index in 0..40): pick_option presses |index - cursor| direction keys and one confirm."""
    from agents.harness.tools import pick_option
    from tests.properties.support import KEYS

    for cursor in range(41):
        for index in range(41):
            presses = list(pick_option(cursor, index, {"up": "UP", "down": "DOWN", "confirm": "A"}))
            assert len(presses) == abs(index - cursor) + 1
            assert presses[-1].key == "A" and {p.key for p in presses[:-1]} <= {"UP" if index < cursor else "DOWN"}


def test_crosshair_contracts():
    """BOUNDED-CHECKED (CrossHair, PEP 316 contracts in contracts.py over the real code): budget gate (steps, decisions, calls, tokens, level caps),
    default decision budget, the zero window, and the door-push order. No counterexample within the per-condition timeout (2 s here; 20 s under the thorough profile)."""
    timeout = 20 if settings().max_examples >= 1000 else 2
    done = subprocess.run(
        [sys.executable, "-m", "crosshair", "check", "--analysis_kind=PEP316", f"--per_condition_timeout={timeout}", "tests/properties/contracts.py"],
        cwd=ROOT, capture_output=True, text=True,
    )
    assert done.returncode == 0 and not done.stdout.strip(), done.stdout + done.stderr
