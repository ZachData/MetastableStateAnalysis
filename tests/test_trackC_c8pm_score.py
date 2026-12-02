"""P-SCH12's scorer (`trackC_writeup/c8pm_score.py`): synthetic readings only."""
import pytest

from trackC_writeup.c8pm_score import ScoreRefused, score

pytestmark = pytest.mark.pure  # the scorer reads a dict only

TAUS = ("9.61e-05", "0.0001", "0.0003")


def _reading(m, x, ok=True, R=2.0):
    def pair(c):
        return {"per_tau": {k: {"mean": c[0], "p": c[1], "ci": list(c[2]), "R": R} for k in TAUS}}
    return {"gated": list(TAUS), "pass": ok, "R_m": "label", "pairs": {"M": pair(m), "X": pair(x)},
            "registration": {"id": "P-SCH12"}, "code": "17a47dae5d3f",
            "inputs": {"split": "test", "code": "17a47dae5d3f"}}


BEYOND = (3.0, 1e-5, (2.5, 3.5))
WITHIN = (1.3, 1e-5, (1.0, 1.6))     # above zero, upper bound below R
WIDE = (2.0, 1e-5, (1.5, 2.5))       # straddles R
LATE = (-3.0, 1e-5, (-3.5, -2.5))    # 'B above, beyond' counts as falsifying


def test_verdicts():
    assert score(_reading(BEYOND, BEYOND))["verdict"] == "holds"
    assert score(_reading(BEYOND, WITHIN))["verdict"] == "falsified"   # one scale suffices
    assert score(_reading(WITHIN, WITHIN))["verdict"] == "falsified"
    assert score(_reading(LATE, BEYOND))["verdict"] == "falsified"
    assert score(_reading(BEYOND, WIDE))["verdict"] == "not decided"
    assert score(_reading(WIDE, WIDE))["verdict"] == "not decided"
    assert score(_reading(WITHIN, WITHIN, ok=False))["verdict"].startswith("not decided")


def test_strict_bounds_and_every_tau():
    r = _reading(WITHIN, BEYOND)
    r["pairs"]["M"]["per_tau"][TAUS[0]]["ci"] = [1.0, 2.0]      # upper bound == R at one τ: not below
    assert score(r)["verdict"] == "not decided"


def test_refuses_records_that_are_not_p_sch12s():
    """#411, finding 3: an empty or partial τ list, or another record, would otherwise score."""
    for edit in (lambda r: r.update(gated=[]),
                 lambda r: r.update(gated=[TAUS[0]]),
                 lambda r: r["pairs"]["X"]["per_tau"].pop(TAUS[2]),
                 lambda r: r["registration"].update(id="P-SCH11"),
                 lambda r: r["inputs"].update(split="val"),
                 lambda r: r.update(code="000000000000")):
        r = _reading(WITHIN, WITHIN)
        edit(r)
        with pytest.raises(ScoreRefused):
            score(r)
