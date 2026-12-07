"""tools/gate_compare.py: meta and seconds ignored; floats to a relative tolerance; NaN equals NaN;
types, lengths and missing keys differ."""
import pytest

from tools.gate_compare import differences, main

pytestmark = pytest.mark.pure


def test_differences():
    a = {"meta": {"code": "x"}, "seconds": 5, "G1": {"pass": True, "P": [0.5, float("nan")], "n": 3}}
    assert differences(a, {**a, "meta": {"code": "y"}, "seconds": 9}) == []
    assert differences(a, {**a, "G1": {**a["G1"], "P": [0.5 + 1e-12, float("nan")]}}) == []
    assert differences(a, {**a, "G1": {**a["G1"], "P": [0.51, float("nan")]}}) == ["/G1/P[0]: 0.5 vs 0.51"]
    assert differences(a, {**a, "G1": {**a["G1"], "pass": False}})
    assert differences(a, {**a, "G1": {**a["G1"], "n": 3.0}})                 # type changes
    assert differences(a, {**a, "G1": {"pass": True, "P": [0.5], "n": 3}})    # length
    assert differences(a, {"G1": a["G1"]}) == []                              # meta/seconds only at top
    assert differences({"x": {"meta": 1}}, {"x": {"meta": 2}})


def test_main(tmp_path):
    import json
    p, q = tmp_path / "a.json", tmp_path / "b.json"
    p.write_text(json.dumps({"G0": {"pass": True}}))
    q.write_text(json.dumps({"G0": {"pass": False}}))
    assert main([str(p), str(p)]) == 0 and main([str(p), str(q)]) == 1
