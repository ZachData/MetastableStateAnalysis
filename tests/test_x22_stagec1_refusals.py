"""trackC_writeup/x22_stagec1.py: the reuse checks refuse, and `read` writes nothing without the known answer.
Added after the run (/challenge-pr on #498, second pass: "the producer's refusals are untested"); the module is not
edited, since its fingerprint is in the records `status-C.md` cites. A missing re-trained `intact_s1` makes `read`
fail with a TypeError rather than a Refused: it fails closed (no reading written), which the last test pins."""
import json

import pytest

from core.record_load import RecordStale, sha256_file
from trackC_writeup import x22_stagec1 as s

pytestmark = pytest.mark.pure

REFUSED = (s.x19t.Refused, RecordStale)


def _old_tree(tmp_path, monkeypatch, *, passed=True, gate_code=s.OLD_CODE, record_code=s.OLD_CODE):
    """A fake stage C tree: a gate, and one record per reused arm and seed."""
    monkeypatch.setattr(s, "OLD", tmp_path)
    monkeypatch.setattr(s.c0, "code_sha", lambda: s.OLD_CODE)
    gate = tmp_path / "reading_gate.json"
    gate.write_text(json.dumps({"pass": passed, "code": gate_code}))
    monkeypatch.setattr(s, "OLD_GATE_SHA", sha256_file(gate))
    (tmp_path / "runs").mkdir()
    for arm in s.REUSED:
        for seed in s.c0.ARMS[arm][1]:
            (tmp_path / "runs" / f"{arm}_s{seed}.json").write_text(
                json.dumps({"code": record_code, "alpha": None, "arm": arm, "seed": seed}))


def test_a_good_tree_is_accepted(tmp_path, monkeypatch):
    _old_tree(tmp_path, monkeypatch)
    out = s.old_records()
    assert set(out) == set(s.REUSED) and all(out[a] for a in s.REUSED)


def test_other_stage_c_code_is_refused(tmp_path, monkeypatch):
    _old_tree(tmp_path, monkeypatch)
    monkeypatch.setattr(s.c0, "code_sha", lambda: "edited")
    with pytest.raises(REFUSED):
        s.old_records()


def test_a_gate_other_than_the_cited_one_is_refused(tmp_path, monkeypatch):
    _old_tree(tmp_path, monkeypatch)
    monkeypatch.setattr(s, "OLD_GATE_SHA", "0" * 64)
    with pytest.raises(REFUSED):
        s.old_records()


@pytest.mark.parametrize("kw", [{"passed": False}, {"gate_code": "other"}])
def test_a_failed_or_foreign_gate_is_refused(tmp_path, monkeypatch, kw):
    _old_tree(tmp_path, monkeypatch, **kw)
    with pytest.raises(REFUSED):
        s.old_records()


def test_a_reused_record_of_other_code_is_refused(tmp_path, monkeypatch):
    _old_tree(tmp_path, monkeypatch, record_code="other")
    with pytest.raises(REFUSED):
        s.old_records()


def test_a_missing_reused_record_is_refused(tmp_path, monkeypatch):
    _old_tree(tmp_path, monkeypatch)
    (tmp_path / "runs" / "null_s5.json").unlink()
    with pytest.raises(REFUSED):
        s.old_records()


def test_no_check_json_is_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(s, "OUT", tmp_path)
    monkeypatch.setattr(s, "inputs", lambda: {"stream_sha256": "x"})
    with pytest.raises(REFUSED):
        s.checked()


def test_a_check_json_of_other_code_is_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(s, "OUT", tmp_path)
    monkeypatch.setattr(s, "inputs", lambda: {"stream_sha256": "x"})
    (tmp_path / "check.json").write_text(json.dumps({"code": "old", "inputs": {"stream_sha256": "x"},
                                                     "alpha": s.ALPHA}))
    with pytest.raises(REFUSED):
        s.checked()


def test_read_without_the_known_answer_writes_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr(s, "OUT", tmp_path)
    monkeypatch.setattr(s, "inputs", lambda: {"stream_sha256": "x"})
    monkeypatch.setattr(s, "old_records", lambda: {"intact": [{"seed": 1, "points": []}]})
    monkeypatch.setattr(s, "checked", lambda: {})
    monkeypatch.setattr(s, "present", lambda chk: [1.0])
    with pytest.raises(TypeError):                       # load_record gives None; fails closed, not a Refused
        s.read()
    assert not (tmp_path / "reading.json").exists()
