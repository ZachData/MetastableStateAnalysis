"""The C8′ readers (s3v), (s3f), (s3g), (s3m) refuse to write over an existing read.json: later units pin the
pinned records by sha256, and a re-read now records its inputs and new code, so it would not be byte-equal
(local /code-review on #498, 2026-12-31)."""
import argparse
import importlib

import pytest

pytestmark = pytest.mark.deps  # the readers import trackA_force.a1a for REPO


@pytest.mark.parametrize("unit", ["v", "f", "g", "m"])
@pytest.mark.parametrize("where", ["OUT", "FRESH"])
def test_an_existing_read_is_never_written_over(tmp_path, monkeypatch, unit, where):
    mod = importlib.import_module(f"trackC_writeup.c8ps3{unit}")
    monkeypatch.setattr(mod.s1, "DATA", tmp_path)
    out = tmp_path / getattr(mod, where)
    out.mkdir(parents=True)
    (out / "read.json").write_text("{}")
    refused = getattr(mod, f"C8ps3{unit}Refused")
    with pytest.raises(refused, match="exists"):
        mod.read(argparse.Namespace(out=str(out)))
    assert (out / "read.json").read_text() == "{}"
