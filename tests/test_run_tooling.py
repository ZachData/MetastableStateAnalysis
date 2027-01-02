"""The run tooling: `core/record_load.py` (refuse a stale record), `scripts/launch.sh` (gate, lock,
exit log) and `tools/rate.py` (seconds per update, per segment)."""
import fcntl
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from core import record_load as rl

pytestmark = pytest.mark.pure  # files and bash only

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import rate  # noqa: E402


def test_load_record_reuses_only_a_match(tmp_path):
    p = tmp_path / "r.json"
    want = {"code": "abc", "inputs.weights": "w1"}
    assert rl.load_record(p, expect=want) is None
    p.write_text(json.dumps({"code": "abc", "inputs": {"weights": "w1"}, "v": 3}))
    assert rl.load_record(p, expect=want)["v"] == 3
    for stale in ({"code": "abd", "inputs": {"weights": "w1"}}, {"code": "abc"}, {"code": "abc", "inputs": {}}):
        p.write_text(json.dumps(stale))
        with pytest.raises(rl.RecordStale):
            rl.load_record(p, expect=want)
    p.write_text("{cut")
    with pytest.raises(rl.RecordStale):
        rl.load_record(p, expect=want)
    with pytest.raises(ValueError):
        rl.load_record(p, expect={})


def test_fingerprint_follows_bytes_and_configuration(tmp_path):
    a = tmp_path / "a.py"
    a.write_text("x = 1\n")
    one = rl.fingerprint(a, extra={"n": 4})
    assert one == rl.fingerprint(a, extra={"n": 4}) and one != rl.fingerprint(a, extra={"n": 5})
    a.write_text("x = 2\n")
    assert rl.fingerprint(a, extra={"n": 4}) != one
    with pytest.raises(FileNotFoundError):
        rl.fingerprint(tmp_path / "missing.py")


def launch(tmp_path, *stages):
    r = subprocess.run(["bash", str(ROOT / "scripts" / "launch.sh"), str(tmp_path), "--cpu", "--dirty",
                        "--foreground", "--", *stages], capture_output=True, text=True)
    return r.returncode, (tmp_path / "exit.log").read_text()


def test_launch_stops_at_a_failed_stage(tmp_path):
    rc, log = launch(tmp_path, "echo gate", "exit 3", "echo never")
    assert rc == 3 and "stage 2 exit 3" in log and "stopped at stage 2" in log
    assert (tmp_path / "1.log").read_text().endswith("gate\n") and not (tmp_path / "3.log").exists()


def test_launch_goes_on_past_a_soft_stage(tmp_path):
    rc, log = launch(tmp_path, "-exit 3", "echo after")
    assert rc == 0 and "stage 2 exit 0" in log and log.rstrip().endswith("done")


def repo_with_launcher(tmp_path):
    (tmp_path / "scripts").mkdir()
    sh = tmp_path / "scripts" / "launch.sh"
    sh.write_text((ROOT / "scripts" / "launch.sh").read_text())
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    for a in (("add", "scripts"), ("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "x")):
        subprocess.run(["git", "-C", str(tmp_path), *a], check=True)
    return sh


def test_launch_refuses_an_untracked_runner(tmp_path):
    sh = repo_with_launcher(tmp_path)
    (tmp_path / "new_runner.py").write_text("x = 1\n")
    r = subprocess.run(["bash", str(sh), "out", "--cpu", "--foreground", "--", "true"], capture_output=True, text=True)
    assert r.returncode == 1 and "untracked" in r.stderr and not (tmp_path / "out" / "exit.log").exists()


def test_launch_waits_for_the_gpu_lock(tmp_path):
    sh = repo_with_launcher(tmp_path)
    lock, out = tmp_path / "gpu.lock", tmp_path / "out"
    env = dict(os.environ, METS_GPU_LOCK=str(lock))
    with lock.open("w") as held:
        fcntl.flock(held, fcntl.LOCK_EX)
        p = subprocess.Popen(["bash", str(sh), str(out), "--dirty", "--foreground", "--", "echo ran"], env=env)
        for _ in range(200):
            if (out / "exit.log").exists() and "waiting" in (out / "exit.log").read_text():
                break
            time.sleep(0.05)
        assert p.poll() is None and not (out / "1.log").exists()
    assert p.wait(timeout=30) == 0 and (out / "1.log").read_text().endswith("ran\n")


def test_launch_detaches_from_any_folder_and_leaks_nothing(tmp_path):
    sh = repo_with_launcher(tmp_path)
    r = subprocess.run(["bash", "launch.sh", "out", "--cpu", "--", "echo [${METS_LAUNCHED:-unset}]"],
                       cwd=sh.parent, capture_output=True, text=True)
    out = tmp_path / "out"
    for _ in range(200):
        if (out / "exit.log").exists() and "done" in (out / "exit.log").read_text():
            break
        time.sleep(0.05)
    assert r.returncode == 0 and (out / "1.log").read_text().endswith("[unset]\n")


def test_rate_is_per_segment():
    rows = [{"segment": {"from": 0}}] + [{"step": s, "wall_s": 10.0 * s} for s in (1, 2, 3)]
    rows += [{"segment": {"from": 3}}] + [{"step": s, "wall_s": 30.0 * (s - 3)} for s in (4, 5)]
    segs = rate.segments([json.dumps(r) for r in rows] + ["{cut"])
    assert [len(s) for s in segs] == [3, 2]
    assert rate.rate(segs) == pytest.approx((20.0 + 30.0) / 3)
    assert rate.rate([segs[0][:1]]) is None


def test_recent_rate_is_the_current_load():
    """A run that sped up when a co-running job ended: the whole-log rate averages both loads, `recent` does not."""
    rows = [{"step": s, "wall_s": 10.0 * s} for s in range(0, 5)]
    rows += [{"step": s, "wall_s": 40.0 + 2.0 * (s - 4)} for s in range(5, 9)]
    segs = rate.segments([json.dumps(r) for r in rows])
    assert rate.rate(segs) == pytest.approx(48.0 / 8)
    assert rate.recent(segs, 3) == pytest.approx(2.0)
    assert rate.recent(segs, 1) is None and rate.recent([], 3) is None
