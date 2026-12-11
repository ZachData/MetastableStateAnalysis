"""
trackS_subspace/s4p_u2_fig.py — S4′ U2's role scores across training, one line per read run
(description only; no Q is read here).

Reads the reader's per-step cache (`u2_read/<run>/steps/step<N>.json`, `probe`: each head's prefix,
previous-token and self score), takes the max over heads at each step, the scores the reader's
`roles` dates are read on, and draws one panel per role with the reader's floor (`s4p.P_MIN`) on
the prefix panel. Each run's plotted peak (value and step, per role) must equal its `reading.json`'s
`roles` peak, or the run refuses (`check_against_reading`): that ties the step cache drawn to the
reading whose sha256 the JSON records (`/challenge-pr` on #480, finding 6). A run without a
`reading.json` is skipped.
A new module, so `s4p_u2.py`'s and `s4.py`'s hashes (which key the queue's records) stay put.

    python -m trackS_subspace.s4p_u2_fig <u2_read dir> <out.png>     (from the repo root; conda env:
    the .venv has no matplotlib)
"""
import hashlib
import json
import sys
from pathlib import Path

ROLES = ("prefix", "prev", "self")
#: Colour follows the arm and loss (fixed order, the dataviz default's slots 1–5); line style the seed.
COLOUR = {"Tu4_plain": "#257de0", "Tu4_hapax": "#f47230", "Tu4_random": "#00b894",
          "Tt4_plain": "#d28e05", "Tu2": "#ee7fac"}
STYLE = {0: "-", 1: "--", 2: ":"}


class FigRefused(RuntimeError):
    pass


def series(run_dir: Path) -> dict:
    """{role: [(step, raw max over heads, its 3-point median)]} on the run's cached grid, sorted by
    step: the median is the series `s4.rise_fall` dates (its peak is the reading's `peak`)."""
    from trackS_subspace.s4 import med3
    rows = sorted((d["step"], d["probe"]) for d in
                  (json.loads(f.read_text()) for f in run_dir.glob("steps/step*.json")))
    out = {}
    for r in ROLES:
        v = [float(p[f"{r}_max"]) for _, p in rows]
        out[r] = [(s, x, float(m)) for (s, _), x, m in zip(rows, v, med3(v))]
    return out


def check_against_reading(s: dict, reading: dict, name: str = "") -> None:
    """Refuse unless each role's plotted median peak (value, step) is the reading's `roles` peak."""
    for r in ROLES:
        step, _, m = max(s[r], key=lambda t: t[2])          # first maximum, as `max` in rise_fall
        want = reading["roles"][r]
        if abs(m - want["peak"]) > 1e-12 or step != want["peak_step"]:
            raise FigRefused(f"{name} {r}: plotted peak {m} at {step}, reading {want['peak']} at "
                             f"{want['peak_step']}: the step cache is not the reading's")


def cache_sha(run_dir: Path) -> str:
    """sha256 over the run's step files (names and bytes, in name order): the curves' own input,
    beside `reading.json`'s (CodeRabbit on #480)."""
    h = hashlib.sha256()
    for f in sorted(run_dir.glob("steps/step*.json")):
        h.update(f.name.encode())
        h.update(f.read_bytes())
    return h.hexdigest()[:12]


def key(name: str) -> tuple[str, int]:
    arm, _, seed = name.rpartition("_s")
    return arm, int(seed)


def main(root: str, png: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from core.records import write_record
    from trackS_subspace.s4p import P_MIN

    root = Path(root)
    runs = sorted(p for p in root.iterdir() if p.is_dir() and (p / "reading.json").exists()
                  and key(p.name)[0] in COLOUR)
    if not runs:                    # nothing read yet: write neither file, so no PNG without its JSON (CodeRabbit on #480)
        raise SystemExit(f"{root}: no run with a reading.json; nothing drawn")
    rec = {"input": {}, "steps_sha": {}, "series": {}}
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.0), sharex=True)
    for p in runs:
        arm, seed = key(p.name)
        rec["input"][p.name] = hashlib.sha256((p / "reading.json").read_bytes()).hexdigest()[:12]
        rec["steps_sha"][p.name] = cache_sha(p)
        s = series(p)
        check_against_reading(s, json.loads((p / "reading.json").read_text()), p.name)
        rec["series"][p.name] = s
        for ax, r in zip(axes, ROLES):
            x, raw, m = zip(*[(max(t, 1), v, w) for t, v, w in s[r]])
            ax.plot(x, raw, STYLE[seed], color=COLOUR[arm], lw=0.6, alpha=0.3)
            ax.plot(x, m, STYLE[seed], color=COLOUR[arm], lw=1.6, label=f"{arm} s{seed}")
    for ax, r in zip(axes, ROLES):
        ax.set_xscale("log")
        ax.set_title(f"{r} score (max over heads; 3-pt median, raw faint)", fontsize=11)
        ax.set_xlabel("training step (step 0 drawn at 1)")
        ax.grid(alpha=0.25, lw=0.6)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].axhline(P_MIN, color="#888888", lw=1, ls="-.")
    axes[0].annotate("0.1 floor (P_MIN)", (1.5, P_MIN), xytext=(0, 4), textcoords="offset points",
                     fontsize=8, color="#555555")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=8, frameon=False, loc="lower center", ncol=6)       # below the panels: no curve under it
    n_beside = sum(key(p.name)[0] == "Tu2" for p in runs)
    fig.suptitle(f"S4′ U2, {len(runs) - n_beside} runs read" + (f" + Tu2 beside" if n_beside else "")
                 + " — description (Q2′, Q5′ are read in q2.json, q5.json)", fontsize=11)
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    png = Path(png)
    staged = png.with_name(png.stem + ".staged" + png.suffix)   # a PNG lands only beside its own JSON (CodeRabbit on #480)
    fig.savefig(staged, dpi=130)
    try:
        write_record(png.with_suffix(".json"), rec, require_each=["series"], indent=None)
    except BaseException:
        staged.unlink(missing_ok=True)
        raise
    staged.replace(png)
    print(png, {k: v for k, v in rec["input"].items()})


if __name__ == "__main__":
    main(*sys.argv[1:3])
