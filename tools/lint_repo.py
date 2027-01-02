#!/usr/bin/env python3
"""
tools/lint_repo.py — tier-0 repo hygiene (archive/POPPER_PLAN-done.md item A5).

Encodes the project's own standing rules as machine checks. Every rule here
exists because a defect of that shape already cost real work in this repo; the
rule stops it recurring rather than catching it again by hand.

The standing rules (this docstring is their home since 2026-09-22; they were
§6 of `archive/UPDATE_PLAN.md`, which keeps the history):

S1. **If a quantity appears in a report, it is persisted.** D2's per-head
   Fiedler existed only in the session that produced it.
S2. **Every data-dependent fallback records the branch it took.** On a model
   where no eigengap ever exists, the fallback *is* the metric.
S3. **Every gate records which quantity it read and whether it passed**, per
   layer. A gate reading a constant that may since have changed cannot be
   reconstructed from the artifact.
S4. **Refuse rather than degrade.** No unit-norm substitute for missing norms,
   no inferred revision, no invented beta, no silent raw-frame fallback. A
   number from mismatched inputs is worse than no number: it is unfalsifiable
   from the output alone.
S5. **Anchors need a non-symmetric arm.** A trace contraction that was wrong
   for every non-symmetric M passed its M = I anchor (`archive/UPDATE_PLAN.md`
   §5.6).
S6. **A threshold that has not been derived from a distribution is labelled as
   placed, not calibrated** -- in the code, next to the value.
S7. **No hand-synced constants** (`archive/UPDATE_PLAN.md` §4): a
   constant duplicated across modules with a comment asking editors to keep
   it in step is a defect; parse the one definition instead.

S1-S5 are review rules, not machine checks; S6 is `threshold-provenance` below
and S7 `hand-synced-constant`. "Rule N" further down numbers the checks
(`--list`), not these.

Design constraints, both deliberate:

* **Standard library only.** This runs as CI tier 0 with no `pip install` step
  at all, so a hygiene failure is reported in seconds rather than behind a
  dependency resolve. Nothing here may import numpy.
* **AST or text, never import.** Importing project modules to inspect them
  would need the heavy tier and would execute module-level code. Every check
  below reads files.

Exit code is 0 when no rule fails, 1 otherwise. Warnings do not fail the run;
they are printed so a heuristic rule can be useful without being a gate.

Usage
-----
    python tools/lint_repo.py            # all rules
    python tools/lint_repo.py --list     # what is checked, and why
"""

from __future__ import annotations

import argparse
import ast
import os
import re
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, List

ROOT = Path(__file__).resolve().parent.parent

def live_packages(root: Path | None = None) -> tuple:
    """Top-level directories with an `__init__.py`: the project's LIVE
    packages. archive/ holds no `__init__.py` at its top, and its phases sit
    one level down, so they are never picked up: archive/README.md's first rule
    is "not maintained, not imported, not collected".

    Derived, not listed. Until 2026-09-29 this was a hand-kept tuple that had
    stopped at p7_motifs, so rules 1, 3, 4 and 5 had never read p1d, p7d, p7e
    or p8 (the active phase included). Rule 9 checks pyproject.toml against it."""
    root = ROOT if root is None else root
    return tuple(sorted(p.parent.name for p in root.glob("*/__init__.py")
                        if p.parent.name != "archive"))


#: Directories the rules below walk: the live packages plus tests/ (which has
#: no `__init__.py`).
PACKAGE_DIRS = live_packages() + ("tests",)

#: The tier markers pytest.ini registers. Rule 2 requires exactly one.
#: `deps` was missing here while being a registered marker, so every
#: deps-tier module counted as unmarked and the rule under-reported.
TIER_MARKERS = ("pure", "deps", "smoke", "heavy")


@dataclass
class Finding:
    rule: str
    path: str
    line: int
    message: str
    severity: str = "error"      # "error" fails the run; "warning" does not

    def render(self) -> str:
        loc = f"{self.path}:{self.line}" if self.line else self.path
        return f"{self.severity.upper():7s} [{self.rule}] {loc}: {self.message}"


@dataclass
class Linter:
    findings: List[Finding] = field(default_factory=list)

    def error(self, rule: str, path: Path, line: int, message: str) -> None:
        self.findings.append(Finding(rule, self._rel(path), line, message, "error"))

    def warn(self, rule: str, path: Path, line: int, message: str) -> None:
        self.findings.append(Finding(rule, self._rel(path), line, message, "warning"))

    @staticmethod
    def _rel(path: Path) -> str:
        try:
            return str(Path(path).resolve().relative_to(ROOT))
        except ValueError:                       # pragma: no cover - defensive
            return str(path)


# ---------------------------------------------------------------------------
# Rule 1 — no orphan modules
# ---------------------------------------------------------------------------

RULE_1_WHY = """\
A .py file inside a package directory whose name is not a valid Python
identifier can never be imported, so nothing type-checks it, no test covers it,
and it drifts silently. This project already carried one: `core/.py`, a 196-line
truncated copy of models.py whose docstring asserted bfloat16 model loading
while the live core/models.py asserts float32 and calls that choice
load-bearing. Two contradictory statements of a policy the project treats as
critical, with no mechanism able to notice."""


def rule_no_orphan_modules(lint: Linter) -> None:
    for pkg in PACKAGE_DIRS:
        d = ROOT / pkg
        if not d.is_dir():
            continue
        for py in sorted(d.glob("*.py")):
            stem = py.stem
            if not stem.isidentifier():
                lint.error(
                    "orphan-module", py, 0,
                    f"{py.name!r} is not importable (stem {stem!r} is not a valid "
                    f"Python identifier); delete it or give it a real name",
                )


# ---------------------------------------------------------------------------
# Rule 2 — every test module declares exactly one tier marker
# ---------------------------------------------------------------------------

RULE_2_WHY = """\
CI partitions the suite by marker: tier 1 runs `-m pure`, the smoke workflow
runs `-m smoke` and `-m "not heavy"`. A test module with no tier marker falls
into whichever half the partition happens to leave it in, which means it can
stop being run without anything failing. Before this rule the `smoke` marker
was not even registered (pyproject.toml did not exist and the pytest.ini
tests/SMOKE_TESTS_NOTES.md refers to was never written), so `-m smoke`
selected nothing at all and every marked module raised
PytestUnknownMarkWarning."""


def _module_markers(tree: ast.Module) -> set[str]:
    """Markers applied at module scope via `pytestmark = ...`."""
    found: set[str] = set()

    def collect(node: ast.AST) -> None:
        # pytest.mark.<name> / pytest.mark.<name>(...)
        if isinstance(node, ast.Call):
            collect(node.func)
            return
        if isinstance(node, ast.Attribute):
            if isinstance(node.value, ast.Attribute) and node.value.attr == "mark":
                found.add(node.attr)
            return
        if isinstance(node, (ast.List, ast.Tuple)):
            for elt in node.elts:
                collect(elt)

    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            targets = [t.id for t in node.targets if isinstance(t, ast.Name)]
            if "pytestmark" in targets:
                collect(node.value)
    return found


def rule_test_tier_markers(lint: Linter) -> None:
    tests_dir = ROOT / "tests"
    if not tests_dir.is_dir():
        return
    for py in sorted(tests_dir.glob("test_*.py")):
        try:
            tree = ast.parse(py.read_text(encoding="utf-8"))
        except SyntaxError as exc:
            lint.error("test-tier-marker", py, exc.lineno or 0, f"cannot parse: {exc.msg}")
            continue
        markers = _module_markers(tree) & set(TIER_MARKERS)
        if len(markers) == 0:
            # An error since 2026-08-30, as the retrofit comment here always
            # said it should become. The last seven unmarked modules -- five of
            # them Phase 7's -- were marked `pure` that day, measured under the
            # heavy four made unimportable rather than assumed. They had been
            # invisible since e6d7dba (2026-08-22) opened Phase 7 one day
            # before 4fb460d introduced the taxonomy, and 221 tests, 8% of the
            # suite, ran in no tier at all: `-m pure` and `-m deps` between
            # them selected everything EXCEPT these, so nothing executed them
            # locally or in CI and nothing failed to say so. A warning did not
            # stop that, which is the argument for the promotion.
            lint.error(
                "test-tier-marker", py, 0,
                "no tier marker (pure/deps/smoke/heavy); CI's -m partition "
                "cannot place it deterministically, so it runs in no tier",
            )
        elif len(markers) > 1:
            lint.error(
                "test-tier-marker", py, 0,
                f"declares multiple tier markers {sorted(markers)}; exactly one",
            )


# ---------------------------------------------------------------------------
# Rule 3 — no hand-synced constants
# ---------------------------------------------------------------------------

RULE_3_WHY = """\
Standing rule S7 (module docstring): a numeric constant duplicated across
modules with a comment asking editors to keep it in step is a defect, not a
convention. The project already hit it -- checkpoint_scalars.py carried a
hand-synced copy of ENERGY_VIOLATION_REL_TOL, fixed by parsing the constant out
of core/metrics.py with `ast` so a rename raises at import instead of silently
reading a stale value. This rule finds the next one."""

_SYNC_COMMENT = re.compile(
    r"#.*\b(keep\s+in\s+sync|kept\s+in\s+sync|must\s+match|mirror(?:s|ed)?\s+the|"
    r"remember\s+to\s+update|sync(?:ed)?\s+with|duplicate[sd]?\s+of)\b",
    re.IGNORECASE,
)
_ASSIGNS_LITERAL = re.compile(r"^\s*[A-Z_][A-Z0-9_]*\s*(?::[^=]+)?=\s*[-+]?[\d.]")


def rule_no_hand_synced_constants(lint: Linter) -> None:
    for py in _project_py_files():
        try:
            lines = py.read_text(encoding="utf-8").splitlines()
        except UnicodeDecodeError:               # pragma: no cover - defensive
            continue
        for i, line in enumerate(lines, start=1):
            if not _SYNC_COMMENT.search(line):
                continue
            # Only flag when the sync comment sits on, or directly above, an
            # actual constant assignment -- prose in a docstring describing the
            # pattern is not the defect.
            window = [line]
            if i < len(lines):
                window.append(lines[i])
            if any(_ASSIGNS_LITERAL.match(w) for w in window):
                lint.error(
                    "hand-synced-constant", py, i,
                    "constant kept in step by comment; import it from its "
                    "defining module, or parse it out with ast the way "
                    "checkpoint_scalars.py does",
                )


# ---------------------------------------------------------------------------
# Rule 4 — status-doc staleness
# ---------------------------------------------------------------------------

RULE_4_WHY = """\
INDEX.md records two live instances: readme-phase2c.md and README_phase6.md both
say 'Not started' while their own results data show partial or complete runs.
A status line that contradicts the phase's own status-N.md is worse than no
status line, because the reader has no way to know which one is current. This
rule fails when a phase directory contains a doc asserting 'Not started' while
its status-N.md says otherwise."""

_NOT_STARTED = re.compile(r"^\s*(?:#+\s*)?.*\bnot\s+started\b", re.IGNORECASE)


def rule_status_doc_staleness(lint: Linter) -> None:
    for pkg in PACKAGE_DIRS:
        d = ROOT / pkg
        if not d.is_dir():
            continue
        status_files = list(d.glob("status-*.md"))
        if not status_files:
            continue
        status_text = "\n".join(f.read_text(encoding="utf-8") for f in status_files)
        status_says_not_started = bool(
            re.search(r"\*\*Overall:\*\*\s*Not started", status_text, re.IGNORECASE)
        )
        for md in sorted(d.glob("*.md")):
            if md.name.startswith("status-"):
                continue
            head = md.read_text(encoding="utf-8").splitlines()[:15]
            for i, line in enumerate(head, start=1):
                if _NOT_STARTED.search(line) and not status_says_not_started:
                    lint.error(
                        "stale-status", md, i,
                        f"header says 'Not started' while {status_files[0].name} "
                        f"does not; the status-N.md is the source of truth "
                        f"(INDEX.md, 'Two things worth knowing')",
                    )
                    break


# ---------------------------------------------------------------------------
# Rule 5 — thresholds are labelled placed or calibrated
# ---------------------------------------------------------------------------

RULE_5_WHY = """\
Standing rule S6 (module docstring): 'A threshold that has not been derived from
a distribution is labelled as placed, not calibrated -- in the code, next to the
value.' archive/UPDATE_PLAN.md §5.7 is why: Q_k cannot be compared against a fixed tolerance because
E[Q_k] = 1/n exactly for i.i.d. points, so every large-n configuration reads as
a spherical design under an absolute threshold. An unlabelled threshold gives a
reader no way to tell a measured cut from a guessed one. Warning-level: the
retrofit across existing constants is its own chunk. The constants unlabelled on
2026-12-23 are frozen in tools/threshold_baseline.cfg (84 standing warnings were
read by nobody), so a warning now means a new one; the list may only shrink."""

_THRESHOLD_NAME = re.compile(r"^\s*([A-Z_][A-Z0-9_]*(?:THRESHOLD|TOL|CUTOFF|_MIN|_MAX))\s*=")
_LABELLED = re.compile(r"\b(placed|calibrated|derived\s+from)\b", re.IGNORECASE)


THRESHOLD_BASELINE = ROOT / "tools" / "threshold_baseline.cfg"


def threshold_baseline() -> set:
    """`path:NAME` lines."""
    if not THRESHOLD_BASELINE.is_file():
        return set()
    return {l.strip() for l in THRESHOLD_BASELINE.read_text().splitlines()
            if l.strip() and not l.startswith("#")}


def rule_threshold_provenance(lint: Linter) -> None:
    known, seen = threshold_baseline(), set()
    for py in _project_py_files():
        if py.parts and "tests" in py.parts:
            continue
        try:
            lines = py.read_text(encoding="utf-8").splitlines()
        except UnicodeDecodeError:               # pragma: no cover - defensive
            continue
        for i, line in enumerate(lines, start=1):
            m = _THRESHOLD_NAME.match(line)
            if not m:
                continue
            context = "\n".join(lines[max(0, i - 4): i + 3])
            if not _LABELLED.search(context):
                key = f"{Linter._rel(py)}:{m.group(1)}"
                seen.add(key)
                if key not in known:
                    lint.warn(
                        "threshold-provenance", py, i,
                        f"{m.group(1)} has no 'placed' / 'calibrated' label within "
                        f"3 lines (standing rule 6)",
                    )
    for key in sorted(known - seen):
        lint.warn("threshold-provenance", THRESHOLD_BASELINE, 0,
                  f"{key} is no longer unlabelled: remove its baseline line")


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def _project_py_files() -> Iterable[Path]:
    for pkg in PACKAGE_DIRS:
        d = ROOT / pkg
        if not d.is_dir():
            continue
        for py in sorted(d.rglob("*.py")):
            if "__pycache__" in py.parts:
                continue
            yield py


# ---------------------------------------------------------------------------
# Rule 6 — the startup docs stay small enough to be read
# ---------------------------------------------------------------------------

RULE_6_WHY = """\
LESSONS.md lessons 1 and 9. PROJECT.md grew to 485 KB (~120k tokens) while
calling itself the file to read first; too big to read carefully, so stale
lines in it survived and the next session acted on them. STATE.md replaced its
resume block as the one startup read, and is printed into every session by a
hook -- so its size is a per-session token cost, and a cap is what keeps it an
overwrite-in-place summary rather than a second append-only diary.
The line cap alone did not do that: by 2026-12-02 STATE.md was 150 lines and
212 KB (one line 58k characters), so the hook's output was cut to a preview
and every session paid ~55k tokens to start. The byte cap bounds the cost
itself (LESSONS.md lesson 9, 2026-12-02); history goes to docs/state_log.md."""

#: (file, max lines, max bytes, must carry a "Last updated" line). Bytes, placed, not calibrated:
#: ≈ 12k tokens for STATE.md, about a fifth of what it had grown to; CLAUDE.md is ≈ 7 KB today.
#: 2026-12-03 (#443, /challenge-pr finding 1): STATE.md 8_800, so the start hook's output (its
#: [session_state] header, ≈ 800 characters, plus STATE) stays under the 10,000-character hook cap
#: (from the docs, not measured; Blocked 196 (i)), and the whole file reaches each session.
DOC_CAPS = (
    ("STATE.md",  150, 8_800, True),
    ("CLAUDE.md", 120, 10_000, False),
)

_LAST_UPDATED = re.compile(r"\*\*Last updated:\*\*\s*\d{4}-\d{2}-\d{2}")


def rule_startup_doc_caps(lint: Linter) -> None:
    for name, max_lines, max_bytes, needs_date in DOC_CAPS:
        path = ROOT / name
        if not path.is_file():
            lint.error("startup-doc-cap", path, 0, "missing; CLAUDE.md's start protocol reads it")
            continue
        size = path.stat().st_size
        if size > max_bytes:
            lint.error(
                "startup-doc-cap", path, 1,
                f"{size} bytes, cap {max_bytes}: " + (
                    "move history verbatim to docs/state_log.md (tools/state_slim.py), "
                    if name == "STATE.md" else "") +
                "move detail to the file it belongs in and point to it, rather than trimming facts",
            )
        lines = path.read_text(encoding="utf-8").splitlines()
        if len(lines) > max_lines:
            lint.error(
                "startup-doc-cap", path, max_lines + 1,
                f"{len(lines)} lines, cap {max_lines}: move detail to the file it "
                f"belongs in and point to it, rather than trimming facts",
            )
        if needs_date and not any(_LAST_UPDATED.search(l) for l in lines[:10]):
            lint.error("startup-doc-cap", path, 1,
                       "no '**Last updated:** YYYY-MM-DD' in the first 10 lines")


# ---------------------------------------------------------------------------
# Rule 7 — every cited .md path resolves, or the archive map says where it went
# ---------------------------------------------------------------------------

RULE_7_WHY = """\
A citation that resolves to nothing is the documentation form of "refuse
rather than degrade": the reader follows it, finds nothing, and either stops
or guesses. INDEX.md already listed three such absences found by hand, and
the 2026-09-22 archive batch moved ten files and sixteen sections that live
docs and code cite. So: every `.md` path cited in a live file (outside
archive/, data/ and tests/, whose fixtures name files that do not exist on
purpose) must exist, or be in archive/MOVED.md's Moved table (old -> new), or
in its Absent table with the reason it is cited anyway. A bare file name
resolves if any file in the tree has that name; a path with a directory
resolves from the repo root or from the citing file's directory.
`tools/rewrite_moved_refs.py` applies the Moved table to live files."""

MOVED_MAP = "archive/MOVED.md"

#: Not walked: frozen, data, test fixtures, tool caches. archive/ is still
#: indexed for bare-name resolution.
_CITE_SKIP_DIRS = frozenset({
    ".git", ".venv", "venv", "data", "archive", "tests", "__pycache__",
    "node_modules", ".pytest_cache", ".mypy_cache", ".ruff_cache",
})
_CITE_SUFFIXES = (".md", ".py", ".sh", ".yml", ".yaml", ".toml", ".ini")
_CITED_MD = re.compile(r"(?<![\w./<{}-])((?:[\w.-]+/)*[\w-]+(?:\.[\w-]+)*\.md)(?![\w/-])")
#: `status-N.md`, `lit-N.md`: a pattern naming a family of files, not a file.
_PLACEHOLDER = re.compile(r"(?:^|[-_/])[NX](?:\.|/)")


def _map_rows(section: str) -> set[str]:
    path = ROOT / MOVED_MAP
    if not path.is_file():
        return set()
    out, inside = set(), False
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("## "):
            inside = line.strip() == f"## {section}"
            continue
        m = re.match(r"^\|\s*`([^`]+)`\s*\|", line) if inside else None
        if m and "§" not in m.group(1):
            out.add(m.group(1))
    return out


def _tracked() -> list[Path] | None:
    """Files `git add -A` would commit (tracked + untracked-not-ignored), or
    None outside a git checkout (test trees). In CI that is exactly the
    checkout; locally a new, not-yet-added file is still checked, and an
    ignored one never decides a run (`LESSONS.md` lesson 3). With
    ``LINT_COMMITTED_ONLY`` set (the pre-push hook) only tracked files count, so a
    citation of a file that was never added fails here as it will in CI."""
    others = [] if os.environ.get("LINT_COMMITTED_ONLY") else ["--others", "--exclude-standard"]
    try:
        out = subprocess.run(["git", "ls-files", "-z", "--cached", *others],
                             cwd=ROOT, capture_output=True,
                             check=True).stdout.decode("utf-8").split("\0")
    except (OSError, subprocess.CalledProcessError):
        return None
    if not (ROOT / ".git").exists():
        return None
    return [ROOT / f for f in out if f and (ROOT / f).is_file()]


def _walk(skip: frozenset) -> Iterable[Path]:
    tracked = _tracked()
    if tracked is not None:
        yield from (p for p in tracked
                    if not set(p.relative_to(ROOT).parts[:-1]) & skip)
        return
    for d, dirs, files in os.walk(ROOT):
        dirs[:] = sorted(x for x in dirs if x not in skip and not x.endswith(".egg-info"))
        for f in sorted(files):
            yield Path(d) / f


def rule_cited_md_paths(lint: Linter) -> None:
    names = {p.name for p in _walk(frozenset({".git", ".venv", "venv", "data", "__pycache__"}))
             if p.suffix == ".md"}
    moved = _map_rows("Moved")
    known = moved | _map_rows("Absent")
    listed = _tracked() if os.environ.get("LINT_COMMITTED_ONLY") else None
    listed = None if listed is None else {p.resolve() for p in listed}

    def there(p: Path) -> bool:
        return p.is_file() and (listed is None or p.resolve() in listed)

    for old in sorted(moved):
        if "/" in old and (ROOT / old).exists():
            lint.error("cited-md-path", ROOT / MOVED_MAP, 0,
                       f"Moved row `{old}` exists again: its citations may mean the "
                       f"new file; delete the row or rename one of them")
    for path in _walk(_CITE_SKIP_DIRS):
        rel = path.relative_to(ROOT).as_posix()
        if path.suffix not in _CITE_SUFFIXES or rel == MOVED_MAP:
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        for n, line in enumerate(text.splitlines(), 1):
            for m in _CITED_MD.finditer(line):
                cited = m.group(1)[2:] if m.group(1).startswith("./") else m.group(1)
                head = cited.split("/", 1)[0]
                if _PLACEHOLDER.search(cited) or ("/" in cited and "." in head
                                                  and not head.startswith(".")):
                    continue                     # a family pattern, or a URL host
                if "/" in cited:
                    if there(ROOT / cited) or there(path.parent / cited):
                        continue
                elif cited in names:
                    continue
                if cited in known:
                    continue
                lint.error("cited-md-path", path, n,
                           f"`{cited}` does not exist and is not in {MOVED_MAP} "
                           f"(Moved: say where it went; Absent: say why it is cited)")


# ---------------------------------------------------------------------------
# Rule 8 — phase cards are complete, point somewhere, and are not stale
# ---------------------------------------------------------------------------

RULE_8_WHY = """\
Seventeen phases and no one-screen answer, per phase, to what it asked, what it
found and what superseded it (docs/PHASE_REVIEW.md "Why"): the same question
was asked twice (Phase 5c's attention flip, Phase 10 A0) and archived results
went uncited. Each status-N.md now opens with a card (docs/phase_card.md). The
rule fails a card with a missing or TODO field, a result with no pointer or a
pointer that resolves to nothing, an "After Phase 10" item with no cost, or a
card whose own status file, or the status file of a phase it depends on, has
changed since its review (hashes, not dates, so it works on a shallow clone).
The checks live in tools/render_phases.py, beside the parser they share."""


def rule_phase_cards(lint: Linter) -> None:
    import render_phases                      # tools/, standard library only
    for rel, line, message in render_phases.card_findings(ROOT):
        lint.error("phase-card", ROOT / rel, line, message)


# ---------------------------------------------------------------------------
# Rule 9 — pyproject.toml declares exactly the live packages
# ---------------------------------------------------------------------------

RULE_9_WHY = """\
pyproject.toml's [tool.setuptools] packages is a hand-kept list, and its own
comment records it going stale three times (archived phases left in, a
directory with no __init__.py declared, p7_motifs missing while it held the
current phase). On 2026-09-29 it was missing p1d_cluster_ensemble, the active
phase. Only `pip install -e .` notices, and nothing ran that. The rule compares
the list with the directories that actually carry an __init__.py."""

_TOML_HEADER = re.compile(r"^[ \t]*\[\[?[ \t]*([^\]\s]+)[ \t]*\]\]?[ \t]*(?:#.*)?$", re.M)
_PACKAGES_KEY = re.compile(r"^[ \t]*packages[ \t]*=[ \t]*\[(.*?)\]", re.S | re.M)
_TOML_STRING = re.compile(r"""(["'])(.*?)\1""")


def _setuptools_packages_scan(text: str) -> tuple:
    """(names, line) of `packages` inside the [tool.setuptools] table, or
    (None, line-or-0). Scoped to that table: the first `packages` array
    anywhere in the file may belong to another tool (CodeRabbit on #114).
    Standard library only, for 3.10 (the `mets` env), where tomllib is absent."""
    headers = list(_TOML_HEADER.finditer(text))
    for i, h in enumerate(headers):
        if h.group(1) != "tool.setuptools":
            continue
        end = headers[i + 1].start() if i + 1 < len(headers) else len(text)
        m = _PACKAGES_KEY.search(text, h.end(), end)
        line = text[:(m or h).start()].count("\n") + 1
        if m is None:
            return None, line
        body = "\n".join(l.split("#", 1)[0] for l in m.group(1).splitlines())
        return {s for _, s in _TOML_STRING.findall(body)}, line
    return None, 0


def _setuptools_packages(text: str) -> tuple:
    """tomllib where it exists (3.11+, CI's tier 0); the scoped scan otherwise.
    The scan always supplies the line number."""
    names, line = _setuptools_packages_scan(text)
    try:
        import tomllib
    except ImportError:
        return names, line
    value = tomllib.loads(text).get("tool", {}).get("setuptools", {}).get("packages")
    return (set(value) if isinstance(value, list) else None), line


def rule_pyproject_packages(lint: Linter) -> None:
    path = ROOT / "pyproject.toml"
    if not path.is_file():
        return
    declared, line = _setuptools_packages(path.read_text(encoding="utf-8"))
    if declared is None:
        lint.error("pyproject-packages", path, line,
                   "no explicit `packages = [...]` list under [tool.setuptools]")
        return
    live = set(live_packages())
    for name in sorted(live - declared):
        lint.error("pyproject-packages", path, line,
                   f"{name!r} has an __init__.py but is not in packages; "
                   f"an install of this project ships without it")
    for name in sorted(declared - live):
        lint.error("pyproject-packages", path, line,
                   f"{name!r} is in packages but is not a live package "
                   f"(no {name}/__init__.py); `pip install -e .` fails or "
                   f"declares a non-package")


# ---------------------------------------------------------------------------
# Rule 10 — every literature scan file has a row in docs/LITERATURE.md §1
# ---------------------------------------------------------------------------

RULE_10_WHY = """\
docs/LITERATURE.md §1 is the one map of the scan files, and twenty track and
thread scans were missing from it when C8's scan landed (2026-11-27, cc7f14d);
lit-1d, lit-1e, literature-8 and the two archive/docs scans were missing after
that fix. A scan nobody can find is re-run or contradicted. The rule fails a
scan file (`lit-*.md`, `literature-*.md`, `literature_scan_*.md`; the pattern
is tools/lit_ledger.py's) that no §1 table row names by its repo path. Add the
row in the commit that adds the file, and re-run tools/lit_ledger.py."""


def rule_lit_index_rows(lint: Linter) -> None:
    import lit_ledger                         # tools/, standard library only
    tracked = _tracked()
    if tracked is None:
        rels = [p.relative_to(ROOT).as_posix() for p in _walk(frozenset())]
    else:
        rels = [p.relative_to(ROOT).as_posix() for p in tracked]
    rels = [r for r in rels if r.split("/", 1)[0] not in ("data", "tests")]
    for rel in lit_ledger.missing_index_rows(ROOT, rels):
        lint.error("lit-index-row", ROOT / rel, 1,
                   f"scan file has no row in {lit_ledger.INDEX} "
                   f"'{lit_ledger.INDEX_SECTION}' naming `{rel}`")


RULE_11_WHY = """\
LESSONS.md lesson 2: a missing input makes code write a well-formed but empty,
zero or NaN record that reads as a result. core/records.write_record refuses
that (2026-12-02). Every direct JSON write (`json.dump(`, `write_text(json.dumps(`,
`.write(json.dumps(`) in a module outside tests/, tools/, scripts/, archive/ and
data/ (tooling, not runners; data/ is untracked output) is a finding unless
(i) its line carries `# json-writer: <reason>` (a JSONL log, a marker, a config:
something write_record's one-object, must-have-numbers form does not fit), or
(ii) the module is in tools/json_writers_allowlist.cfg with at most the listed
number of unmarked writes. The marker goes on the line where the call starts.
The allowlist is the modules that wrote JSON when the rule landed; it may only
shrink: a stale or zero entry, a count above the module's writes, more entries
than _JSON_ALLOWLIST_MAX or more summed writes than _JSON_ALLOWLIST_WRITES is a
finding (so a raised count fails too). Never add to it
(/challenge-pr on #416 finding 4, on #421 findings 1-5)."""

JSON_ALLOWLIST = "tools/json_writers_allowlist.cfg"
_JSON_ALLOWLIST_MAX = 167          # entries when frozen (2026-12-02); lower it as entries go, never raise
_JSON_ALLOWLIST_WRITES = 376       # their summed counts when frozen; lower it with them, never raise
_JSON_WRITE = re.compile(r"\bjson\.dump\(|write_text\(\s*json\.dumps\(|\.write\(\s*json\.dumps\(")
_JSON_PRAGMA = re.compile(r"#\s*json-writer:(.*)$")
_JSON_EXEMPT = frozenset({"tests", "tools", "scripts", "archive", "data"})


def json_writes(text: str) -> list[tuple[int, str | None]]:
    """(line, pragma reason or None) for each direct JSON write; the line is where the call starts,
    so a call split over lines is found and placed (/challenge-pr on #421, finding 2)."""
    lines = text.splitlines()
    out = []
    for m in _JSON_WRITE.finditer(text):
        n = text.count("\n", 0, m.start()) + 1
        pm = _JSON_PRAGMA.search(lines[n - 1]) if n <= len(lines) else None
        out.append((n, pm.group(1).strip() if pm else None))
    return out


def json_writer_modules(paths) -> dict[str, int]:
    """Repo-relative .py path -> number of unmarked direct JSON writes, outside the exempt dirs."""
    out = {}
    for p in paths:
        rel = p.relative_to(ROOT).as_posix()
        if not rel.endswith(".py") or rel.split("/", 1)[0] in _JSON_EXEMPT or rel == "core/records.py":
            continue
        try:
            text = p.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        n = sum(1 for _, why in json_writes(text) if why is None)
        if n:
            out[rel] = n
    return dict(sorted(out.items()))


def read_json_allowlist(bad: list | None = None) -> dict[str, int]:
    """path -> frozen count; a line without a whole-number count goes to `bad` as (line no, text)."""
    allow_p = ROOT / JSON_ALLOWLIST
    allow = {}
    if allow_p.is_file():
        for i, l in enumerate(allow_p.read_text(encoding="utf-8").splitlines(), 1):
            if l.strip() and not l.startswith("#"):
                rel, _, n = l.strip().partition(" ")
                if n.strip().isdigit():
                    allow[rel] = int(n)
                elif bad is not None:
                    bad.append((i, l))
    return allow


def rule_json_writer(lint: Linter) -> None:
    tracked = _tracked()
    paths = tracked if tracked is not None else list(_walk(frozenset()))
    bad: list = []
    allow = read_json_allowlist(bad)
    allow_p = ROOT / JSON_ALLOWLIST
    for i, l in bad:
        lint.error("json-writer", allow_p, i, f"`{l.strip()}`: an entry is `<path> <count>`")
    if len(allow) > _JSON_ALLOWLIST_MAX:
        lint.error("json-writer", allow_p, 1,
                   f"{len(allow)} entries, above the frozen {_JSON_ALLOWLIST_MAX}: the allowlist only shrinks")
    if sum(allow.values()) > _JSON_ALLOWLIST_WRITES:
        lint.error("json-writer", allow_p, 1,
                   f"{sum(allow.values())} summed writes, above the frozen {_JSON_ALLOWLIST_WRITES}: "
                   "a count was raised; the allowlist only shrinks")
    counts = json_writer_modules(paths)
    for p in paths:
        rel = p.relative_to(ROOT).as_posix()
        if not rel.endswith(".py") or rel.split("/", 1)[0] in _JSON_EXEMPT or rel == "core/records.py":
            continue
        try:
            text = p.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        writes = json_writes(text)
        for line, why in writes:
            if why is not None and not why:
                lint.error("json-writer", p, line, "`# json-writer:` needs a reason after the colon")
        bare = [line for line, why in writes if why is None]
        if not bare:
            continue
        cap = allow.get(rel, 0)
        if len(bare) <= cap:
            continue
        if rel not in allow:
            for line in bare:
                lint.error("json-writer", p, line,
                           "direct JSON write: use core.records.write_record, or mark the line "
                           "`# json-writer: <reason>` if it is not a record (LESSONS.md 2)")
        else:
            lint.error("json-writer", p, bare[cap],
                       f"{len(bare)} unmarked JSON writes (lines {', '.join(map(str, bare))}), the allowlist "
                       f"freezes {cap}: write the new one through core.records.write_record or mark it "
                       "`# json-writer: <reason>` on the line its call starts")
    for rel, cap in allow.items():
        have = counts.get(rel, 0)
        if have < cap or cap == 0:
            lint.error("json-writer", allow_p, 1,
                       f"{rel}: {have} unmarked JSON writes, the entry says {cap}; "
                       + ("remove the entry" if have == 0 else f"lower it to {have}") + " (the list only shrinks)")


# ---------------------------------------------------------------------------
# Rule 12 — a `require=` key that the same function fills with text
# ---------------------------------------------------------------------------

RULE_12_WHY = """\
LESSONS.md 2 (2026-12-05, 12-07, 12-16, 12-17). core.records.write_record's
`require=` checks that each named path holds numbers. Four runners named a key
whose value is a text label ("reading", "label"); each read was refused only at
the end, after its computation, and the fix changed the code hash, so a gate
was re-run each time. The prose rule ("name numeric counts") broke three times.
This rule reads each write_record call's `require=` keys and refuses one that
the same function assigns, on the record it writes, a string, an f-string,
a call to a function of the module annotated `-> str`, or a value read
from another record's text-like key (reading, label, verdict, ...). Escape: `# require: <reason>` on the
call's first line."""

_TEXTY_KEYS = frozenset({"reading", "label", "verdict", "qualifier", "outcome"})


def _const_str(node) -> str | None:
    return node.value if isinstance(node, ast.Constant) and isinstance(node.value, str) else None


def _required_keys(call: ast.Call) -> list[str]:
    """The top-level keys a write_record call's `require=` names (a str, a tuple of str, or a sequence of those)."""
    for kw in call.keywords:
        if kw.arg != "require":
            continue
        out = []
        items = kw.value.elts if isinstance(kw.value, (ast.Tuple, ast.List)) else [kw.value]
        for it in items:
            if isinstance(it, (ast.Tuple, ast.List)) and it.elts:       # a tuple path: its components are literal keys
                s = _const_str(it.elts[0])
                if s is not None:
                    out.append(s)
                continue
            s = _const_str(it)                                         # a dotted string path: split on dots
            if s is not None:
                out.append(s.split(".")[0])
        return out
    return []


def _texty(value: ast.AST, str_fns: frozenset = frozenset()) -> bool:
    if _const_str(value) is not None or isinstance(value, ast.JoinedStr):
        return True
    if isinstance(value, ast.Call):
        f = value.func
        name = f.attr if isinstance(f, ast.Attribute) else f.id if isinstance(f, ast.Name) else ""
        return name in str_fns
    if isinstance(value, ast.IfExp):
        return _texty(value.body, str_fns) and _texty(value.orelse, str_fns)
    if isinstance(value, ast.Subscript):                  # x["...", ...]["reading"]: a text field read elsewhere
        return _const_str(value.slice) in _TEXTY_KEYS
    return False


def _top_keys(d: ast.Dict, into: dict) -> None:
    for k, v in zip(d.keys, d.values):
        if k is None and isinstance(v, ast.Dict):              # {**other}: not followed
            continue
        if _const_str(k) is not None:
            into.setdefault(_const_str(k), []).append(v)


def _own_nodes(fn: ast.AST):
    """The nodes of ``fn``'s own scope: nested functions, lambdas and classes are not entered (they are their own
    scopes, checked on their own; CodeRabbit on #486, round 2)."""
    stack = list(ast.iter_child_nodes(fn))
    while stack:
        node = stack.pop()
        yield node
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)):
            stack.extend(ast.iter_child_nodes(node))


def _reaching_sets(fn: ast.AST, name: str, before: int) -> dict:
    """Key → values set on record ``name`` by assignments in ``fn``'s own scope above line ``before``, in line order; a
    rebinding of ``name`` discards what came before (CodeRabbit on #486, round 2). Straight-line approximation: an
    assignment later in a loop body is not seen as reaching an earlier call."""
    sets: dict = {}
    assigns = sorted((n for n in _own_nodes(fn) if isinstance(n, ast.Assign) and n.lineno < before),
                     key=lambda n: (n.lineno, n.col_offset))
    for node in assigns:
        for t in node.targets:
            if isinstance(t, ast.Name) and t.id == name:
                sets = {}
                if isinstance(node.value, ast.Dict):
                    _top_keys(node.value, sets)
            elif (isinstance(t, ast.Subscript) and isinstance(t.value, ast.Name) and t.value.id == name
                  and _const_str(t.slice) is not None):
                sets.setdefault(_const_str(t.slice), []).append(node.value)
    return sets


def _filled_with_text(fn: ast.AST, rec: str, key: str, str_fns: frozenset) -> bool:
    """Every ``rec[key][...] = value`` in the function is text: the key holds a dict of words, so no numbers."""
    for n in _own_nodes(fn):                        # ``rec[key].update(...)`` can put anything there: unknown
        f = n.func if isinstance(n, ast.Call) else None
        if (isinstance(f, ast.Attribute) and f.attr == "update" and isinstance(f.value, ast.Subscript)
                and isinstance(f.value.value, ast.Name) and f.value.value.id == rec
                and _const_str(f.value.slice) == key):
            return False
    values = [n.value for n in _own_nodes(fn) if isinstance(n, ast.Assign) for t in n.targets
              if isinstance(t, ast.Subscript) and isinstance(t.value, ast.Subscript)
              and isinstance(t.value.value, ast.Name) and t.value.value.id == rec and _const_str(t.value.slice) == key]
    return bool(values) and all(_texty(v, str_fns) for v in values)


_READS_ONLY = frozenset("len print sorted list dict set tuple str repr sum max min any all enumerate zip".split())


def _comp_of_words(fn: ast.AST, value: ast.AST, str_fns: frozenset) -> bool:
    """``{k: v for ...}`` whose ``v`` is text, or ``w[k]`` where every ``w[...] = x`` above the comprehension is
    text. Unknown, so not flagged: a ``w`` the comprehension binds itself, one ``update``, ``setdefault`` or an
    augmented assignment can add to, or one handed to a helper. A rebinding inside another statement may not run, so it adds to what was there."""
    if not isinstance(value, ast.DictComp):
        return False
    v = value.value
    if _texty(v, str_fns):
        return True
    if not (isinstance(v, ast.Subscript) and isinstance(v.value, ast.Name)):
        return False
    name = v.value.id
    if any(isinstance(n, ast.Name) and n.id == name for g in value.generators for n in ast.walk(g.target)):
        return False
    values, unknown = [], True                    # until a rebinding certain to run, ``w`` may arrive holding numbers
    kinds = (ast.Assign, ast.AnnAssign, ast.AugAssign, ast.Call, ast.For, ast.AsyncFor)
    for n in sorted((n for n in _own_nodes(fn) if isinstance(n, kinds) and n.lineno < value.lineno),
                    key=lambda n: (n.lineno, n.col_offset)):
        if isinstance(n, ast.Call):
            f = n.func
            if (isinstance(f, ast.Attribute) and f.attr in ("update", "setdefault")
                    and getattr(f.value, "id", None) == name):
                return False
            if (getattr(f, "id", None) not in _READS_ONLY                    # a helper handed ``w`` may fill it
                    and any(getattr(a, "id", None) == name for a in [*n.args, *(k.value for k in n.keywords)])):
                return False
            continue
        if isinstance(n, (ast.For, ast.AsyncFor)):
            if any(isinstance(x, ast.Name) and x.id == name for x in ast.walk(n.target)):
                values, unknown = [], True
            continue
        if isinstance(n, ast.AugAssign):
            if getattr(n.target, "id", None) == name:
                return False
            continue
        if n.value is None:                                   # a bare annotation binds nothing
            continue
        for t in (n.targets if isinstance(n, ast.Assign) else [n.target]):
            if any(isinstance(x, ast.Name) and x.id == name and isinstance(x.ctx, ast.Store) for x in ast.walk(t)):
                # a rebinding: what was filled before is gone; a literal dict brings its own values
                rhs = n.value
                if isinstance(t, ast.Tuple) and isinstance(rhs, ast.Tuple) and len(t.elts) == len(rhs.elts):
                    rhs = next((v for x, v in zip(t.elts, rhs.elts) if getattr(x, "id", None) == name), rhs)
                literal = isinstance(rhs, ast.Dict) and None not in rhs.keys
                if n in fn.body:                               # certain to run: what was there is gone
                    values, unknown = (list(rhs.values), False) if literal else ([], True)
                else:
                    values, unknown = values + (list(rhs.values) if literal else []), unknown or not literal
            elif isinstance(t, ast.Subscript) and getattr(t.value, "id", None) == name:
                values.append(n.value)
    return not unknown and bool(values) and all(_texty(x, str_fns) for x in values)


def require_text_keys(text: str) -> list[tuple[int, str]]:
    """(line, key) for each write_record(path, rec, require=...) call whose required top-level key the enclosing
    function sets, on that same record (``rec[key] = ...``, ``rec = {key: ...}`` or an inline dict), to text, or
    to an empty dict it then fills only with text (``rec[key][name] = label(...)``)."""
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return []
    lines = text.splitlines()
    str_fns = frozenset(f.name for f in ast.walk(tree) if isinstance(f, (ast.FunctionDef, ast.AsyncFunctionDef))
                        and isinstance(f.returns, ast.Name) and f.returns.id == "str")
    out = []
    for fn in ast.walk(tree):
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        for call in _own_nodes(fn):
            if not (isinstance(call, ast.Call) and (getattr(call.func, "id", None) == "write_record"
                                                    or getattr(call.func, "attr", None) == "write_record")):
                continue
            if "# require:" in lines[call.lineno - 1] or len(call.args) < 2:
                continue
            keys = _required_keys(call)
            if not keys:
                continue
            rec, sets = call.args[1], {}
            if isinstance(rec, ast.Dict):
                _top_keys(rec, sets)
            elif isinstance(rec, ast.Name):
                sets = _reaching_sets(fn, rec.id, call.lineno)
            for key in keys:
                # every binding of the key is an empty dict: a later ``rec[key] = {...}`` replaces what was filled
                empty = bool(sets.get(key)) and all(isinstance(v, ast.Dict) and not v.keys for v in sets[key])
                if any(_texty(v, str_fns) or _comp_of_words(fn, v, str_fns) for v in sets.get(key, [])) or (
                        empty and isinstance(rec, ast.Name) and _filled_with_text(fn, rec.id, key, str_fns)):
                    out.append((call.lineno, key))
    return out


#: its own bytes are in its records' code hash, so the call cannot be marked; `x22_swap_read` does its write (12-28)
_TEXT_KEY_FROZEN = frozenset({"trackC_writeup/x22_swap.py"})


def rule_require_text_keys(lint: Linter) -> None:
    for py in _project_py_files():
        if "tests" in py.parts or py.as_posix().endswith(tuple(_TEXT_KEY_FROZEN)):
            continue
        try:
            text = py.read_text(encoding="utf-8")
        except UnicodeDecodeError:               # pragma: no cover - defensive
            continue
        for line, key in require_text_keys(text):
            lint.error("require-text-key", py, line,
                       f"`require=` names {key!r}, which this function sets to text; write_record refuses a "
                       "path with no numbers, after the computation (LESSONS.md 2). Name a numeric key, or "
                       "mark the call `# require: <reason>`")


# ---------------------------------------------------------------- rule 13: a frozen design names its preflight

RULE_13_WHY = """A design that freezes cites its `python -m tools.design_preflight` report's sha256 or argues its omission
(CLAUDE.md "Calibration gate"). Seven designs in a row (2026-12-14 to 12-17) froze with neither, unnoticed until a
review (LESSONS.md 6, 2026-12-17): each copied its predecessor's sections. A `design-*.md` that says "frozen" must
mention `design_preflight`. The designs frozen without it before 2026-12-17 are listed and the list only shrinks.

A design also says, on a "Tried before the freeze:" line, what was run on a planted case and what it read, or
"nothing" and why: one line for a new design that says "frozen", and one for every heading, bold or italic line saying "frozen",
"Amendment" or "Amended" beyond those in `tools/freeze_baseline.cfg` (the designs as of 2026-12-28; never add to that file).
Three controls and nulls of 12-28 (X22 X4's, X19t′'s sign rule, its permutation null) argued the preflight away, were
never run on a planted case, and each failed on its first output (LESSONS.md 6)."""

#: frozen designs that name no preflight, as of 2026-12-17 (most predate the 2026-12-03 rule); only shrinks
_PREFLIGHT_GRANDFATHERED = frozenset({
    "archive/p3_crosscoder/design-3.md",
    "archive/p4_mstate_features/design-4.md",
    "p10_cluster_function/design-10.md",
    "p1d_cluster_ensemble/design-1d.md",
    "p1e_energy_field/design-1e.md",
    "p2_eigenspectra/design-2.md",
    "p7_motifs/design-7.md",
    "p8_scale_ladder/design-8.md",
    "trackA_force/design-A2.md",
    "trackA_force/design-A3.md",
    "trackA_force/design-A.md",
    "trackB_circuit/design-B2a.md",
    "trackB_circuit/design-B2.md",
    "trackB_circuit/design-B3.md",
    "trackB_circuit/design-B7.md",
    "trackB_circuit/design-B7pc.md",
    "trackB_circuit/design-B7pcp.md",
    "trackB_circuit/design-B7pd.md",
    "trackB_circuit/design-B7p.md",
    "trackB_circuit/design-B.md",
    "trackC_writeup/design-C4.md",
    "trackC_writeup/design-C4pc.md",
    "trackC_writeup/design-C4pdf.md",
    "trackC_writeup/design-C4peg.md",
    "trackC_writeup/design-C4p.md",
    "trackC_writeup/design-C5m1.md",
    "trackC_writeup/design-C6.md",
    "trackC_writeup/design-C7.md",
    "trackC_writeup/design-C8.md",
    "trackC_writeup/design-C8pj.md",
    "trackC_writeup/design-C8p.md",
    "trackC_writeup/design-C8ps1e.md",
    "trackC_writeup/design-C9.md",
    "trackN_neurons/design-N1.md",
    "trackS_subspace/design-S4.md",
    "trackS_subspace/design-S4p.md",
    "trackT_timaeus/design-T2.md",
    "trackT_timaeus/design-T5.md",
    "trackT_timaeus/design-T5p.md",
})


#: a heading, bold, italic or bold list line that freezes something or amends it ("Amendment", "Amended", "Amendments")
_FREEZE_MARK = re.compile(r"^[ \t]*(?:#+|(?:[-*]|\d+\.)[ \t]+\*\*|\*\*|[*_](?=\S)).*(?<![a-z0-9])(?:frozen|amend(?:ed|ments?)?)(?![a-z0-9])",
                          re.I | re.M)


def freeze_baseline() -> dict:
    """{design path: its freeze and amendment marks on 2026-12-28}; a design not listed is new."""
    path = ROOT / "tools" / "freeze_baseline.cfg"
    if not path.is_file():
        return {}
    rows = (line.split() for line in path.read_text(encoding="utf-8").splitlines() if line and line[0] != "#")
    return {rel: int(n) for rel, n in rows}


def untried_freezes(text: str, old: int | None) -> int:
    """How many "Tried before the freeze:" lines ``text`` lacks; ``old`` is its baseline, None for a new design."""
    marks = len(_FREEZE_MARK.findall(text))
    need = max(marks, int(bool(re.search(r"frozen", text, re.I)))) if old is None else marks - old
    return max(0, need - text.count("Tried before the freeze:"))


def rule_design_preflight(lint: Linter) -> None:
    base = freeze_baseline()
    for p in sorted(list(ROOT.glob("*/design-*.md")) + list(ROOT.glob("*/*/design-*.md"))):
        rel = p.relative_to(ROOT).as_posix()
        if rel.split("/", 1)[0] in ("archive", "data"):
            continue
        text = p.read_text(encoding="utf-8")
        missing = untried_freezes(text, base.get(rel))
        if missing:
            lint.error("design-preflight", p, 1,
                       f"{missing} freeze or amendment with no \"Tried before the freeze:\" line: say what was run on "
                       "a planted case and what it read, or \"nothing\" and why (LESSONS.md 6)")
        if rel not in _PREFLIGHT_GRANDFATHERED and re.search(r"frozen", text, re.I) and "design_preflight" not in text:
            lint.error("design-preflight", p, 1,
                       "a frozen design names no `tools.design_preflight` report and argues no omission "
                       "(CLAUDE.md \"Calibration gate\"; LESSONS.md 6). Cite the report's sha256, or add a "
                       "\"No `tools.design_preflight` report\" section saying why")


# ---------------------------------------------------------------- rule 20: a memo or queue line cites the decision

RULE_20_WHY = """A question put to the user about a numbered item that a "Decisions taken <date>" table of
docs/state_log.md already answers, in part or whole, must cite that date (MM-DD) where it asks. A memo of 2026-12-29
recommended dropping P-ST1, which the user had dropped on 12-10 (LESSONS.md 1; CodeRabbit on #497). It checks the
date is there, not that the text agrees with the decision; only items decided in such a table are seen."""

_DECIDED_HEAD = re.compile(r"^## Decisions taken \d{4}-(\d\d-\d\d)")
_DECIDED_ROW = re.compile(r"^\| *(\d{1,3})(?: */ *(\d{1,3}))?(?: *\([^)|]*\))? *\|")


def decided_items(log: str) -> dict:
    """Item number -> the MM-DD of each decision table that holds a row for it."""
    out, day = {}, None
    for line in log.split("\n"):
        if line.startswith("## "):
            m = _DECIDED_HEAD.match(line)
            day = m.group(1) if m else None
        elif day and (m := _DECIDED_ROW.match(line)):
            for n in filter(None, m.groups()):
                out.setdefault(int(n), set()).add(day)
    return out


def asked_items(rel: str, text: str) -> list:
    """(line number, item numbers, the asking text): a decisions memo's "## N, M ·" sections, the queue's §5 lines."""
    lines, out = text.split("\n"), []
    if rel.startswith("docs/decisions_"):
        heads = [i for i, x in enumerate(lines) if x.startswith("## ")]
        for i, j in zip(heads, heads[1:] + [len(lines)]):
            if m := re.match(r"^## ([\d, ]+) ·", lines[i]):
                out.append((i + 1, [int(n) for n in re.findall(r"\d+", m.group(1))], "\n".join(lines[i:j])))
    else:
        inside = False
        for i, x in enumerate(lines):
            if x.startswith("## "):
                inside = x.startswith("## 5 ")
            elif inside and (m := re.match(r"^- ([\d, ]+)\. ", x)):
                out.append((i + 1, [int(n) for n in re.findall(r"\d+", m.group(1))], x))
    return out


def rule_memo_cites_decision(lint: Linter) -> None:
    log = ROOT / "docs" / "state_log.md"
    if not log.exists():
        return
    decided = decided_items(log.read_text(encoding="utf-8"))
    for p in sorted(ROOT.glob("docs/decisions_*.md")) + [ROOT / "docs" / "EXTENDED_STATE.md"]:
        if not p.exists():
            continue
        for line, nums, body in asked_items(p.relative_to(ROOT).as_posix(), p.read_text(encoding="utf-8")):
            for n in nums:
                for day in sorted(decided.get(n, ())):
                    if day not in body:
                        lint.error("memo-cites-decision", p, line,
                                   f"item {n} has a row in the decisions of {day} (docs/state_log.md) that this "
                                   "text does not cite: read it, then say what it settled (LESSONS.md 1)")


# ---------------------------------------------------------------- rule 14: a written commit time matches git

RULE_14_WHY = """A time written into a tracked doc next to a commit hash ("`0acbb386` ... pushed 09:42:17",
"committed at 10:58 (`b0edd75`)") is checked against that commit's committer time. Written times were guessed,
not read off the clock, on 2026-12-16 (three times) and again on 12-17 (five times, every one late by 7-23 min);
read literally, three put an event after the thing it was meant to precede (LESSONS.md 1). "committed" must equal
the commit's minute; "pushed" must fall 0-5 min after it (recorded pushes came 1-2 s after their commits; the
slips were 7-23 min late; a push genuinely delayed is marked). The written time is read in
the commit's own offset unless it carries `Z` or an explicit +/-HH:MM. A hash git cannot resolve (another repo, a
rewritten branch) is skipped; so is a line marked `<!-- time: ok -->`."""

_HASH_RE = re.compile(r"`([0-9a-f]{7,40})`")
_TIME_RE = re.compile(r"\b(committed|pushed)(?: at)?(?: `([0-9a-f]{7,40})`[,;]?)? \(?([0-2]\d):([0-5]\d)"
                      r"(?::([0-5]\d))?(?:\s*(Z|[+−-]\d{2}:\d{2}))?")
PUSH_WINDOW_MIN = 5                      # placed: recorded pushes came 1-2 s after their commits; 12-17's slips were 7-23 min


def written_commit_times(text: str) -> list[tuple[int, str, str, int, int | None, str | None]]:
    """(line, hash, verb, minute-of-day, second or None, zone or None) for each written committed/pushed time,
    paired with the hash written between the verb and the time ("pushed at `abc1234`, 09:42") or else the
    backticked hash nearest it on the same line."""
    out = []
    for n, line in enumerate(text.splitlines(), 1):
        if "<!-- time: ok -->" in line:
            continue
        hashes = [(m.start(), m.group(1)) for m in _HASH_RE.finditer(line)]
        if not hashes:
            continue
        for m in _TIME_RE.finditer(line):
            h = m.group(2) or min(hashes, key=lambda t: abs(t[0] - m.start()))[1]
            hh, mm = int(m.group(3)), int(m.group(4))
            ss = int(m.group(5)) if m.group(5) else None
            zone = m.group(6).replace("−", "-") if m.group(6) else None
            out.append((n, h, m.group(1), hh * 60 + mm, ss, zone))
    return out


def time_matches(verb: str, written_min: int, written_sec: int | None, actual_sec_of_day: int) -> bool:
    """`committed`: the written minute is the commit's (or within 60 s when seconds are written); `pushed`: the
    written time is 0-PUSH_WINDOW_MIN minutes after the commit's minute. Days wrap."""
    actual_min = actual_sec_of_day // 60
    if verb == "committed":
        if written_sec is not None:
            d = (written_min * 60 + written_sec - actual_sec_of_day + 43200) % 86400 - 43200
            return abs(d) <= 60
        return written_min == actual_min
    d = (written_min - actual_min + 720) % 1440 - 720
    return 0 <= d <= PUSH_WINDOW_MIN


def _commit_clock(h: str, zone: str | None) -> int | None:
    """The commit's committer time as seconds of day, in ``zone`` (Z, +/-HH:MM) or its own offset; None if git
    cannot resolve it."""
    try:
        out = subprocess.run(["git", "show", "-s", "--format=%ct %cI", h + "^{commit}"], cwd=ROOT,
                             capture_output=True, text=True, check=True).stdout.split()
    except (OSError, subprocess.CalledProcessError):
        return None
    if len(out) != 2:
        return None
    ts, iso = int(out[0]), out[1]
    off = zone if zone else iso[-6:]
    if off == "Z" or off in ("+00:00", "-00:00"):
        sec = 0
    else:
        sign = -1 if off[0] == "-" else 1
        sec = sign * (int(off[1:3]) * 3600 + int(off[4:6]) * 60)
    return (ts + sec) % 86400


def rule_written_commit_times(lint: Linter) -> None:
    tracked = _tracked()
    files = [p for p in tracked if p.suffix == ".md"] if tracked is not None else list(ROOT.rglob("*.md"))
    for p in files:
        rel = p.relative_to(ROOT).as_posix()
        if rel.split("/", 1)[0] in ("archive", "data") or rel == "LESSONS.md":
            continue
        try:
            text = p.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):    # pragma: no cover - defensive
            continue
        for line, h, verb, wmin, wsec, zone in written_commit_times(text):
            actual = _commit_clock(h, zone)
            if actual is None or time_matches(verb, wmin, wsec, actual):
                continue
            a = f"{actual // 3600:02d}:{actual // 60 % 60:02d}:{actual % 60:02d}"
            lint.error("written-commit-time", p, line,
                       f"`{h}` {verb} {wmin // 60:02d}:{wmin % 60:02d} but git has it committed at {a} "
                       f"({'same minute' if verb == 'committed' else f'0-{PUSH_WINDOW_MIN} min after'} expected; "
                       "LESSONS.md 1). Copy the time from `git log --date=format:%H:%M:%S`, or mark the line "
                       "`<!-- time: ok -->` with a reason")


# ---------------------------------------------------------------- rule 15: a ROADMAP §8 row opens with its status

RULE_15_WHY = """A ROADMAP §8 row is one line of up to 22 KB whose first words are often the old "left to do" list, with the
closing note at its end. A session that reads the head takes a finished unit for an open one (LESSONS.md 1: EXTENDED
STATE's X7 and X8 on 2026-12-13, C9 offered to the user as never started on 2026-12-24). Each §8 row's second cell
opens with `**Status: closed YYYY-MM-DD…`, `**Status: open since YYYY-MM-DD…` or `**Status: not opened…`."""

_ROADMAP_ROW = re.compile(r"^\| (C\d+[′p]?) \| (.*)$")
_ROADMAP_STATUS = re.compile(r"\*\*Status: (closed \d{4}-\d{2}-\d{2}|open since \d{4}-\d{2}-\d{2}|not opened)\b")


def rule_roadmap_row_status(lint: Linter) -> None:
    p = ROOT / "docs" / "ROADMAP.md"
    if not p.exists():
        return
    in_8 = False
    for n, line in enumerate(p.read_text(encoding="utf-8").split("\n"), 1):
        if line.startswith("## "):
            in_8 = line.startswith("## 8.")
        m = _ROADMAP_ROW.match(line) if in_8 else None
        if m and not _ROADMAP_STATUS.match(m.group(2)):
            lint.error("roadmap-row-status", p, n,
                       f"§8 row {m.group(1)} does not open with its status (`**Status: closed YYYY-MM-DD`, "
                       "`**Status: open since YYYY-MM-DD` or `**Status: not opened`; LESSONS.md 1)")


# ---------------------------------------------------------------- rule 16: a planted null names what it would fail on

RULE_16_WHY = """A planted null drawn from the same generator as the bar is exchangeable with it, so the gate's failure
rate is fixed by the counts and no fault in the model, the data or the wiring can trip it. Written three times (C10 U4,
12-15; X19c, 12-20; X19c′, 12-24, after X19c's code had noted the shape; LESSONS.md 6). A `design-*.md` with a planted
null says, in a sentence starting "Planted null fails if", which fault it would catch. The designs written before
2026-12-24 are listed and the list only shrinks."""

#: designs with a planted null and no such sentence, as of 2026-12-24; only shrinks
_PLANTED_NULL_GRANDFATHERED = frozenset({
    "trackA_force/design-A.md", "trackA_force/design-A2.md", "trackA_force/design-A3.md",
    "trackA_force/design-A5.md", "trackB_circuit/design-B7p.md", "trackC_writeup/design-C10.md",
    "trackC_writeup/design-C4p.md", "trackC_writeup/design-C4pc.md", "trackC_writeup/design-C5.md",
    "trackC_writeup/design-C5m1n.md", "trackC_writeup/design-C5m1z.md", "trackC_writeup/design-C5x3g.md",
    "trackC_writeup/design-C8pk.md", "trackC_writeup/design-C8pm.md", "trackC_writeup/design-C8pn.md",
    "trackC_writeup/design-C8pn2.md", "trackC_writeup/design-C8pnull.md", "trackC_writeup/design-C8po.md",
    "trackC_writeup/design-C8pop.md", "trackC_writeup/design-C8popp.md", "trackC_writeup/design-C8ps1.md",
    "trackC_writeup/design-C8ps2.md", "trackC_writeup/design-C8ps3.md", "trackC_writeup/design-C8ps3p.md",
    "trackC_writeup/design-C8ps3t.md", "trackC_writeup/design-C9.md", "trackC_writeup/design-X18.md",
    "trackC_writeup/design-X19.md", "trackC_writeup/design-X19a4.md", "trackC_writeup/design-X19c.md",
    "trackC_writeup/design-X19d.md", "trackS_subspace/design-S1.md", "trackS_subspace/design-S2.md",
    "trackT_timaeus/design-T2.md", "trackT_timaeus/design-T5.md", "trackT_timaeus/design-T5p.md",
})


def rule_planted_null_fault(lint: Linter) -> None:
    for p in sorted(list(ROOT.glob("*/design-*.md")) + list(ROOT.glob("*/*/design-*.md"))):
        rel = p.relative_to(ROOT).as_posix()
        if rel.split("/", 1)[0] in ("archive", "data") or rel in _PLANTED_NULL_GRANDFATHERED:
            continue
        text = " ".join(p.read_text(encoding="utf-8").lower().replace("*", "").split())
        if "planted null" in text and "planted null fails if" not in text:
            lint.error("planted-null-fault", p, 1,
                       "a design with a planted null does not say what it would fail on (a sentence starting "
                       "\"Planted null fails if\"). A draw from the bar's own generator checks nothing (LESSONS.md 6)")


# ---------------------------------------------------------------- rule 17: a queue row is not open once a page answers it

RULE_17_WHY = """A queue row outlives the work that answered it, and Claude offers it to the user as open. Three times on
2026-12-24 and twice on 2026-12-27 (X10, closed 12-20 as C10 U2r; Q9's rank half, read 12-24 in §16.2), the user picked
work already done (LESSONS.md 1). In `docs/EXTENDED_STATE.md`, a table row's `Blocked N` and a "Still open" clause's
`Qn` must not have a dated or closed section heading (a status page for Blocked, the row's MATH file for Qn), unless the
key is followed by "(after …)" saying what is left."""

_QUEUE_ROW = re.compile(r"^\| [XW]\d+[a-z′]*(?:-[A-Za-z0-9]+)? \|")
_DATED_HEADING = re.compile(r"^#{2,3} .*(closed|\(20\d\d-\d\d-\d\d)")
_ITEM = r"\d+(?:\s*[–-]\s*\d+)?"
#: "Blocked 158, 163–165": a later number followed by a word ("Blocked 40, 3 seeds") is not part of the list
_BLOCKED_LIST = re.compile(rf"\bBlocked ({_ITEM}(?:\s*,\s*{_ITEM}\b(?!\s*[A-Za-z%]))*)(\s*\(after )?")
_Q_KEY = re.compile(r"\b(Q\d+)\b(?!\s*\(after )")


def _dated_headings(paths) -> List[str]:
    return [l for p in paths for l in p.read_text(encoding="utf-8").split("\n") if _DATED_HEADING.match(l)]


def _blocked_keys(line: str) -> list:
    """Every Blocked number a row names, ranges expanded; "(after …)" excepts the list's last item only."""
    out = []
    for m in _BLOCKED_LIST.finditer(line):
        items = [i for i in re.split(r"\s*,\s*", m.group(1))]
        for item in items[:-1] if m.group(2) else items:
            ends = [int(n) for n in re.findall(r"\d+", item)]
            out += [str(k) for k in range(ends[0], ends[-1] + 1)]
    return out


def rule_queue_row_answered(lint: Linter) -> None:
    p = ROOT / "docs" / "EXTENDED_STATE.md"
    if not p.exists():
        return
    status = _dated_headings(sorted(ROOT.glob("*/status-*.md")))
    math_name, maths = None, {}
    for n, line in enumerate(p.read_text(encoding="utf-8").split("\n"), 1):
        row, still = bool(_QUEUE_ROW.match(line)), line.find("Still open")
        if row:
            m = re.search(r"MATH_[A-Z_]+\.md", line)
            math_name = m.group(0) if m else None
            for k in _blocked_keys(line):
                hit = next((h for h in status if re.search(rf"\bBlocked {k}\b", h)), None)
                if hit:
                    lint.error("queue-row-answered", p, n,
                               f"row names Blocked {k}, which has a closed or dated page ({hit[:70]}…); close the "
                               f"row, or write \"Blocked {k} (after …)\" with what is left (LESSONS.md 1)")
        if still < 0:
            continue
        name = re.search(r"MATH_[A-Z_]+\.md", line)
        name = name.group(0) if name else math_name
        if not name or not (ROOT / name).exists():
            continue
        heads = maths.setdefault(name, _dated_headings([ROOT / name]))
        for k in _Q_KEY.findall(line[still:].split("|")[0]):
            hit = next((h for h in heads if re.search(rf"\b{k}\b", h)), None)
            if hit:
                lint.error("queue-row-answered", p, n,
                           f"\"Still open\" names {k}, which has a dated section in {name} ({hit[:70]}…); drop it, "
                           f"or write \"{k} (after §N: …)\" with what is left (LESSONS.md 1)")


# ---------------------------------------------------------------- rule 18: the queue holds open work only

RULE_18_WHY = """Rows in `docs/EXTENDED_STATE.md` kept their finished parts in place ("(d) done…, (e) done…; open: …"), struck
lines and closed-ID lists, so a reader took finished work for open and offered it again (LESSONS.md 1, 2026-12-29, the
user's report). The queue says only what is left: a finished, dropped or answered item is removed, its text to
`docs/state_log.md`."""

_CLOSURE = re.compile(r"~~|\b(?:done|closed(?![- ](?:form|loop))|answered|dropped(?! from)|superseded|finished|resolved|"
                      r"withdrawn|decided|nothing left|read \d\d-\d\d)\b", re.IGNORECASE)


def rule_queue_open_only(lint: Linter) -> None:
    p = ROOT / "docs" / "EXTENDED_STATE.md"
    if not p.exists():
        return
    in_queue = False                       # the header states the rule, in the words the rule refuses
    for n, line in enumerate(p.read_text(encoding="utf-8").split("\n"), 1):
        in_queue = in_queue or line.startswith("## 1 ")
        m = _CLOSURE.search(line) if in_queue else None
        if m:
            lint.error("queue-open-only", p, n,
                       f"{m.group(0)!r} in the queue: say only what is left, and move the finished part to "
                       "docs/state_log.md (LESSONS.md 1)")


# ---------------------------------------------------------------- rule 19: a result page names the queue rows it closes

RULE_19_WHY = """A result is written in a status page and the queue row that offered it lives in another file, often under
another ID (X10 closed as C10 U2r; X19a‴ answered by X19a⁗), so nothing made closing one touch the other (LESSONS.md 1).
A status page dated 2026-12-29 or later carries `**Queue:** closes <ids>` or `**Queue:** closes nothing`. An ID is
`X…`, `W…` or `Blocked N`, comma-separated; anything else is refused, not skipped. None may still be in
`docs/EXTENDED_STATE.md`, and `X22` also covers the rows `X22-*`."""

QUEUE_LINE_FROM = "2026-12-29"
_PAGE_HEAD = re.compile(r"^(#{2,3}) .*(?:on one page|closed)", re.IGNORECASE)
_QUEUE_LINE = re.compile(r"^\*\*Queue:\*\* closes (.+)$")
_CLOSE_ID = re.compile(r"X\d+[a-z′″‴⁗]*(?:-[A-Za-z0-9]+)?|W\d+|Blocked \d+")
_ROW_ID = re.compile(r"^\| ([^|\s]+) \|")
_OLD_ITEM = re.compile(r"^- (\d+(?:, \d+)*)\.")
_BOLD_ITEM = re.compile(r"^- \*\*(" + _CLOSE_ID.pattern + r")\*\*")


def _queued_ids(path: Path) -> set:
    """Every ID the queue still holds: table rows' first cells, §5's numbered items as `Blocked N`, and bullets that
    open with a bold ID (`- **X19t6** …`, §6)."""
    ids = set()
    for line in path.read_text(encoding="utf-8").split("\n") if path.exists() else []:
        if m := _ROW_ID.match(line):
            ids.add(m.group(1))
        elif m := _OLD_ITEM.match(line):
            ids.update(f"Blocked {n}" for n in m.group(1).split(", "))
        elif m := _BOLD_ITEM.match(line):
            ids.add(m.group(1))
    return ids


def rule_page_queue_line(lint: Linter) -> None:
    queued = _queued_ids(ROOT / "docs" / "EXTENDED_STATE.md")
    for p in sorted(ROOT.glob("*/status-*.md")):
        lines = p.read_text(encoding="utf-8").split("\n")
        for n, line in enumerate(lines):
            head = _PAGE_HEAD.match(line)
            dates = re.findall(r"20\d\d-\d\d-\d\d", line) if head else []
            if not dates or max(dates) < QUEUE_LINE_FROM:
                continue
            stop = tuple("#" * k + " " for k in range(2, len(head.group(1)) + 1))   # a heading at this level or above
            end = next((i for i in range(n + 1, len(lines)) if lines[i].startswith(stop)), len(lines))
            named = [m.group(1) for m in map(_QUEUE_LINE.match, lines[n + 1:end]) if m]
            if not named:
                lint.error("page-queue-line", p, n + 1,
                           "page has no `**Queue:** closes <ids>` (or `closes nothing`) line (LESSONS.md 1)")
            for ids in named:
                for k in (s.strip(" .`") for s in ids.split(",")):
                    if k == "nothing":
                        continue
                    if not _CLOSE_ID.fullmatch(k):
                        lint.error("page-queue-line", p, n + 1,
                                   f"{k!r} is not an ID (`X…`, `W…`, `Blocked N`, comma-separated)")
                    elif k in queued or any(q.startswith(k + "-") for q in queued):
                        lint.error("page-queue-line", p, n + 1,
                                   f"page closes {k}, still in docs/EXTENDED_STATE.md: remove it")


# ---------------------------------------------------------------- rule 21: a Parked item carried to the queue names its row

RULE_21_WHY = """A close-out carries each Parked item "to X". When X was the queue, the pointer said only "carried to
`docs/EXTENDED_STATE.md` §6", so nothing checked that the item arrived there, or noticed when its row left without a
page closing it (the queue's §6 asked for this lint, 2026-12-29). On a page dated 2026-12-31 or later, "carried to
`docs/EXTENDED_STATE.md`" (or "to the queue") names the row in backticks, an ID as rule 19's (a §6 item takes one as a
leading bold `- **X…**`). The ID must be a queue row, be named in `STATE.md`, or be closed by some page's
`**Queue:** closes` line."""

CARRIED_FROM = "2026-12-31"
_CARRIED = re.compile(r"carried to (?:`docs/EXTENDED_STATE\.md`|the queue)([^;\n]*)")


def _closed_ids(paths) -> set:
    """Every ID some page's `**Queue:** closes` line names."""
    out = set()
    for p in paths:
        for line in p.read_text(encoding="utf-8").split("\n"):
            if m := _QUEUE_LINE.match(line):
                out.update(k.strip(" .`") for k in m.group(1).split(","))
    return out


def rule_carried_pointer(lint: Linter) -> None:
    pages = sorted(ROOT.glob("*/status-*.md"))
    state = ROOT / "STATE.md"
    known = (_queued_ids(ROOT / "docs" / "EXTENDED_STATE.md") | _closed_ids(pages)
             | set(_CLOSE_ID.findall(state.read_text(encoding="utf-8")) if state.exists() else []))
    for p in pages:
        lines = p.read_text(encoding="utf-8").split("\n")
        since = None                                     # the level of the dated page being read, if new enough
        for n, line in enumerate(lines, 1):
            if head := _PAGE_HEAD.match(line):
                dates = re.findall(r"20\d\d-\d\d-\d\d", line)
                since = len(head.group(1)) if dates and max(dates) >= CARRIED_FROM else None
                continue
            if since and re.match(r"#{2,%d} " % since, line):
                since = None
            if not since:
                continue
            for m in _CARRIED.finditer(line):
                ids = [t for t in re.findall(r"`([^`]+)`", m.group(1)) if _CLOSE_ID.fullmatch(t)]
                if not ids:
                    lint.error("carried-pointer", p, n,
                               "carried to the queue without its row's ID in backticks (`X…`; a §6 item takes "
                               "a leading bold `- **X…**`) (LESSONS.md 1)")
                elif ids[0] not in known:                # exact: `X22` in STATE does not hold `X22-tilt`
                    lint.error("carried-pointer", p, n,
                               f"carried to {ids[0]}, which is not in docs/EXTENDED_STATE.md, STATE.md, or any "
                               "page's `**Queue:** closes` line: add the row (LESSONS.md 1)")


RULES = [
    ("orphan-module",         rule_no_orphan_modules,        RULE_1_WHY),
    ("test-tier-marker",      rule_test_tier_markers,        RULE_2_WHY),
    ("hand-synced-constant",  rule_no_hand_synced_constants, RULE_3_WHY),
    ("stale-status",          rule_status_doc_staleness,     RULE_4_WHY),
    ("threshold-provenance",  rule_threshold_provenance,     RULE_5_WHY),
    ("startup-doc-cap",       rule_startup_doc_caps,         RULE_6_WHY),
    ("cited-md-path",         rule_cited_md_paths,           RULE_7_WHY),
    ("phase-card",            rule_phase_cards,              RULE_8_WHY),
    ("pyproject-packages",    rule_pyproject_packages,       RULE_9_WHY),
    ("lit-index-row",         rule_lit_index_rows,           RULE_10_WHY),
    ("json-writer",           rule_json_writer,              RULE_11_WHY),
    ("require-text-key",      rule_require_text_keys,        RULE_12_WHY),
    ("design-preflight",      rule_design_preflight,         RULE_13_WHY),
    ("written-commit-time",   rule_written_commit_times,     RULE_14_WHY),
    ("roadmap-row-status",    rule_roadmap_row_status,       RULE_15_WHY),
    ("planted-null-fault",    rule_planted_null_fault,       RULE_16_WHY),
    ("queue-row-answered",    rule_queue_row_answered,       RULE_17_WHY),
    ("queue-open-only",       rule_queue_open_only,          RULE_18_WHY),
    ("page-queue-line",       rule_page_queue_line,          RULE_19_WHY),
    ("memo-cites-decision",   rule_memo_cites_decision,      RULE_20_WHY),
    ("carried-pointer",       rule_carried_pointer,          RULE_21_WHY),
]


def main(argv: List[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", action="store_true",
                    help="print each rule and the defect it exists to prevent")
    ap.add_argument("--warnings-as-errors", action="store_true",
                    help="fail the run on warnings too")
    args = ap.parse_args(argv)

    if args.list:
        for name, _, why in RULES:
            print(f"\n=== {name} ===\n{why}")
        return 0

    lint = Linter()
    for _, fn, _ in RULES:
        fn(lint)

    errors = [f for f in lint.findings if f.severity == "error"]
    warnings = [f for f in lint.findings if f.severity == "warning"]

    for f in errors:
        print(f.render())
    for f in warnings:
        print(f.render())

    print(f"\n{len(errors)} error(s), {len(warnings)} warning(s) "
          f"across {len(RULES)} rules.")
    if errors or (args.warnings_as_errors and warnings):
        return 1
    print("repo hygiene OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
