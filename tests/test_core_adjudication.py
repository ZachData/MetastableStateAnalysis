"""
tests/test_core_adjudication.py — the emission layer (archive/POPPER_PLAN-done.md §B4).

The refusals are the part worth testing hardest. `core/evalues.py` has a proof
behind it; this module has a *policy* behind it, and a policy only holds if the
paths that would violate it actually raise. Half of what follows is checking
that things do NOT happen.

Every test builds its own registry and adjudications directory in tmp_path
rather than touching `claims/`. That is not only hygiene: the real ledger is
append-only by design (adjudicate refuses to overwrite), so a test that wrote
into it would leave a record no later run could clear.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

# Tier: pure -- this module's whole test set passes with torch,
# transformers, scikit-learn and matplotlib all unimportable. Measured,
# not assumed; see pyproject.toml [tool.pytest.ini_options].markers.
pytestmark = pytest.mark.pure

from core.adjudication import (
    AdjudicationRefused,
    adjudicate,
    adjudicate_if_registered,
    all_claim_processes,
    claim_process,
    hash_artifact,
    load_adjudications,
    registry_entry,
    verify_ledger,
)
from core.evalues import EProcess, calibrate, log_calibrate


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _entry(pid, claim="H-TEST", evaluable="e-value", relevance=1.0, status="active"):
    d = {
        "id": pid, "claim": claim, "statement": f"{pid} statement",
        "h0": f"{pid} null", "h1": f"{pid} alternative",
        "falsifier": "opposite direction", "instrument": "test",
        "cost": "R", "evaluable": evaluable,
        "null_construction": "permutation over the matched baseline",
        "relevance": relevance, "source": "test",
        "registered_commit": "abc123", "registered_date": "2026-01-01",
        "registered_provenance": "gated", "superseded_by": None, "notes": "",
        "status": status,
    }
    if status == "dormant":
        d["dormant_reason"] = "instrument archived (test fixture)"
    return d


@pytest.fixture(autouse=True)
def _default_ledger_is_scratch(request, tmp_path, monkeypatch):
    """Every test but the real-ledger read sees a scratch default ledger, so a mutant that writes to
    the default directory (x_adjudicate__mutmut_165, 167) cannot leave a record that a later
    mutant's run then trips over, which made every later mutant read "killed" (/challenge-pr on
    #433, finding 1)."""
    if request.node.name == "test_real_ledger_verifies":
        return
    import core.adjudication as _adj
    monkeypatch.setattr(_adj, "ADJUDICATIONS_DIR", tmp_path / "_default_ledger")


@pytest.fixture
def registry():
    return {
        "schema_version": 1, "kappa": 0.5, "alpha": 0.05,
        "relevance_threshold": 0.6,
        "predictions": [
            _entry("T-OK1"),
            _entry("T-OK2"),
            _entry("T-MEASURE", evaluable="measurement"),
            _entry("T-NEEDSNULL", evaluable="needs-null"),
            _entry("T-IRRELEVANT", relevance=0.4),
            _entry("T-DORMANT", status="dormant"),
            _entry("T-OTHERCLAIM", claim="H-OTHER"),
        ],
    }


@pytest.fixture
def ledger(tmp_path):
    d = tmp_path / "adjudications"
    d.mkdir()
    return d


# ---------------------------------------------------------------------------
# Refusals -- the policy
# ---------------------------------------------------------------------------

class TestRefusals:

    def test_unregistered_prediction_refused(self, registry, ledger):
        with pytest.raises(AdjudicationRefused, match="no entry in claims/registry.json"):
            adjudicate("T-GHOST", 0.01, [], registry=registry, adjudications_dir=ledger)

    def test_measurement_refused(self, registry, ledger):
        """
        The load-bearing refusal. A `measurement` entry has no valid null by
        construction (P-H1 is the real instance: Wendel's theorem gives
        probability 1 for d > n), so an e-value from it would be evidence
        extracted from a theorem -- and because e-values multiply it would void
        the guarantee for every other prediction on the claim.
        """
        with pytest.raises(AdjudicationRefused) as exc:
            adjudicate("T-MEASURE", 0.001, [], registry=registry, adjudications_dir=ledger)
        assert "'measurement'" in str(exc.value)
        assert "multiply" in str(exc.value)
        assert not list(ledger.glob("*.json"))     # nothing written

    def test_needs_null_refused(self, registry, ledger):
        with pytest.raises(AdjudicationRefused, match="needs-null"):
            adjudicate("T-NEEDSNULL", 0.001, [], registry=registry, adjudications_dir=ledger)

    def test_dormant_refused(self, registry, ledger):
        """
        A dormant prediction has a perfectly valid null and a perfectly valid
        falsifier -- what it does not have is an instrument. Emitting an e-value
        for it would mean the number came from somewhere other than the
        apparatus it was registered against.
        """
        with pytest.raises(AdjudicationRefused) as exc:
            adjudicate("T-DORMANT", 0.001, [], registry=registry, adjudications_dir=ledger)
        assert "dormant" in str(exc.value)
        assert "has NOT been withdrawn" in str(exc.value)
        assert not list(ledger.glob("*.json"))

    def test_dormant_refused_even_though_it_is_an_e_value_entry(self, registry, ledger):
        """
        status and evaluable are orthogonal, and this is the case that proves it:
        T-DORMANT is classified `e-value` -- its null is sound -- and is still
        refused. A single combined field would have had to pick one meaning and
        would have lost the other.
        """
        assert registry_entry("T-DORMANT", registry).evaluable == "e-value"
        with pytest.raises(AdjudicationRefused):
            adjudicate("T-DORMANT", 0.001, [], registry=registry, adjudications_dir=ledger)

    def test_below_relevance_floor_refused(self, registry, ledger):
        with pytest.raises(AdjudicationRefused, match="relevance"):
            adjudicate("T-IRRELEVANT", 0.001, [], registry=registry, adjudications_dir=ledger)

    def test_double_adjudication_refused(self, registry, ledger):
        adjudicate("T-OK1", 0.01, [], registry=registry, adjudications_dir=ledger)
        with pytest.raises(AdjudicationRefused, match="already been adjudicated"):
            adjudicate("T-OK1", 0.0001, [], registry=registry, adjudications_dir=ledger)

    def test_double_adjudication_does_not_overwrite(self, registry, ledger):
        """A refused re-adjudication must leave the original record untouched."""
        adjudicate("T-OK1", 0.01, [], registry=registry, adjudications_dir=ledger)
        before = (ledger / "T-OK1.json").read_text()
        with pytest.raises(AdjudicationRefused):
            adjudicate("T-OK1", 1e-9, [], registry=registry, adjudications_dir=ledger)
        assert (ledger / "T-OK1.json").read_text() == before

    def test_refusal_is_not_a_valueerror(self, registry, ledger):
        """
        A numeric pipeline wrapping `except ValueError` must not swallow a
        refusal: a swallowed refusal looks exactly like an adjudication that
        was never requested.
        """
        assert not issubclass(AdjudicationRefused, ValueError)


# ---------------------------------------------------------------------------
# Emission
# ---------------------------------------------------------------------------

class TestEmission:

    def test_record_written_with_expected_fields(self, registry, ledger):
        rec = adjudicate("T-OK1", 0.01, ["deadbeef"], run_manifest={"model": "x"},
                         test_name="mannwhitneyu, one-sided greater",
                         registry=registry, adjudications_dir=ledger)
        assert (ledger / "T-OK1.json").exists()
        on_disk = json.loads((ledger / "T-OK1.json").read_text())
        assert on_disk == rec
        for key in ("prediction_id", "claim", "p_value", "e_value", "kappa", "alpha",
                    "artifact_hashes", "run_manifest", "adjudicated_at",
                    "claim_log_E_after", "claim_E_after", "claim_decision_after",
                    "test_name", "schema_version"):
            assert key in rec
        assert rec["e_value"] == pytest.approx(calibrate(0.01, 0.5))
        assert rec["test_name"] == "mannwhitneyu, one-sided greater"

    def test_dry_run_writes_nothing(self, registry, ledger):
        rec = adjudicate("T-OK1", 0.01, [], registry=registry,
                         adjudications_dir=ledger, dry_run=True)
        assert rec["prediction_id"] == "T-OK1"
        assert not list(ledger.glob("*.json"))

    def test_missing_artifact_hashes_is_recorded_not_silent(self, registry, ledger):
        """
        Gate rule 3 reads artifact hashes. An adjudication with none is allowed
        (synthetic tests have no artifacts) but must say so in the record --
        otherwise a reader cannot tell "no artifacts" from "nobody recorded
        them", and the gate silently checks nothing.
        """
        rec = adjudicate("T-OK1", 0.01, [], registry=registry, adjudications_dir=ledger)
        assert "NO ARTIFACT HASHES RECORDED" in rec["notes"]

    def test_notes_preserved_alongside_the_warning(self, registry, ledger):
        rec = adjudicate("T-OK1", 0.01, [], notes="synthetic fixture",
                         registry=registry, adjudications_dir=ledger)
        assert "synthetic fixture" in rec["notes"]
        assert "NO ARTIFACT HASHES" in rec["notes"]

    def test_accumulates_across_a_claim(self, registry, ledger):
        a = adjudicate("T-OK1", 0.01, ["h1"], registry=registry, adjudications_dir=ledger)
        b = adjudicate("T-OK2", 0.05, ["h2"], registry=registry, adjudications_dir=ledger)
        assert a["claim_sequence_index"] == 1
        assert b["claim_sequence_index"] == 2
        assert b["claim_E_after"] == pytest.approx(calibrate(0.01) * calibrate(0.05))

    def test_other_claims_are_unaffected(self, registry, ledger):
        adjudicate("T-OK1", 1e-6, ["h1"], registry=registry, adjudications_dir=ledger)
        procs = all_claim_processes(ledger, registry)
        assert len(procs["H-TEST"].adjudications) == 1
        assert len(procs["H-OTHER"].adjudications) == 0
        assert procs["H-OTHER"].E == pytest.approx(1.0)

    def test_next_p_needed_reported(self, registry, ledger):
        rec = adjudicate("T-OK1", 0.5, ["h1"], registry=registry, adjudications_dir=ledger)
        assert 0.0 < rec["next_p_needed"] < 1.0

    def test_decision_crosses_threshold(self, registry, ledger):
        rec = adjudicate("T-OK1", 1e-6, ["h1"], registry=registry, adjudications_dir=ledger)
        assert rec["claim_decision_after"] == "reject_null"

    def test_weak_evidence_is_not_acceptance(self, registry, ledger):
        rec = adjudicate("T-OK1", 0.95, ["h1"], registry=registry, adjudications_dir=ledger)
        assert rec["claim_E_after"] < 1.0
        assert rec["claim_decision_after"] == "insufficient_evidence"


# ---------------------------------------------------------------------------
# Non-raising wrapper, for phase runners
# ---------------------------------------------------------------------------

class TestAdjudicateIfRegistered:

    def test_none_p_value_is_not_a_refusal(self, registry, ledger):
        """
        `compare_induction_vs_semantic` returns mwu_pvalue=None when there are
        too few heads to test. That is "the test could not run", not a policy
        violation, and must pass through quietly.
        """
        assert adjudicate_if_registered("T-OK1", None, registry=registry,
                                        adjudications_dir=ledger) is None
        assert not list(ledger.glob("*.json"))

    def test_refusal_returns_none_and_reports(self, registry, ledger, capsys):
        out = adjudicate_if_registered("T-MEASURE", 0.01, registry=registry,
                                       adjudications_dir=ledger)
        assert out is None
        assert "adjudication refused" in capsys.readouterr().err

    def test_success_returns_the_record(self, registry, ledger):
        rec = adjudicate_if_registered("T-OK1", 0.01, ["h"], registry=registry,
                                       adjudications_dir=ledger)
        assert rec is not None and rec["prediction_id"] == "T-OK1"


# ---------------------------------------------------------------------------
# The ledger reads back, and verifies itself
# ---------------------------------------------------------------------------

class TestLedger:

    def test_ordered_by_adjudication_time_not_filename(self, registry, ledger):
        """
        An e-process is a sequence; the interim E is what optional stopping is
        valid against. Sorting by filename would give the right final product
        with the wrong trajectory.
        """
        adjudicate("T-OK2", 0.2, ["h"], registry=registry, adjudications_dir=ledger)
        adjudicate("T-OK1", 0.3, ["h"], registry=registry, adjudications_dir=ledger)
        ids = [r["prediction_id"] for r in load_adjudications(ledger)]
        assert ids == ["T-OK2", "T-OK1"]        # adjudication order, not alphabetical

    def test_process_rebuilds_from_records(self, registry, ledger):
        adjudicate("T-OK1", 0.02, ["h"], registry=registry, adjudications_dir=ledger)
        adjudicate("T-OK2", 0.4, ["h"], registry=registry, adjudications_dir=ledger)
        proc = claim_process("H-TEST", ledger, registry)
        assert proc.E == pytest.approx(calibrate(0.02) * calibrate(0.4))

    def test_replay_keeps_a_non_default_alpha_and_kappa(self, registry, ledger):
        """
        `claim_process` and `verify_ledger` rebuild through
        `EProcess.from_record` with the registry alpha and each record kappa. At
        the defaults (0.05, 0.5) a replay that dropped either would still
        agree with the record. At p = 0.012, kappa 0.3 gives e ~ 6.6 and
        kappa 0.5 gives ~ 4.6, either side of 1/alpha = 5, so each decides.
        """
        registry.update(kappa=0.3, alpha=0.2)
        rec = adjudicate("T-OK1", 0.012, ["h"], registry=registry, adjudications_dir=ledger)
        assert (rec["kappa"], rec["alpha"]) == (0.3, 0.2)
        assert rec["claim_log_E_after"] == pytest.approx(log_calibrate(0.012, 0.3))
        assert rec["claim_decision_after"] == "reject_null"

        proc = claim_process("H-TEST", ledger, registry)
        assert proc.alpha == 0.2 and [a.kappa for a in proc.adjudications] == [0.3]
        assert proc.decision() == "reject_null"
        assert verify_ledger(ledger, registry) == []
        # Each record's own kappa is replayed, not the registry's current one,
        assert verify_ledger(ledger, {**registry, "kappa": 0.5}) == []
        # while alpha is the registry's current one, and every record's stored
        # alpha is compared with it (STATE 212 (9)): caught where it flips a
        # stored decision (0.05) and where it does not (0.3).
        at_05 = verify_ledger(ledger, {**registry, "alpha": 0.05})
        assert any("claim_decision_after" in p for p in at_05)
        assert any("stored alpha 0.2" in p for p in at_05)
        assert [p for p in verify_ledger(ledger, {**registry, "alpha": 0.3})] == [
            "T-OK1: stored alpha 0.2 != the registry's 0.3; alpha is frozen once anything "
            "is adjudicated (a change is a new ledger, not an edit of stored records)"]

    def test_a_record_without_alpha_is_a_problem(self, registry, ledger):
        adjudicate("T-OK1", 0.02, ["h"], registry=registry, adjudications_dir=ledger)
        f = ledger / "T-OK1.json"
        rec = json.loads(f.read_text())
        del rec["alpha"]
        f.write_text(json.dumps(rec))
        assert any("no stored alpha" in p for p in verify_ledger(ledger, registry))

    def test_replay_goes_through_from_record(self, registry, ledger, monkeypatch):
        """`claim_process` and `verify_ledger` replay only through
        `EProcess.from_record` (STATE 212 (9)); its input carries no stored
        e-value, so a hand-edited one cannot survive the reload."""
        adjudicate("T-OK1", 0.02, ["h"], registry=registry, adjudications_dir=ledger)
        adjudicate("T-OK2", 0.4, ["h"], registry=registry, adjudications_dir=ledger)
        seen = []
        real = EProcess.from_record.__func__

        def spy(cls, record):
            seen.append(record)
            return real(cls, record)
        monkeypatch.setattr(EProcess, "from_record", classmethod(spy))
        proc = claim_process("H-TEST", ledger, registry)
        assert proc.E == pytest.approx(calibrate(0.02) * calibrate(0.4))
        assert len(seen) == 1 and seen[0]["alpha"] == registry["alpha"]
        assert [set(e) for e in seen[0]["experiments"]] == [
            {"prediction_id", "p_value", "kappa"}] * 2
        del seen[:]
        assert verify_ledger(ledger, registry) == []
        assert seen and all(set(e) == {"prediction_id", "p_value", "kappa"}
                            for r in seen for e in r["experiments"])

    def test_verify_clean_ledger(self, registry, ledger):
        adjudicate("T-OK1", 0.02, ["h"], registry=registry, adjudications_dir=ledger)
        adjudicate("T-OK2", 0.4, ["h"], registry=registry, adjudications_dir=ledger)
        assert verify_ledger(ledger, registry) == []

    def test_verify_catches_a_hand_edited_e_value(self, registry, ledger):
        adjudicate("T-OK1", 0.02, ["h"], registry=registry, adjudications_dir=ledger)
        f = ledger / "T-OK1.json"
        rec = json.loads(f.read_text())
        rec["e_value"] = 9999.0
        f.write_text(json.dumps(rec))
        problems = verify_ledger(ledger, registry)
        assert any("has been edited" in p for p in problems)

    def test_verify_catches_a_hand_edited_decision(self, registry, ledger):
        adjudicate("T-OK1", 0.5, ["h"], registry=registry, adjudications_dir=ledger)
        f = ledger / "T-OK1.json"
        rec = json.loads(f.read_text())
        rec["claim_decision_after"] = "reject_null"
        f.write_text(json.dumps(rec))
        problems = verify_ledger(ledger, registry)
        assert any("claim_decision_after" in p for p in problems)

    def test_verify_catches_a_deleted_record(self, registry, ledger):
        """Deleting an earlier record changes every later record's claimed E."""
        adjudicate("T-OK1", 0.02, ["h"], registry=registry, adjudications_dir=ledger)
        adjudicate("T-OK2", 0.4, ["h"], registry=registry, adjudications_dir=ledger)
        (ledger / "T-OK1.json").unlink()
        problems = verify_ledger(ledger, registry)
        assert any("does not match the replayed" in p for p in problems)

    def test_verify_catches_a_dormant_record(self, registry, ledger):
        """
        `adjudicate` cannot produce one, but a hand-written file can -- and a
        dormant prediction silently contributing to a claim is exactly the thing
        the status exists to prevent.
        """
        (ledger / "T-DORMANT.json").write_text(json.dumps({
            "prediction_id": "T-DORMANT", "claim": "H-TEST", "p_value": 0.001,
            "e_value": calibrate(0.001), "kappa": 0.5,
            "adjudicated_at": "2026-01-01T00:00:00+00:00",
            "claim_log_E_after": 0.0, "claim_decision_after": "reject_null",
        }))
        problems = verify_ledger(ledger, registry)
        assert any("dormant" in p for p in problems)

    def test_withdrawn_refused_and_caught_by_verify(self, registry, ledger):
        """`withdrawn` (2026-11-01, `CLAIM-C`) is refused like dormant, and a
        hand-written record for one is caught. Its own entry, so the fixture's
        per-claim counts are unchanged for the other tests."""
        w = _entry("T-WITHDRAWN", status="withdrawn")
        w["withdrawn_reason"], w["withdrawn_date"] = "retired (test fixture)", "2026-11-01"
        registry["predictions"].append(w)
        with pytest.raises(AdjudicationRefused, match="withdrawn"):
            adjudicate("T-WITHDRAWN", 0.001, [], registry=registry, adjudications_dir=ledger)
        assert not (ledger / "T-WITHDRAWN.json").exists()
        (ledger / "T-WITHDRAWN.json").write_text(json.dumps({
            "prediction_id": "T-WITHDRAWN", "claim": "H-TEST", "p_value": 0.001,
            "e_value": calibrate(0.001), "kappa": 0.5,
            "adjudicated_at": "2026-01-01T00:00:00+00:00",
            "claim_log_E_after": 0.0, "claim_decision_after": "reject_null",
        }))
        assert any("withdrawn" in p for p in verify_ledger(ledger, registry))

    def test_verify_catches_a_record_that_should_not_exist(self, registry, ledger):
        """
        A record for a `measurement` prediction cannot be produced by
        `adjudicate`, but it can be produced by hand -- and that is exactly the
        thing that would silently void a claim's guarantee.
        """
        (ledger / "T-MEASURE.json").write_text(json.dumps({
            "prediction_id": "T-MEASURE", "claim": "H-TEST", "p_value": 0.001,
            "e_value": calibrate(0.001), "kappa": 0.5,
            "adjudicated_at": "2026-01-01T00:00:00+00:00",
            "claim_log_E_after": 0.0, "claim_decision_after": "reject_null",
        }))
        problems = verify_ledger(ledger, registry)
        assert any("must not contribute" in p for p in problems)


class TestHashing:

    def test_hash_is_of_bytes_not_path(self, tmp_path):
        a, b = tmp_path / "a.bin", tmp_path / "b.bin"
        a.write_bytes(b"same"); b.write_bytes(b"same")
        assert hash_artifact(a) == hash_artifact(b)
        b.write_bytes(b"different")
        assert hash_artifact(a) != hash_artifact(b)


class TestRegistryEntry:

    def test_entry_fields_read_through(self, registry):
        e = registry_entry("T-OK1", registry)
        assert e.claim == "H-TEST"
        assert e.evaluable == "e-value"
        assert e.relevance == 1.0


class TestRealRegistry:
    """
    Against the project's actual claims/registry.json, so the module cannot
    drift from the file it exists to read.
    """

    def test_real_registry_loads_and_every_claim_has_a_process(self):
        procs = all_claim_processes()
        assert set(procs) >= {"H-RESIST", "H-TRANSFER", "H-EMERGE", "H-OPERATOR", "H-BRIDGE"}

    def test_real_ledger_verifies(self):
        assert verify_ledger() == []

    def test_p6_i1_is_dormant_since_the_archive(self):
        """
        P6-I1 was the first prediction threaded end to end (POPPER_PLAN.md
        B6-first). Phase 6 moved to archive/ on 2026-08-22, so it is now dormant:
        still `e-value` (the Mann-Whitney U is a valid test and always was),
        still registered, still carrying its falsifier -- and unadjudicable,
        because the module that produces its p-value is frozen.
        """
        e = registry_entry("P6-I1")
        assert e.evaluable == "e-value"
        assert e.status == "dormant"
        assert "archive" in e.dormant_reason.lower()

    def test_every_dormant_entry_states_why(self):
        """A prediction taken out of circulation with no reason on record is
        indistinguishable from one quietly dropped."""
        from core.adjudication import load_registry
        for p in load_registry()["predictions"]:
            if p.get("status") == "dormant":
                assert p.get("dormant_reason", "").strip(), p["id"]

    def test_phase7_predictions_are_registered_and_active(self):
        """
        Phase 7 is H-BRIDGE's live instrument; its predictions must be in the
        registry and adjudicable in principle. P-I1..P-I4 came from main;
        P-I5, P-ST1, P-AB1, P-SA1 were folded in from the deleted
        docs/PARTICLE_ONTOLOGY.md.
        """
        for pid in ("P-I1", "P-I2", "P-I3", "P-I4", "P-I5", "P-ST1", "P-AB1", "P-SA1"):
            e = registry_entry(pid)
            assert e.claim == "H-BRIDGE", pid
            assert e.status == "active", pid


# ---------------------------------------------------------------------------
# Mutation gaps (2026-12-02, STATE Blocked 203 (a)): each test below kills
# mutants of core/adjudication.py that survived the first `mutmut run` on it.
# The equivalent ones are in tools/mutation_accepted.json with their reasons.
# ---------------------------------------------------------------------------

import core.adjudication as adj
from core.evalues import DEFAULT_ALPHA, DEFAULT_KAPPA


def _bare(**over):
    """A registry with no alpha / kappa / relevance_threshold, so the module defaults are read."""
    return {"predictions": [_entry("T-OK1", **over)]}


class TestMutationGaps:

    def test_load_registry_default_path_and_message(self, tmp_path, monkeypatch):
        reg = adj.load_registry()                     # the real registry, by default
        assert reg == json.loads(adj.REGISTRY_PATH.read_text(encoding="utf-8"))
        missing = tmp_path / "nope.json"
        with pytest.raises(AdjudicationRefused, match=f"registry not found at {missing}"):
            adj.load_registry(missing)
        p = tmp_path / "r.json"
        p.write_text(json.dumps({"alpha": 0.2}), encoding="utf-8")
        assert adj.load_registry(p) == {"alpha": 0.2}

    def test_registry_alpha_reads_the_registry_or_the_default(self, monkeypatch):
        monkeypatch.setattr(adj, "load_registry", lambda: {"alpha": 0.2})
        assert adj.registry_alpha() == 0.2
        monkeypatch.setattr(adj, "load_registry", lambda: {})
        assert adj.registry_alpha() == DEFAULT_ALPHA

    def test_registry_entry_fields_and_defaults(self):
        reg = {"predictions": [{k: v for k, v in _entry("T-OK1").items()
                                if k not in ("null_construction", "status")}]}
        e = registry_entry("T-OK1", reg)
        assert (e.id, e.statement, e.h0) == ("T-OK1", "T-OK1 statement", "T-OK1 null")
        assert e.null_construction == "" and e.status == "active" and e.dormant_reason == ""
        with pytest.raises(AdjudicationRefused):
            registry_entry("T-OK1", {})               # no predictions at all: refused, not a TypeError

    def test_hash_artifact_and_hash_artifacts(self, tmp_path):
        import hashlib
        a, b = tmp_path / "a.bin", tmp_path / "b.bin"
        a.write_bytes(b"x" * 5000)
        b.write_bytes(b"")
        assert hash_artifact(a, chunk_size=7) == hashlib.sha256(b"x" * 5000).hexdigest()
        assert adj.hash_artifacts([a, b]) == [hashlib.sha256(b"x" * 5000).hexdigest(),
                                              hashlib.sha256(b"").hexdigest()]

    def test_record_path_default_dir(self):
        assert adj._record_path("T-OK1") == adj.ADJUDICATIONS_DIR / "T-OK1.json"

    def test_claim_process_defaults_and_other_claims(self, registry, ledger):
        adjudicate("T-OTHERCLAIM", 0.01, ["h"], registry=registry, adjudications_dir=ledger)
        adjudicate("T-OK1", 0.02, ["h"], registry=registry, adjudications_dir=ledger)
        rec = json.loads((ledger / "T-OK1.json").read_text())
        rec.pop("kappa")
        (ledger / "T-OK1.json").write_text(json.dumps(rec))
        proc = claim_process("H-TEST", ledger, _bare())
        assert proc.claim == "H-TEST" and proc.alpha == DEFAULT_ALPHA
        assert [a.prediction_id for a in proc.adjudications] == ["T-OK1"]   # past another claim's record
        assert proc.adjudications[0].kappa == DEFAULT_KAPPA
        assert claim_process("H-TEST", ledger).alpha == adj.registry_alpha()   # the real registry by default

    def test_all_claim_processes_passes_its_registry(self, ledger):
        reg = {"alpha": 0.2, "predictions": [_entry("T-OK1", claim="H-SYNTH")]}
        procs = all_claim_processes(ledger, reg)
        assert set(procs) == {"H-SYNTH"} and procs["H-SYNTH"].alpha == 0.2
        assert all_claim_processes(ledger, {}) == {}

    def test_adjudicate_defaults_record_and_file(self, tmp_path):
        reg = _bare()
        reg["predictions"][0]["statement"] = "S ≥ 1"
        d = tmp_path / "deep" / "adjudications"           # parents created
        rec = adjudicate("T-OK1", 0.01, [], {"run": 1}, registry=reg, adjudications_dir=d)
        assert rec["kappa"] == DEFAULT_KAPPA and rec["alpha"] == DEFAULT_ALPHA
        assert rec["test_name"] == "" and rec["run_manifest"] == {"run": 1}
        assert rec["statement"] == "S ≥ 1" and rec["h0"] == "T-OK1 null"
        assert rec["notes"] == ("NO ARTIFACT HASHES RECORDED: gate rule 3 (artifact reuse by a "
                                "later-registered prediction) cannot be checked for this adjudication.")
        assert rec["adjudicated_at"].endswith("+00:00")
        text = (d / "T-OK1.json").read_text(encoding="utf-8")
        assert text == json.dumps(rec, indent=2, ensure_ascii=False) + "\n" and "S ≥ 1" in text
        rec2 = adjudicate("T-OK2", 0.01, [], registry={"predictions": [_entry("T-OK2")]},
                          adjudications_dir=d, notes="hand note", dry_run=True)
        assert rec2["notes"].startswith("hand note NO ARTIFACT HASHES RECORDED: gate rule 3")
        rec3 = adjudicate("T-OK2", 0.01, ["h"], registry={"predictions": [_entry("T-OK2")]},
                          adjudications_dir=d, dry_run=True)
        assert rec3["notes"] == ""

    def test_adjudicate_relevance_floor_default_and_boundary(self, ledger):
        at = {"predictions": [_entry("T-OK1", relevance=0.6)]}
        adjudicate("T-OK1", 0.01, ["h"], registry=at, adjudications_dir=ledger)   # at the floor: allowed
        below = {"predictions": [_entry("T-OK2", relevance=0.59)]}
        with pytest.raises(AdjudicationRefused, match="floor r0=0.6"):
            adjudicate("T-OK2", 0.01, ["h"], registry=below, adjudications_dir=ledger)

    def test_withdrawn_reason_is_quoted(self, ledger):
        e = _entry("T-OK1", status="withdrawn")
        e["withdrawn_reason"] = "retired in a test"
        with pytest.raises(AdjudicationRefused, match="reason on record: retired in a test\n"):
            adjudicate("T-OK1", 0.01, ["h"], registry={"predictions": [e]}, adjudications_dir=ledger)
        e.pop("withdrawn_reason")
        with pytest.raises(AdjudicationRefused, match="reason on record: \n"):
            adjudicate("T-OK1", 0.01, ["h"], registry={"predictions": [e]}, adjudications_dir=ledger)

    def test_adjudicate_reads_the_real_registry_by_default(self, ledger):
        with pytest.raises(AdjudicationRefused, match="no entry in claims/registry.json"):
            adjudicate("T-NOT-IN-THE-REAL-REGISTRY", 0.01, ["h"], adjudications_dir=ledger)

    def test_verify_ledger_defaults_messages_and_continue(self, registry, ledger):
        adjudicate("T-OK1", 0.02, ["h"], registry=registry, adjudications_dir=ledger)
        adjudicate("T-OK2", 0.03, ["h"], registry=registry, adjudications_dir=ledger)
        for pid in ("T-OK1", "T-OK2"):
            rec = json.loads((ledger / f"{pid}.json").read_text())
            rec.pop("kappa")
            (ledger / f"{pid}.json").write_text(json.dumps(rec))
        assert verify_ledger(ledger, {**_bare(), "kappa": 0.5,
                                      "predictions": registry["predictions"]}) == []
        reg = {"predictions": [_entry("T-OK2")]}          # T-OK1 is no longer registered
        probs = verify_ledger(ledger, reg)
        assert "T-OK1: adjudicated but not in the registry" in probs
        assert not any(p.startswith("T-OK2: stored e_value") for p in probs)  # T-OK2 still checked after it
        assert verify_ledger(ledger, {}) == ["T-OK1: adjudicated but not in the registry",
                                             "T-OK2: adjudicated but not in the registry"]

    def test_verify_ledger_names_the_stored_decision(self, registry, ledger):
        adjudicate("T-OK1", 1e-6, ["h"], registry=registry, adjudications_dir=ledger)
        rec = json.loads((ledger / "T-OK1.json").read_text())
        rec["claim_decision_after"] = "hand-edited"
        (ledger / "T-OK1.json").write_text(json.dumps(rec))
        assert any("claim_decision_after 'hand-edited' does not match" in p
                   for p in verify_ledger(ledger, registry))

    def test_close(self):
        inf = float("inf")
        assert adj._close(inf, inf) and adj._close(-inf, -inf)
        assert not adj._close(inf, -inf) and not adj._close(inf, 5.0) and not adj._close(5.0, inf)
        assert not adj._close(0.0, 0.5)
        assert adj._close(0.0, 1e-13) and not adj._close(0.0, 1e-11)

    def test_main_status_and_verify(self, monkeypatch, capsys):
        from core.evalues import EProcess
        p = EProcess(claim="H-X", alpha=0.05)
        monkeypatch.setattr(adj, "all_claim_processes", lambda: {"H-X": p})
        assert adj.main([]) == 0
        out = capsys.readouterr().out.splitlines()
        assert out[0] == f"{'claim':<12} {'n':>3} {'log E':>10} {'E':>12}  decision"
        assert out[1] == "-" * 60
        assert out[2] == f"{'H-X':<12} {0:>3} {p.log_E:>10.4f} {p.E:>12.4g}  -- not adjudicated --"
        p.add(prediction_id="P1", p_value=0.01, kappa=0.5)
        adj.main([])
        assert capsys.readouterr().out.splitlines()[2].endswith(p.decision())
        monkeypatch.setattr(adj, "verify_ledger", lambda: ["bad one"])
        monkeypatch.setattr(adj, "load_adjudications", lambda: [{}, {}])
        assert adj.main(["--verify"]) == 1
        assert capsys.readouterr().out == "ERROR   bad one\n\nledger: 1 problem(s) across 2 adjudication(s)\n"
        monkeypatch.setattr(adj, "verify_ledger", lambda: [])
        assert adj.main(["--verify"]) == 0
        assert capsys.readouterr().out == "\nledger: 0 problem(s) across 2 adjudication(s)\n"

    def test_hash_artifact_stops_at_end_of_file(self, monkeypatch):
        """A reader that refuses reads past EOF: a loop that does not stop at b'' fails fast (kills
        the sentinel mutants that would otherwise only time out)."""
        import hashlib
        import io

        class Once(io.BytesIO):
            eof_reads = 0

            def read(self, n=-1):
                assert n not in (None, -1), "read in chunks, not the whole file at once"
                b = super().read(n)
                if not b:
                    Once.eof_reads += 1
                    if Once.eof_reads > 1:
                        raise AssertionError("read past end of file again")
                return b

        monkeypatch.setattr(adj, "open", lambda p, mode: Once(b"y" * 10), raising=False)
        assert hash_artifact(Path("ignored"), chunk_size=3) == hashlib.sha256(b"y" * 10).hexdigest()

    def test_registry_alpha_falls_back_when_the_registry_cannot_be_read(self, monkeypatch):
        def boom():
            raise AdjudicationRefused("unreadable")
        monkeypatch.setattr(adj, "load_registry", boom)
        assert adj.registry_alpha() == DEFAULT_ALPHA

    def test_registry_entry_reads_null_construction_when_present(self, registry):
        assert registry_entry("T-OK1", registry).null_construction == "permutation over the matched baseline"

    def test_adjudicate_reads_a_non_default_relevance_floor(self, ledger):
        reg = {"relevance_threshold": 0.7, "predictions": [_entry("T-OK1", relevance=0.65)]}
        with pytest.raises(AdjudicationRefused, match="floor r0=0.7"):
            adjudicate("T-OK1", 0.01, ["h"], registry=reg, adjudications_dir=ledger)

    def test_adjudicate_writes_to_the_default_ledger_dir(self, tmp_path, monkeypatch):
        monkeypatch.setattr(adj, "ADJUDICATIONS_DIR", tmp_path / "default_ledger")
        adjudicate("T-OK1", 0.01, ["h"], registry={"predictions": [_entry("T-OK1")]})
        assert (tmp_path / "default_ledger" / "T-OK1.json").is_file()

    def test_adjudicate_reads_the_default_registry_path(self, tmp_path, ledger, monkeypatch):
        """registry=None reads REGISTRY_PATH (pointed at a scratch registry; /challenge-pr on #433)."""
        p = tmp_path / "registry.json"
        p.write_text(json.dumps({"predictions": [_entry("T-OK1")]}), encoding="utf-8")
        monkeypatch.setattr(adj, "REGISTRY_PATH", p)
        rec = adjudicate("T-OK1", 0.5, ["h"], adjudications_dir=ledger, dry_run=True)
        assert rec["prediction_id"] == "T-OK1" and not any(ledger.iterdir())

    def test_main_help_and_status_flag(self, monkeypatch, capsys):
        with pytest.raises(SystemExit):
            adj.main(["--help"])
        raw = capsys.readouterr().out
        assert "Inspect or verify the falsification ledger." in [l.strip() for l in raw.splitlines()]
        out = " ".join(raw.split())
        assert " recompute every claim's E from the records and report disagreements --status " in out
        assert "--status print each claim's e-process" in out and out.endswith("e-process")
        monkeypatch.setattr(adj, "all_claim_processes", lambda: {})
        assert adj.main(["--status"]) == 0

    @staticmethod
    def _write(d, name, **rec):
        d.mkdir(parents=True, exist_ok=True)
        (d / f"{name}.json").write_text(json.dumps(rec), encoding="utf-8")

    def test_load_adjudications_orders_by_time_then_index_then_id(self, tmp_path):
        """Each key decides when the earlier ones tie, against the file order (found on a clean
        mutmut run after #433's review: the polluted run had marked all of these killed)."""
        ids = lambda d: [r.get("prediction_id", "<none>") for r in load_adjudications(d)]
        t1, t2 = "2026-01-01T00:00:00.000001+00:00", "2026-01-01T00:00:00.000002+00:00"
        a = tmp_path / "a"                                  # time decides, against file order
        self._write(a, "1", prediction_id="A", adjudicated_at=t2, claim_sequence_index=0)
        self._write(a, "2", prediction_id="B", adjudicated_at=t1, claim_sequence_index=0)
        assert ids(a) == ["B", "A"]
        b = tmp_path / "b"                                  # same time: the index decides
        self._write(b, "1", prediction_id="A", adjudicated_at=t1, claim_sequence_index=1)
        self._write(b, "2", prediction_id="B", adjudicated_at=t1, claim_sequence_index=0)
        assert ids(b) == ["B", "A"]
        c = tmp_path / "c"                                  # a missing index counts as 0
        self._write(c, "1", prediction_id="A", adjudicated_at=t1, claim_sequence_index=1)
        self._write(c, "2", prediction_id="B", adjudicated_at=t1)
        assert ids(c) == ["B", "A"]
        d = tmp_path / "d"                                  # same time and index: the id decides
        self._write(d, "1", prediction_id="B", adjudicated_at=t1, claim_sequence_index=0)
        self._write(d, "2", prediction_id="A", adjudicated_at=t1, claim_sequence_index=0)
        assert ids(d) == ["A", "B"]
        e = tmp_path / "e"                                  # a missing time sorts first
        self._write(e, "1", prediction_id="A", adjudicated_at=t1)
        self._write(e, "2", prediction_id="B")
        assert ids(e) == ["B", "A"]
        f = tmp_path / "f"                                  # a missing id sorts first
        self._write(f, "1", prediction_id="B", adjudicated_at=t1)
        self._write(f, "2", adjudicated_at=t1)
        assert ids(f) == ["<none>", "B"]
