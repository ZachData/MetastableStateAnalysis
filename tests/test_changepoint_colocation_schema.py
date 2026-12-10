"""
tests/test_changepoint_colocation_schema.py -- the KEYS of every record
`core/changepoint_colocation.py` returns, and the verdict lattice's values.

Downstream readers (the CLAIM-B / P-I1 scorers, the committed audit records,
`claims/` notes) read these records by key; a renamed or dropped key is a
change to what the gate reports even when every number is right. The first
`mutmut` run of this module (2026-12-03) left about 197 survivors that only
renamed a key: no test read it. This pins the structure (key -> type name,
nested), not the values; adding a key is a deliberate edit here.

After a deliberate change, print `_shape(_build(name))` for each name in SCHEMA and compare
it by eye with SCHEMA; do not paste it in unread.
"""
from __future__ import annotations

import pytest

from test_changepoint_colocation import (ANCHOR_SWEEP, REGISTERED_SWEEP, SWEEP, C,
                                         _controls, _paired, _step_curve)

pytestmark = pytest.mark.pure


def _shape(o):
    if isinstance(o, dict):
        return {k: _shape(v) for k, v in sorted(o.items())}
    if isinstance(o, list) and o and isinstance(o[0], dict):
        return [_shape(o[0])]
    return type(o).__name__


def _build(name: str):
    """One record, built inside the test that checks it: `mutmut` maps each
    function to the tests that call it, and a shared module-scoped fixture
    would credit every function to whichever test ran first."""
    if name == "paired_exhaustive":
        return _paired([1, 5, 11, 17, 21], [2, 6, 10, 18, 20])
    if name == "paired_sampled":
        return _paired([1, 3, 5, 7, 9, 11, 13, 15], [2, 4, 6, 8, 10, 12, 14, 16])
    if name == "anchor":
        ctrl, dirs = _controls(19)
        return C.anchor_arm(ANCHOR_SWEEP, [_step_curve(ANCHOR_SWEEP, 11)], "rise",
                            C.CLAIM_B_ANCHOR_WINDOW, ctrl, dirs, alpha=0.05,
                            unit_name="layer", arm_name="anchor")
    if name == "claim_b_refused":
        n = 8
        ej = [11 + (i % 2) for i in range(n)]
        e = [_step_curve(SWEEP, j) for j in ej]
        f = [-_step_curve(SWEEP, j) for j in ej]
        ctrl, dirs = _controls(19, steps=SWEEP)
        ctrl = {k: v * n for k, v in ctrl.items()}
        return C.p_value_claim_b(SWEEP, e, f, ctrl, dirs,
                                 control_family=C.CLAIM_B_ANCHOR_CONTROL_FAMILY, alpha=0.05)
    if name == "grid_feasibility":
        return C.grid_feasibility(REGISTERED_SWEEP, C.CLAIM_B_ANCHOR_WINDOW)
    if name == "grid_feasibility_noise":
        return C.grid_feasibility(REGISTERED_SWEEP, C.CLAIM_B_ANCHOR_WINDOW,
                                  noise_to_range=0.02, change_width_log_step=0.3)
    if name == "change_profile":
        return C.change_profile(SWEEP, _step_curve(SWEEP, 5), "rise")
    if name == "diffuse_reference_profile":
        return C.diffuse_reference_profile(SWEEP)
    if name == "spacing_change_report":
        return C.spacing_change_report(SWEEP)
    if name == "grid_reference_report":
        return C.grid_reference_report(SWEEP)
    if name == "attainable_floor_report":
        return C.attainable_floor_report(19, 0.05)
    raise KeyError(name)


SCHEMA = {'anchor': {'alternative': 'str',
            'arm': 'str',
            'attainable_floor': {'_note': 'str',
                                 'alpha': 'float',
                                 'control_null_floor': 'float',
                                 'min_controls_for_alpha': 'int',
                                 'n_controls': 'int',
                                 'sufficient': 'bool'},
            'centroids_step': 'list',
            'control_max': 'float',
            'control_mean': 'float',
            'control_min': 'float',
            'control_names': 'list',
            'diffuse_reference': {'_note': 'str',
                                  'centroid_log_step': 'float',
                                  'centroid_step': 'float',
                                  'inside_window': 'bool',
                                  'p_value': 'float',
                                  'statistic': 'float'},
            'direction': 'str',
            'dispersion_log_step': 'list',
            'distance_to_window_log_step': 'float',
            'grid_feasibility': {'_note': 'str',
                                 'change_free_ceiling_rate': 'float',
                                 'change_free_centroid_sd_log_step': 'float',
                                 'margin_in_change_free_sd': 'float',
                                 'margin_log_step': 'float',
                                 'margin_side': 'str',
                                 'midpoints_inside_window': 'int',
                                 'n_checkpoints': 'int',
                                 'n_intervals': 'int',
                                 'reference_outside_window': 'bool',
                                 'sharp_change_false_anchor_fraction': 'float',
                                 'sharp_change_retained_window_fraction': 'float',
                                 'uniform_profile_centroid_log_step': 'float',
                                 'uniform_profile_centroid_step': 'float',
                                 'window_steps': 'list',
                                 'window_width_log_step': 'float'},
            'kind': 'str',
            'n_controls': 'int',
            'n_units': 'int',
            'noise_mass_share_estimate': 'list',
            'observed': 'float',
            'p_reciprocal': 'float',
            'p_value': 'float',
            'reciprocal_alternative': 'str',
            'unit': 'str',
            'window_steps': 'list'},
 'attainable_floor_report': {'_note': 'str',
                             'alpha': 'float',
                             'control_null_floor': 'float',
                             'min_controls_for_alpha': 'int',
                             'n_controls': 'int',
                             'sufficient': 'bool'},
 'change_profile': {'centroid_log_step': 'float',
                    'centroid_step': 'float',
                    'concentration': 'float',
                    'direction': 'str',
                    'dispersion_log_step': 'float',
                    'n_intervals': 'int',
                    'noise_mass_share_estimate': 'float',
                    'reverse_change_mass': 'float',
                    'steps': 'ndarray',
                    'total_change': 'float',
                    'weights': 'ndarray',
                    'x': 'ndarray'},
 'claim_b_refused': {'alpha': 'float',
                     'anchor_window_steps': 'list',
                     'claim': 'str',
                     'control_family': 'str',
                     'falsified': 'bool',
                     'grid_reference': {'_note': 'str',
                                        'n_intervals': 'int',
                                        'uniform_profile_centroid_log_step': 'float',
                                        'uniform_profile_centroid_step': 'float',
                                        'uniform_profile_dispersion_log_step': 'float'},
                     'on_the_registered_sweep': 'bool',
                     'p_reciprocal': 'NoneType',
                     'p_reciprocal_withheld': 'NoneType',
                     'p_value': 'NoneType',
                     'p_value_withheld': 'NoneType',
                     'prediction_id': 'str',
                     'reading': 'str',
                     'reason': 'str',
                     'registered_sweep': 'list',
                     'series': {'energy_break': {'direction': 'str', 'field': 'str', 'why': 'str'},
                                'fiedler_drop': {'direction': 'str', 'field': 'str', 'why': 'str'}},
                     'spacing': {'_note': 'str',
                                 'log_step_spacing_max': 'float',
                                 'log_step_spacing_min': 'float',
                                 'log_step_spacing_ratio': 'float',
                                 'spacing_change_steps': 'list'},
                     'unit': 'str',
                     'verdict': 'str'},
 'diffuse_reference_profile': {'centroid_log_step': 'float',
                               'centroid_step': 'float',
                               'direction': 'NoneType',
                               'dispersion_log_step': 'float',
                               'n_intervals': 'int',
                               'weights': 'ndarray',
                               'x': 'ndarray'},
 'grid_feasibility': {'_note': 'str',
                      'change_free_ceiling_rate': 'float',
                      'change_free_centroid_sd_log_step': 'float',
                      'margin_in_change_free_sd': 'float',
                      'margin_log_step': 'float',
                      'margin_side': 'str',
                      'midpoints_inside_window': 'int',
                      'n_checkpoints': 'int',
                      'n_intervals': 'int',
                      'reference_outside_window': 'bool',
                      'sharp_change_false_anchor_fraction': 'float',
                      'sharp_change_retained_window_fraction': 'float',
                      'uniform_profile_centroid_log_step': 'float',
                      'uniform_profile_centroid_step': 'float',
                      'window_steps': 'list',
                      'window_width_log_step': 'float'},
 'grid_feasibility_noise': {'_feasible_note': 'str',
                            '_noise_share_note': 'str',
                            '_note': 'str',
                            'change_free_ceiling_rate': 'float',
                            'change_free_centroid_sd_log_step': 'float',
                            'change_width_log_step': 'float',
                            'false_anchor_fraction': 'float',
                            'feasible': 'bool',
                            'margin_in_change_free_sd': 'float',
                            'margin_log_step': 'float',
                            'margin_side': 'str',
                            'midpoints_inside_window': 'int',
                            'n_checkpoints': 'int',
                            'n_intervals': 'int',
                            'noise_mass_over_range': 'float',
                            'noise_mass_share': 'float',
                            'noise_to_range': 'float',
                            'noise_to_range_for_any_retention': 'float',
                            'reference_outside_window': 'bool',
                            'retained_window_fraction': 'float',
                            'retention_curve': [{'noise_to_range': 'float',
                                                 'retained_window_fraction': 'float'}],
                            'sharp_change_false_anchor_fraction': 'float',
                            'sharp_change_retained_window_fraction': 'float',
                            'uniform_profile_centroid_log_step': 'float',
                            'uniform_profile_centroid_step': 'float',
                            'window_read_span_in_change_free_sd': 'float',
                            'window_read_span_log_step': 'float',
                            'window_steps': 'list',
                            'window_width_log_step': 'float'},
 'grid_reference_report': {'_note': 'str',
                           'n_intervals': 'int',
                           'uniform_profile_centroid_log_step': 'float',
                           'uniform_profile_centroid_step': 'float',
                           'uniform_profile_dispersion_log_step': 'float'},
 'paired_exhaustive': {'alternative': 'str',
                       'arm': 'str',
                       'attainable_floor': 'float',
                       'centroids_a_step': 'list',
                       'centroids_b_step': 'list',
                       'direction_a': 'str',
                       'direction_b': 'str',
                       'dispersion_a_log_step': 'list',
                       'dispersion_b_log_step': 'list',
                       'floor': {'_note': 'str',
                                 'alpha': 'float',
                                 'attainable_floor': 'float',
                                 'binds': 'str',
                                 'draw_count_floor': 'float',
                                 'hard_lower_bound': 'float',
                                 'log10_n_factorial': 'float',
                                 'log10_tying_subgroup_order': 'float',
                                 'n_distinct_locations_a': 'int',
                                 'n_distinct_locations_b': 'int',
                                 'n_draws': 'int',
                                 'n_units': 'int',
                                 'null_exhaustive': 'bool',
                                 'sufficient': 'bool',
                                 'tie_floor': 'float'},
                       'kind': 'str',
                       'mean_distance_log_step': 'float',
                       'n_pairings': 'int',
                       'n_pairings_tying_observation': 'int',
                       'n_skipped_no_rise': 'int',
                       'n_units': 'int',
                       'null_exhaustive': 'bool',
                       'observed': 'float',
                       'p_reciprocal': 'float',
                       'p_reciprocal_withheld': 'NoneType',
                       'p_value': 'float',
                       'p_value_withheld': 'NoneType',
                       'reason': 'NoneType',
                       'shared_unit_factor_diagnostic': {'_note': 'str',
                                                         'centroid_rank_corr_a_vs_b': 'float',
                                                         'centroid_rank_corr_a_vs_unit_index': 'float',
                                                         'centroid_rank_corr_b_vs_unit_index': 'float'},
                       'tie_share': 'float',
                       'tie_share_refused': 'bool',
                       'tie_share_rule': 'str',
                       'unit': 'str'},
 'paired_sampled': {'alternative': 'str',
                    'arm': 'str',
                    'attainable_floor': 'float',
                    'centroids_a_step': 'list',
                    'centroids_b_step': 'list',
                    'direction_a': 'str',
                    'direction_b': 'str',
                    'dispersion_a_log_step': 'list',
                    'dispersion_b_log_step': 'list',
                    'floor': {'_note': 'str',
                              'alpha': 'float',
                              'attainable_floor': 'float',
                              'binds': 'str',
                              'draw_count_floor': 'float',
                              'hard_lower_bound': 'float',
                              'log10_n_factorial': 'float',
                              'log10_tying_subgroup_order': 'float',
                              'n_distinct_locations_a': 'int',
                              'n_distinct_locations_b': 'int',
                              'n_draws': 'int',
                              'n_units': 'int',
                              'null_exhaustive': 'bool',
                              'sufficient': 'bool',
                              'tie_floor': 'float'},
                    'kind': 'str',
                    'mean_distance_log_step': 'float',
                    'n_pairings': 'int',
                    'n_pairings_tying_observation': 'int',
                    'n_skipped_no_rise': 'int',
                    'n_units': 'int',
                    'null_exhaustive': 'bool',
                    'observed': 'float',
                    'p_reciprocal': 'float',
                    'p_reciprocal_withheld': 'NoneType',
                    'p_value': 'float',
                    'p_value_withheld': 'NoneType',
                    'reason': 'NoneType',
                    'shared_unit_factor_diagnostic': {'_note': 'str',
                                                      'centroid_rank_corr_a_vs_b': 'float',
                                                      'centroid_rank_corr_a_vs_unit_index': 'float',
                                                      'centroid_rank_corr_b_vs_unit_index': 'float'},
                    'tie_share': 'float',
                    'tie_share_refused': 'bool',
                    'tie_share_rule': 'str',
                    'unit': 'str'},
 'spacing_change_report': {'_note': 'str',
                           'log_step_spacing_max': 'float',
                           'log_step_spacing_min': 'float',
                           'log_step_spacing_ratio': 'float',
                           'spacing_change_steps': 'list'}}


@pytest.mark.parametrize("name", sorted(SCHEMA))
def test_record_keys_are_the_documented_ones(name):
    assert _shape(_build(name)) == SCHEMA[name]


@pytest.mark.parametrize("name", ["paired_exhaustive", "paired_sampled"])
def test_paired_record_labels_and_distance_sign(name):
    """Two values the key pin cannot see (/challenge-pr on #440, finding 4)."""
    r = _build(name)
    assert r["kind"] == "paired-unit-permutation"
    assert r["mean_distance_log_step"] == -r["observed"] > 0


@pytest.mark.parametrize("p_greater, p_less, alpha, verdict, falsified", [
    (0.01, 0.9, 0.05, "CO-LOCATES", False),
    (0.05, 0.9, 0.05, "CO-LOCATES", False),    # at alpha: rejects (p <= alpha)
    (0.9, 0.01, 0.05, "RE-ANCHORS", True),
    (0.9, 0.05, 0.05, "RE-ANCHORS", True),
    (0.5, 0.5, 0.05, "INSUFFICIENT", False),
    (None, None, 0.05, "INSUFFICIENT", False),
    # alpha away from the registry's 0.05, so a gate that drops the caller's
    # alpha for the registry's shows (/challenge-pr on #440, finding 2)
    (0.08, 0.9, 0.1, "CO-LOCATES", False),
    (0.9, 0.08, 0.1, "RE-ANCHORS", True),
])
def test_gate_verdict_lattice(p_greater, p_less, alpha, verdict, falsified):
    v = C.gate_verdict(p_greater, p_less, alpha=alpha)
    assert (v["verdict"], v["falsified"], v["alpha"]) == (verdict, falsified, alpha)
    assert set(v) == {"verdict", "falsified", "alpha", "reading"}
    assert isinstance(v["reading"], str) and v["reading"]


def test_combine_arms_record():
    arm = lambda n, g, l: {"arm": n, "p_value": g, "p_reciprocal": l}
    out = C.combine_arms([arm("a", 0.01, 0.9), arm("b", 0.03, 0.8)])
    assert {k: out[k] for k in ("p_value", "p_reciprocal", "n_arms", "binding_arm")} == {
        "p_value": 0.03, "p_reciprocal": 0.9, "n_arms": 2, "binding_arm": "b"}
    assert set(out) == {"p_value", "p_reciprocal", "n_arms", "binding_arm", "rule", "arms",
                        "reason", "p_value_withheld", "p_reciprocal_withheld"}
    assert out["reason"] is None
