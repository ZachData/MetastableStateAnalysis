# X13 (e): C8′ (i) re-gated, a log-only onset rule with a trend-relative baseline (design, 2026-12-24, before any output)

The user's pick on 2026-12-24 ("X13 (e)–(f)"); the terms are Blocked 183 (b)'s (`status-C.md` "C8 unit 1": "a
trend-relative baseline and per-log G-null shifts; B_P's window probably refuses again"). Frozen by Claude, delegated.
Tier 1, description, no registry row. CPU, logs only. Budget: 1 unit. Exit: the labels, or a refusal at the gate.

## The question

Do the training log's loss and gradient norm alone mark each transient's onset window? (U1 could not ask: its
gradient detector compared a step with the trailing median, so on a falling gradient norm it could not find a planted
spike.)

## What is carried from `design-C8.md` U1 unchanged

The logs, arms, twins, control stand-ins, windows (read from U1's `reference.json`), background blocks, Π and its
factors, the labels, the gates' bars and the 1.5× plant. No grad-norm or loss reader has opened a with-transient window
under this rule or U1's (U1 refused before its read); other units have read other arms' logged losses (C8′ (q)).

**Read since U1:** 2508.12837 (Varre et al.), Appendix I.3: on a small two-layer model under Adam at a constant rate,
the gradient norm stays low on a loss plateau and spikes during the jump between plateaus. No clipping, no lead time.
It is a lean for the rule, not a change to it.

## What changes

1. **Baseline.** At update s the Theil–Sen line through the previous 8 updates (ln g for the gradient, L for the loss)
   is extrapolated to s. **Loss rise:** L_s − L̂_s > δ_L. **Grad spike:** g_s > κ · ĝ_s.
2. **Constants**, on A0's updates 2001–4000 as before, but on the detector's own residuals r (the one-step-ahead errors
   of that line): σ̂ = 1.4826 MAD(r); δ_L = max(0.02, 6 σ̂_L), κ = max(1.5, exp(6 σ̂_g)).
3. **G-null shifts each stand-in log on its own** (A0's three windows together, A0′'s, the B_P stand-in's), and every
   combination is a placement. Bar: "marked" or "marked at ≥ half the peak" in ≤ 5 % of readable placements.
4. **B_P's fallback, fixed now.** If every G-plant window that fails is B_P's stand-in (B_K or B_O), B_P moves to
   "beside" and the family is F, F′, F½, F⅒ (Π over {F, F½}, F′, F⅒; "half the peak" is F, F′, F½ marked and F⅒ not);
   G-null is then read on that family. Any other failure refuses.

## Gates

1. **Known answer:** the same code with U1's baseline (trailing median and minimum) and U1's constants reproduces
   U1's `gate.json`: every G-plant share, and the G-null label at each joint shift.
2. **G-plant:** a loss rise of 1.5 δ_L and a gradient jump of κ^1.5, one update at a time, found at ≥ 90 % of positions
   in every window, both kinds.
3. **G-null:** as 3 above. **Planted null fails if** the detector fires on control logs, at shifted placements, often
   enough to label a set of runs without a transient as marked: that is, on routine noise or on the trend it claims to
   remove.

No with-transient log is opened unless all pass. `tools.design_preflight` not run: the calibration is on the real
control logs, which its synthetic population cannot stand in for (as in U1).

## What it cannot say

- A marked window says the log moves there, not that the log dates the onset ahead of the energy read.
- F, F¹ and F¹′ share init, data and rate; F½ and F⅒ share init and data. The five are not five independent runs.
- A0 is at a rate 30–90× below F's over the early windows, so G-plant passing on A0 says little about F's noise
  (`/challenge-pr` on #389, finding 3). G-null has the same limit. This stands whatever the outcome.

**Lean (placed by Claude, before any output):** G-plant passes on the four F windows 0.7; fails on B_P's stand-in 0.6;
G-null passes 0.85. If read, the joint label: "mixed" 0.55, "marked" 0.2, "silent" 0.15, "marked at ≥ half the peak"
0.1.
