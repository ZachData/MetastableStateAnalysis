# X19t5: the strong-decay toy past 3072 steps: does its late turn reverse too?

**Frozen 2026-12-31, before any output.** Tier 1; nothing registered. The user's pick (12-31 05:14, "Run it",
`docs/state_log.md`), the decay-1.0 question `design-X19t4.md` left open (`docs/EXTENDED_STATE.md` §6). CPU (the GPU
trains the 160m `PiR` arm). Code `x19t5.py` over `x19t3.fit` and `x19t4`'s rule, both unchanged; records
`data/trackC/x19t/t5/`.

**Question.** Under weight decay 0.01 the toy's late repulsive layer is back above 0.5 by 9216 steps on 3 of 4 seeds
("reversed", `status-C.md` "X19t past 3072 steps"). Under decay 1.0 (`H8D`) the last layer's median-head E2 is
0.000–0.007 at 768, 2000 and 3072 on every seed, with no climb, and held-out loss is 4.92–4.95 at 3072. Does that
layer stay repulsive to 9216?

**Run.** `H8`, weight decay **1.0**, seeds 1–4, **9216 steps**, marks as X19t4's. One unit.

| word | rule, last layer's median-head E2 at 9216 (`x19t4.word`, unchanged) |
|---|---|
| **holds** | ≤ 0.25 on ≥ 3 of 4 |
| **reversed** | ≥ 0.5 on ≥ 3 of 4 |
| partly | otherwise |

Gate (else "not readable"): held-out loss ≤ 5.08 on ≥ 3 of 4 at 9216 (the recorded runs are at 4.92–4.95 by 3072).
Beside: the whole path every 768 steps, every layer's median, and E2 without each head's largest eigenvalue.

**Known answer (refuses).** At step 3072 the new run's last-layer E2 is within 0.02 of the recorded `H8D` run's on
every seed (the same code, seed and thread count).

**Lean (Claude's):** "holds" 0.7, "partly" 0.2, "reversed" 0.1 (the decay-1.0 layer did not move off 0.00 from 768
to 3072, where the decay-0.01 layer had already climbed to 0.14–0.28).

**What each word would say.** "holds": at decay 1.0 the toy's late repulsive layer lasts three times the horizon, so
"a phase of early training" (decay 0.01) does not hold across decay. "reversed": it is a phase at both decays.
"partly": it climbs without crossing either bar.

**Cannot say.** Whether it turns later still; which part of decay 1.0 keeps it (the decay's pull to zero on the
cores, or the slower learning, held-out loss 0.75 higher at 3072); anything about Pythia (decay 0.01, annealed).

## Preflight

`tools.design_preflight` omitted, argued as `design-X19t.md`'s and `design-X19t4.md`'s: fixed thresholds on
per-run descriptive numbers over four seeds, no resampling distribution.

Tried before the freeze: nothing past 3072 at decay 1.0. The recorded values up to 3072 are seen, which is why the
lean is "holds". Every word is reachable on runs that exist: these runs at 3072 read "holds"; X19t4's at 9216 read
"reversed"; at 5376 they would read "partly".
