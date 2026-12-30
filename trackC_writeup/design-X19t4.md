# X19t past 3072 steps: does the toy's late turn reverse?

**Frozen 2026-12-30, before any output.** Tier 1; nothing registered. The user's pick (12-30 05:02, "Toy past 3072
steps", `docs/state_log.md`), extending a closed unit (`design-X19t3.md` part B) on the user's word. CPU. Code
`x19t4.py` over `x19t3.fit`, unchanged; records `data/trackC/x19t/t4/`.

**Question.** The weak-decay arm's last-layer median-head E2 fell to 0.04–0.07 by step 768 and was back at
0.14–0.28 at 3072. Does the climb go on to an attractive or mixed layer?

**Run.** `H8`, weight decay 0.01, seeds 1–4, **9216 steps**, three times the last horizon. One unit.

| word | rule, last layer's median-head E2 at 9216 |
|---|---|
| **holds** | ≤ 0.25 on ≥ 3 of 4 |
| **reversed** | ≥ 0.5 on ≥ 3 of 4 |
| partly | otherwise |

Gate (else "not readable"): held-out loss ≤ 5.08 on ≥ 3 of 4. Beside: the whole path every 768 steps, and E2
without each head's largest eigenvalue.

**Known answer (refuses).** At step 3072 the new run's E2 is within 0.02 of the recorded `H8L` run's on every seed
(the same code, seed and thread count, so it should be equal).

**Lean (Claude's):** "partly" 0.6, "holds" 0.25, "reversed" 0.15.

**Cannot say.** Whether it turns again later; anything about Pythia, where the turn's recovery after 2000 is in
every layer.

## Preflight

`tools.design_preflight` omitted, argued as `design-X19t.md`'s: fixed thresholds on per-run descriptive numbers over
four seeds, no resampling distribution.

Tried before the freeze: nothing past 3072. The recorded values up to 3072 are seen, which is why the question is
asked. The words were reachable on runs that exist: the intact runs at 768 read "holds"; unchanged weights (0.41–0.52)
read "partly" or "reversed".
