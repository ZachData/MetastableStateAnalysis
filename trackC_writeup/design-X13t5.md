# X13 (d)'s Parked item: do F and A0 show F⅒'s later run at the last transition?

**Frozen 2026-12-28, before any count of F's or A0's last transition was read by this unit.** Tier 1, description;
the user's pick (12-28 05:23, `docs/state_log.md`: "X13 (d)-(g) leftovers"). The pick's other items are done ((e),
(f)) or need training ((g)), so this is the one left on stored files. **Budget:** one unit. CPU, seconds.

**What is known already.** C8′ (d): F⅒ continued (`Ft4`) has, after its first window, a run at transition 5 (the
last, through the final LayerNorm) that lasts to 4000 on every τ arm, at 4–5 of 7 prompts. C4's rule-T reading found
no transient in A0 and only an early one in F, on C4's grid to 4000, so **F and A0 are not expected to show a run**;
what is new is their counts at that transition.

**Read.** At F's and A0's states 1000, 1250, 1500, 2000, 3000, 3500, 4000 (`data/trackC/c4/2026-11-12-u2`) and at
`Ft4`'s nearest states, the number of the 7 v1 prompts violating at transition 5, on the three τ arms of C8′ (d)'s
gate.

| word | rule, over F's and A0's states from 2000 on (2000, 3000, 3500, 4000) and the three τ |
|---|---|
| **F⅒'s own** | neither F nor A0 has a majority (≥ 4 of 7) at any of them |
| **ordinary** | F and A0 each have a majority at half of them or more |
| **mixed** | anything else |

**Known answer (refuses):** the same code on `Ft4`'s states reproduces `reading_4000.json`'s later runs.

`tools.design_preflight` omitted: no instrument is introduced; rule T is C4′ (d)+(f)'s, gated there.
