# Draft for `paper/` §7: what sets off the flat arm's transient (C8, C8′)

**2026-12-10: 225 (b), revised, chosen (the user's)**: the paragraph to carry is "The paragraph as chosen" at the end of this file. The first block below stays first because `tests/test_trackC_c8_paste.py` checks its keyed slots; the chosen one is not keyed yet.

**For the user to cut; not in `paper/`.** STATE Blocked 195 (a), drafted 2026-12-02 before your
choice; kept through (n1) and (o) and **updated 2026-12-02 at C8′'s close** (worded as Blocked 199
(a); **the user chose (a), "timing or age", 2026-12-03** (STATE Blocked 199; the (b) wording
below is kept only as the road not taken; `R_o` is the rule's label, not the paper's word): the last three
sentences now carry (n1)'s second order and (o)'s equal-age read, worded "timing or age". Every
number points to its `PROJECT.md` §3.x
and `status-C.md` section; nothing here is new. Placed after §7's "A replicate pair" paragraph,
which ends on the replicate harness arm's brief transient.

```latex
\textbf{What sets the transient off?} Read on 70m, one run per arm; what was registered before
its output is marked. From the initial weights on the first data order, every constant rate we
tried gives the flat arm's transient: the peak with Adam's moments reset or warmed, half the
peak, and a tenth, where it comes long after the first updates; only the ramp gave none there
(the replicate harness arm, on another order, has a brief one of its own). We then restarted
training from the harness arm's weights at step 256. With Adam's moments reset, at the peak
rate, the transient appears; with them kept and no overshoot it does not, unless a short
overshoot of the rate at the start, sized so that over its 16 updates the weights move as far as
with the moments reset, is added: then it
appears at the same onset (registered; it held). So a large enough early movement of the weights
suffices, and resetting the optimizer is not needed. Two candidate clocks do not date it: Adam's
preconditioned sharpness is highest at each restart, before any onset, so a first crossing of
the stability bar dates the restart at any bar (registered; it failed), and the model's distance
from the corpus unigram reaches its minimum after the transient at half the peak and long before
it at a tenth. Whether the movement must come early is not settled. The same overshoot moved 32
updates later gives none, but at the late overshoot's size an early one reads ``transient'' by
one prompt on one scale and ``none'' on the other, inside a 1.8\,\% change in step. On 256
held-out documents \citep{?library}, counting the centred cloud's drops (\S\ref{sec:4.1}, at its
three gated tolerances) outside the first two transitions, over the six saved states after each
overshoot, the early arms at the late one's size leave 0.8--1.3 more per document than the late
arm, about a quarter to a third of the full overshoot's excess. Rerunning the full overshoot on another order
of the same training rows shifts the count by 1.3--1.7 on average, and the registered bar, the
far end of that spread's 95\,\% interval, was about 2; the prediction that early's excess clears
it failed (registered). Retraining the three arms on that other order gives the same sign
(0.9--1.9 per document on the second order, on 256 other held-out documents), again within that spread. At steps
where the early and late arms are equally old the early ones are still above, but every arm's
count rises again after its overshoot, more after the full overshoot than the smaller early
ones and more in the early arms than in the late one at the same size, so these reads do not
separate when the movement came from how long ago it came. So a large early movement sets the
transient off; whether the same movement later would not, at matched size, is not separated
beyond the spread of one reordering, nor from the age at which it is read.
```

**If 225 (b)** (drafted 2026-12-06 after (o″), `/challenge-pr` on #468, finding 2; not keyed yet:
the C8′ (o′)/(o″) numbers have no `numbers.json` keys, so `paper_check` would list them). Replace
the text from "At steps where" to the end with:

```latex
Against a twin of each arm, restarted at the same weights and rate with no overshoot, on each of
three data orders, the late overshoot leaves no more drops than its twin, while the early ones at its
size leave 0.24--1.1 more per document at the same number of updates after the overshoot. The
twin's own count rises with the step, by about 0.1 on every order, so the contrast is not that
age, provided age adds the same count to every arm, an assumption no set of runs at these steps
can remove. ``Early'' here means within the first 16 updates after the restart, while the loss
still spikes from the jump to the peak rate, against 32 updates later, not early in training. So
where the movement comes matters in sign on three orders, a replication rather than a test across
runs, and its size, which differs between the runs, is not shown beyond the spread of one
reordering (registered; it failed).
```

Sources: §3.105–§3.107 (`status-C.md` "C8′ (o′) and (q) on one page", "C8′ (o″) on one page",
"C8′ (n2) on one page"). "0.24–1.1" spans the five pairs and three τ (M_e, X_e, M_eR, X_eR, M_e3;
the low end is M_e3 at 3e-4, updated after `/challenge-pr` on #468 at `b5b1eaa`, finding 3);
"about 0.1" is G 0.09–0.13, G_R 0.07–0.12 and G_3 0.07–0.10. It drops (a)'s A-fade clause, which (o′)'s +96 re-growth contradicts.

**If 225 (b), revised** (drafted 2026-12-08 after (warm′), §3.121; a proposal for the user, not keyed,
not in `paper/`). The sentence "The twin's own count rises with the step … can remove." is wrong as
an account: the rise is mostly the twin recovering from its own jump to peak. Replace it with:

```latex
The twin's own count is no flat baseline: restarted at the peak rate, it falls within 32 updates to
about a fifth of the count at the restart, on all three orders, and climbs back over the next 96,
while a run continued at the ordinary warmup rate from the same weights stays near the restart's
count and so sits above the twin by about a third of a drop per document on the one order read. The
contrast is therefore against a twin that is itself disturbed by its jump, and an early overshoot's
excess counts its own drops together with the twin's dip.
```

Sources: (warm) and (warm′), `status-C.md` "C8′ (warm) on one page"; twins' per-state means as there
("a fifth": 0.023–0.027 at 288 against 0.141; "the next 96": 0.086–0.133 at 352, 0.105–0.121 at 384;
"a third": S_warm 0.31, order 1 only, one run). Not settled by it: whether an early arm's own drops
exceed what a no-jump run gives (BKM's S 0.68 against BKO's 0.31 on order 1 says yes there, by one
run each); keying needs `numbers.json` entries for the (warm) numbers. (warm″) adds the sentence the text can
now carry: against the arms' own start, the early ones at the late one's size sit above it at every
read state on all three orders and the late ones never do (`status-C.md` "(warm″)").

| sentence | source | key in `numbers.json` (2026-12-02; every span over the three gated τ) |
|---|---|---|
| every constant rate from init; ramp none on the first order; the replicate's brief one | §3.88, §3.90 ("from the init"); `paper/` §7 "A replicate pair" | no number printed |
| overshoot from 256, kept moments; P-SCH10 held | §3.90; `status-C.md` "C8 unit 3" | 16 and 256 are design constants, already accounted in `paper/` as tokens |
| sharpness; P-SCH9 failed | §3.90; "C8 unit 2" | no number printed |
| unigram minimum | §3.90 ((v) broken) | no number printed |
| 32 updates later gives none | §3.91 | a design constant, already accounted as a token |
| one prompt, 1.8 % band | §3.92, §3.93 | `c8pj.bkx_below_bkl_pct` 1.79 (BKX, matched to BKL's step on the ratio scale, is 1.8 % below BKL's absolute step: the band around BKL's step); the label flips between BKX and BKM, `c8pj.bkx_bkm_gap_pct` 1.67 apart ("1.7 %" if you would rather print the flip's own gap; `/challenge-pr` on #431, finding 1); verdicts `c8ph.R_size`, `c8pj.R_scale`, `c8pj.top304` [3] (one short of 4 of 7), asserted by a claim |
| 256 documents; three tolerances | §3.95 | `c8pm.n` 256, `c8pm.n_tau` 3 |
| 0.8–1.3 | §3.95; "C8′ (m) unit 2" | `c8pm.early_late` [0.809, 1.320] |
| a quarter to a third | §3.95 | `c8pm.frac_control` [0.256, 0.344] |
| 1.3–1.7 mean shift | §3.95 | `c8pm.shift` [1.328, 1.711] |
| bar about 2; P-SCH12 failed | §3.95 | `c8pm.R` [1.957, 1.977]; claim "C8 draft: on test…" |
| other order, same sign, 0.9–1.9, within the spread | §3.96; "C8′ (n1) unit 1" | `c8pn.order2` [0.855, 1.934] (M_R, X_R), `c8pn.R` [2.090, 2.316], `c8pn.R_n` |
| equally old steps: early still above; counts rise again (every arm, τ 1e-4), more after the full overshoot than the smaller early ones, and more early than late at the same size | §3.97; "C8′ (o) on one page" | `c8po.shared` [0.098, 0.621], `c8po.R_o`, `c8po.rise` (all nine arms, 320→352, τ 1e-4: B_K↑ 0.371, BKM 0.168, BKX 0.184, BKL 0.055; on BKR's order BKM_R 0.094, BKX_R 0.027, BKL_R 0.012, thin); the bound: `c8pob.w`, `c8pob.broken` ["M", "X"] |

The five C8 claims in `numbers.py`'s `CLAIMS` assert the sentences that read these keys (cells,
"within R" by each pair's own cell, every arm rising, the rises' order by size at early timing
and by timing at the same size, the bound's two broken pairs; revised after `/challenge-pr` on
#430, findings 1, 3, 5); `numbers produce` refuses if a
record changes them. **When the paragraph goes into `paper/`**, add these four entries to `paper_slots.json`. Checked
2026-12-02 on a scratch copy of `paper/` with the paragraph pasted before `\end{document}`:
`paper_check` lists 7 unaccounted numbers without them and none with them. Every other number in
the paragraph (16, 32, 256, 95, 70, the 2 of "about 2") is a token `paper/` already prints,
which is all `paper_check` asks (a token match, not a check in context). `range1` is a format added
for these. `tests/test_trackC_c8_paste.py` repeats the paste check on every run, so a rewrite of the
paragraph or the snippet that leaves a number unaccounted fails the pure tier.

```json
[
 {
  "slot": "{{c8pj.bkx_below_bkl_pct|f1}}",
  "where": "§7 C8 paragraph: the label flips inside this % change in step ((j); §3.93)"
 },
 {
  "slot": "{{c8pm.early_late|range1}}",
  "where": "§7 C8 paragraph: early above late per document on test ((m) U2; §3.95)"
 },
 {
  "slot": "{{c8pm.shift|range1}}",
  "where": "§7 C8 paragraph: the reorderings' mean shift on test ((m) U2; §3.95)"
 },
 {
  "slot": "{{c8pn.order2|range1}}",
  "where": "§7 C8 paragraph: the second order's two pairs on val ((n1); §3.96)"
 }
]
```

**Two more drafts for your cut** (Blocked 199 (a)'s remaining parts; `/challenge-pr` on #429,
finding 2):

- **C4′ (e)'s finding beside the headline** (§3.87, §3.89; for §4 after "the count's drops are
  falls of the mean", or §7): "On \texttt{pythia-70m}'s retrained arms the tokens' mean, read
  through the unembedding, lines up with log unigram frequency from early in training, so the
  mean whose falls the count records carries the unigram prior; at the block where V breaks,
  attention dilutes it on both schedules." No number; it needs its sources keyed (C4′ (e)'s
  alignment, `status-C.md` "C4′ (e)+(g) unit 1") if a number is added.
- **A C8 row for ROADMAP §1** (after #425 merges; #425 edits §1's last row): "| An early
  rate overshoot sets off 70m's flat-arm transient; at the late one's size early leaves more
  violations in every run read, on two orders, not shown beyond one re-shuffle (C8, C8′) | tier 1;
  P-SCH10 held, P-SCH11 and P-SCH12 falsified | `trackC_writeup/status-C.md` \"C8′ on one page\" |".
- **Table 2** (`tab:models`, every model's two dates): C8's arms are short branches read for a
  transient, not dated by the half-rise, so they have no row there. Blocked 197 (a)'s "table 2"
  is not specified further; #429's gloss "the registered rows P-SCH10–12" was Claude's guess and
  is withdrawn (no table in `paper/` lists registered rows).

**Revised after `/challenge-pr` on #417** (findings 1–5): early timing is no longer stated as
shown (§3.95: not shown across runs; P-SCH10 shows sufficiency); "only the ramp" limited to the
first order; "two registered" dropped for marks (P-SCH7/8 sit under the from-init arms, P-SCH9,
P-SCH10, P-SCH12 here); the bar is R ≈ 2, not the 1.3–1.7 mean shift (against the mean shift M
would not have failed); the restart and "moments reset" defined in place.

**Open for your cut:** `\citep{?library}` has no entry (the prompt library is ours; a footnote
may do); "drops" is §3.2's term and the centred cloud is §4.1's (C8′ (m) read `e1c` at τ
9.61e-05, 1e-4, 3e-4, C4's gated arms); P-SCH11 (the unigram dip's
depth, falsified, §3.91) is left out as not about the trigger; the paragraph runs ≈ 480 words,
long for §7, so the first cut is probably the unigram clause and the 1.8 % sentence. "On 256
other held-out documents" is the library's `val` split ((m) read `test`); "0.9–1.9" is the second
order's two pairs over the three tolerances (`c8pn.order2`, 0.86–1.93), the convention of (m)'s
"0.8–1.3". #429's fix to "1.0–1.9" (`/challenge-pr` finding 3) took τ 1e-4 only. Its point
stands: the first order's X on `val` (0.86 at 1e-4) is not the second order's. The keyed span
happens to start at X_R's 0.86 at τ 3e-4. If you keep the rule's "timing" instead
(Blocked 199 (b)), the sentence beginning "At steps where…" becomes: "…the early ones are still
above, so the late arm's extra age does not explain the difference, provided an overshoot's
added count does not grow after it ends and age adds alike to every arm."

**2026-12-10: the user chose 225 (b), revised** (STATE Blocked 225; `docs/state_log.md` "Decisions
taken 2026-12-10"). "The paragraph as chosen" below assembles it mechanically: the first block up to
"At steps where", then "If 225 (b)" with its age sentence ("The twin's own count rises with the step …
can remove.") replaced by "If 225 (b), revised". Still not in `paper/` and not keyed: it goes in with
the paper's next pass (after 215's merge), with `numbers.json` keys for the (o′), (o″), (n2) and (warm)
numbers; the blocks after it are kept as the record of the options.

## The paragraph as chosen (225 (b), revised)

```latex
\textbf{What sets the transient off?} Read on 70m, one run per arm; what was registered before
its output is marked. From the initial weights on the first data order, every constant rate we
tried gives the flat arm's transient: the peak with Adam's moments reset or warmed, half the
peak, and a tenth, where it comes long after the first updates; only the ramp gave none there
(the replicate harness arm, on another order, has a brief one of its own). We then restarted
training from the harness arm's weights at step 256. With Adam's moments reset, at the peak
rate, the transient appears; with them kept and no overshoot it does not, unless a short
overshoot of the rate at the start, sized so that over its 16 updates the weights move as far as
with the moments reset, is added: then it
appears at the same onset (registered; it held). So a large enough early movement of the weights
suffices, and resetting the optimizer is not needed. Two candidate clocks do not date it: Adam's
preconditioned sharpness is highest at each restart, before any onset, so a first crossing of
the stability bar dates the restart at any bar (registered; it failed), and the model's distance
from the corpus unigram reaches its minimum after the transient at half the peak and long before
it at a tenth. Whether the movement must come early is not settled. The same overshoot moved 32
updates later gives none, but at the late overshoot's size an early one reads ``transient'' by
one prompt on one scale and ``none'' on the other, inside a 1.8\,\% change in step. On 256
held-out documents \citep{?library}, counting the centred cloud's drops (\S\ref{sec:4.1}, at its
three gated tolerances) outside the first two transitions, over the six saved states after each
overshoot, the early arms at the late one's size leave 0.8--1.3 more per document than the late
arm, about a quarter to a third of the full overshoot's excess. Rerunning the full overshoot on another order
of the same training rows shifts the count by 1.3--1.7 on average, and the registered bar, the
far end of that spread's 95\,\% interval, was about 2; the prediction that early's excess clears
it failed (registered). Retraining the three arms on that other order gives the same sign
(0.9--1.9 per document on the second order, on 256 other held-out documents), again within that spread. Against a twin of each arm, restarted at the same weights and rate with no overshoot, on each of
three data orders, the late overshoot leaves no more drops than its twin, while the early ones at its
size leave 0.24--1.1 more per document at the same number of updates after the overshoot. The twin's own count is no flat baseline: restarted at the peak rate, it falls within 32 updates to
about a fifth of the count at the restart, on all three orders, and climbs back over the next 96,
while a run continued at the ordinary warmup rate from the same weights stays near the restart's
count and so sits above the twin by about a third of a drop per document on the one order read. The
contrast is therefore against a twin that is itself disturbed by its jump, and an early overshoot's
excess counts its own drops together with the twin's dip. ``Early'' here means within the first 16 updates after the restart, while the loss
still spikes from the jump to the peak rate, against 32 updates later, not early in training. So
where the movement comes matters in sign on three orders, a replication rather than a test across
runs, and its size, which differs between the runs, is not shown beyond the spread of one
reordering (registered; it failed).
```
