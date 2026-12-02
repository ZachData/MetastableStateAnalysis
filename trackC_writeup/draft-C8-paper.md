# Draft for `paper/` §7: what sets off the flat arm's transient (C8, C8′)

**For the user to cut; not in `paper/`.** STATE Blocked 195 (a), drafted 2026-12-02 before your
choice; kept through (n1) and (o) and **updated 2026-12-02 at C8′'s close** (worded as Blocked 199
(a); **the choice between (a) and (b) is the user's and still open**: `/challenge-pr` on #429,
finding 1): the last three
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
arm, about a third of the full overshoot's excess. Rerunning the full overshoot on another order
of the same training rows shifts the count by 1.3--1.7 on average, and the registered bar, the
far end of that spread's 95\,\% interval, was about 2; the prediction that early's excess clears
it failed (registered). Retraining the three arms on that other order gives the same sign
(1.0--1.9 per document on the second order, on 256 other held-out documents), again within that spread. At steps
where the early and late arms are equally old the early ones are still above, but every arm's
count rises again after its overshoot, and more after larger ones, so these reads do not
separate when the movement came from how long ago it came. So a large early movement sets the
transient off; whether the same movement later would not, at matched size, is not separated
beyond the spread of one reordering, nor from the age at which it is read.
```

| sentence | source |
|---|---|
| every constant rate from init; ramp none on the first order; the replicate's brief one | §3.88, §3.90 ("from the init"); `paper/` §7 "A replicate pair" |
| overshoot from 256, kept moments; P-SCH10 held | §3.90; `status-C.md` "C8 unit 3" |
| sharpness; P-SCH9 failed | §3.90; "C8 unit 2" |
| unigram minimum | §3.90 ((v) broken) |
| 32 updates later gives none | §3.91 |
| one prompt, 1.8 % band | §3.92, §3.93 |
| 256 documents, 0.8–1.3, about a third, 1.3–1.7 mean shift, bar ≈ 2 (R 1.96–1.98), P-SCH12 failed | §3.95; "C8′ (m) unit 2" |
| other order: same sign, 1.0–1.9 (M_R 1.93, X_R 1.03 at τ 1e-4, on `val`; the first order's M 1.12, X 0.86 on `val` beside), within R 2.32 | §3.96; "C8′ (n1) unit 1" |
| equally old steps: early still above; counts rise again after every overshoot, more after larger; not separated from age | §3.97; "C8′ (o) on one page" (the bound on B_K↑'s order) |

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
other held-out documents" is the library's `val` split ((m) read `test`); "1.0–1.9" is the second
order's two pairs only (the first order on `val` read 0.86–1.12; corrected after `/challenge-pr`
on #429, finding 3, which caught 0.86 counted under the second order). If you keep the rule's "timing" instead
(Blocked 199 (b)), the sentence beginning "At steps where…" becomes: "…the early ones are still
above, so the late arm's extra age does not explain the difference, provided an overshoot's
added count does not grow after it ends and age adds alike to every arm."
