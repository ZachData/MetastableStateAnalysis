# Draft for `paper/` §7: what sets off the flat arm's transient (C8, C8′)

**For the user to cut; not in `paper/`.** STATE Blocked 195 (a), drafted 2026-12-02 before your
choice; if you take (b)–(d), this file is dropped. Every number points to its `PROJECT.md` §3.x
and `status-C.md` section; nothing here is new. Placed after §7's "A replicate pair" paragraph,
which ends on the replicate harness arm's brief transient.

```latex
\textbf{What sets the transient off?} Read on 70m, one run per arm; two readings were
registered before their output, the rest is description. From the initial weights, every
constant rate we tried gives the flat arm's transient: the peak with fresh or with warmed Adam
moments, half the peak, and a tenth, where it comes long after the first updates; only the
ramp gives none. From the harness arm's state at step 256, with its Adam moments kept, a short
overshoot of the rate right after the restart, sized so that the weights move as far over its
16 updates as they do under a fresh Adam, gives the transient at the fresh restart's onset;
without it the weights move less and there is none (registered; it held). So the restart is not
what matters; the early movement is. Two candidate clocks do not date it: Adam's preconditioned
sharpness is highest at each restart, before any onset, so a first crossing of the stability bar
dates the restart at any bar (registered; it failed), and the model's distance from the corpus
unigram reaches its minimum after the collapse at half the peak and long before the transient at
a tenth. Timing matters as well as size, but by little. The same overshoot moved 32 updates
later gives none. At the late overshoot's size, an early one reads ``transient'' by one prompt
on one scale and ``none'' on the other, inside a 1.8\,\% change in step. On 256 held-out
documents \citep{?library}, counting the centred cloud's drops (\S\ref{sec:4.1}, at its three gated
tolerances) outside the first two transitions, over the six saved states after each overshoot, the early arms at the late one's size leave 0.8--1.3 more per
document than the late arm, about a third of the full overshoot's excess; but rerunning the full
overshoot on another order of the same training rows moves the count by 1.3--1.7, and the
registered prediction that early exceeds that spread failed. So the transient follows a large
early movement of the weights; how large, and how early, is not placed beyond about the spread of
one reordering.
```

| sentence | source |
|---|---|
| every constant rate from init; ramp none | §3.88, §3.90 ("from the init") |
| overshoot from 256, kept moments; P-SCH10 held | §3.90; `status-C.md` "C8 unit 3" |
| sharpness; P-SCH9 failed | §3.90; "C8 unit 2" |
| unigram minimum | §3.90 ((v) broken) |
| 32 updates later gives none | §3.91 |
| one prompt, 1.8 % band | §3.92, §3.93 |
| 256 documents, 0.8–1.3, about a third, 1.3–1.7, P-SCH12 failed | §3.95; "C8′ (m) unit 2" |

**Open for your cut:** `\citep{?library}` has no entry (the prompt library is ours; a footnote
may do); "drops" is §3.2's term and the centred cloud is §4.1's (C8′ (m) read `e1c` at τ
9.61e-05, 1e-4, 3e-4, C4's gated arms); P-SCH11 (the unigram dip's
depth, falsified, §3.91) is left out as not about the trigger; the replicate harness arm's own
brief transient (§7's last paragraph) is not reconciled with "the ramp gives none".
