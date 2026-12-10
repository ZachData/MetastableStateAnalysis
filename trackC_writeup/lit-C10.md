# Track C — literature scan for C10 (what turns the heads' operator repulsive)

**2026-12-10, at C10's opening** (before any C10 output; the design was frozen by the user, Blocked 230,
from ROADMAP §8 C10's text). Three standard web searches; nothing found tracks the sign of each head's
OV spectrum across training checkpoints of a language model. Earlier scans that bear on it: `lit-C9.md`
(E2's producer), `lit-C8s.md`.

| source | what it says | bearing on C10 |
|---|---|---|
| Geshkovski, Letrouit, Polyanskiy, Rigollet, 2305.05465 | in the particle picture the limiting clusters depend on V's spectrum; a negative eigenvalue repels along its direction; V = −Id collapses tokens to 0 | why the sign split of each head's OV is the object: the repo's E2 is its energy-weighted per-head form |
| Pham, Nguyen, 2512.03058 | conditions on the definiteness of V's symmetric part for tokens converging to 0 or diverging | theory only; uses definiteness, not the energy split |
| 2503.12734 (in-context linear regression, multi-head softmax attention) | positive and negative heads with opposite-sign OV patterns; the sign structure **forms early in training and then persists** | the only training-dynamics statement on OV sign found; a toy task; a lean for a single early date rather than a schedule-driven one |
| Copy suppression, 2310.04625; list-sorting transformers, 2501.18666 | suppression heads have negative-diagonal OV; in the toy they appear during training beside copying heads | a function for a repulsive head (anti-copying); not a per-step series |
| Elhage et al. 2021 (via the primer 2405.00208) | the count of positive real eigenvalues of the full OV circuit as a copying statistic | the token-space analogue of E2's sign; E2 is the residual-space core and energy-weighted |
| 2601.21942 (clustering in deep stochastic transformers) | random value matrices: a phase transition between clustering and noise-driven spreading | at init each head's E2 sits near 0.5 (random sign), the reference 0.5 in d |

**What it changes:** nothing in the frozen statistic. It names one prior lean (sign structure set early
and kept) that L3 would contradict if the date moves with the schedule. No paper found reads the turn's
depth across model sizes or seeds, so L1 and L2 are not anticipated by anything found.
