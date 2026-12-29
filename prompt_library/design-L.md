<!-- prompt_library/design-L.md -->
# The prompt library — design (proposed 2026-11-07; revised after `/challenge-pr` on #320, findings 1–5; **frozen 2026-11-07: D1–D5 decided all (a), Blocked 140, the user's**)

Opened 2026-11-07 by `docs/ROADMAP.md` §10.14, the user's: build a larger shared library of real
prompts now, with T5′ paused (`trackT_timaeus/design-T5p.md` "Blocked 139 decided, and T5′
paused"). Row: ROADMAP §5 "Prompt library". Scan: `docs/lit-L.md` (2026-11-07). Infrastructure,
tier 1; nothing is registered, and nothing here touches `claims/registry.json`.

## What it is for

Every ρ_mid on Tracks A and T reads the 7 v1 prompts (`trackA_force/a1a.py` `V1`; `t5.state_stats`),
hand-picked genres, 242–562 tokens each, capped at 512. On T5 U2's records
(`prompt_library/status-L.md` "U0, the design", producer `prompt_library/sizing_u0.py`) the 7 are
**thin for a level and adequate in count for T5's scored Δ, but Δ depends on which text**:

- *a level* (ρ_mid at one step) spreads widely across the 7 in the transitions;
- *Δ*, the within-prompt difference T5 U2 scored, spreads less, consistent with U2's own
  bootstrap, so its SE at 7 is already well under T5's bar of 0.15;
- but one kind of text sets each extreme: the French narrative (`camus_letranger`) is the lowest Δ
  on every Pythia model and on `gpt-2-small`, and the code prompt (`hdbscan_code`) on both
  Dodecahedron models. So what the 7 lack most is coverage of real text, not count.

The library is **more prompts, not longer ones**, drawn from real held-out text by a rule fixed
before any model reads them (the user prefers real text to synthetic sets we choose,
`design-T5p.md` "Blocked 139 decided"), and its size is set by how many items each kind of text
gets (D3), not by the SE of Δ. (Corrected after `/challenge-pr` on #320, finding 1: the first
version sized it from the level's SE and called that the size of T5's effects.)

**What it cannot do.** Make the 7-prompt results wrong or right: a re-read is a reading of a
different population of text, labelled by the old rule beside the old one (D5). Make a library item
"in distribution" for every model: one text set is off one family's training data (D1). Guarantee
an item unseen by a model trained on web crawls (D1). Remove a document-length selection (D2). It is not a fix for T5′, which resumes on the inputs `design-T5p.md` fixes
(ROADMAP §5, `/challenge-pr` on #319, findings 1–2).

## Fixed now (no decision waits on these)

| item | fixed as |
|---|---|
| separate from the battery | the library is not added to `core.config.PROMPTS`. The v2 battery, its hash and its rule 6 stay as they are (`core/prompts.py`): adding 1024 keys would change every manifest's `PROMPT_BATTERY_HASH` and widen every reader that loops over the live battery (`docs/battery_consumers.md`, the growth risk) |
| the 7 v1 and the twelve | unchanged. The 7 stay the bridge: a reader moved to the library reports its 7-prompt value beside, once, in the unit that moves it. The twelve keep their status as Phase 10's confirmation set (`core/holdout.py`); the library absorbs neither |
| pinning (`LESSONS.md` 3) | a manifest in git, `prompt_library/library_v1.json`: the dataset revision (`3be90335b66f`), each file's LFS sha256 (`docs/lit-L.md` §1), the permutation seed, the length rule, the tokenizer (`EleutherAI/pythia-410m`'s, by its file hashes), and per item: row index, Pile subset (`meta.pile_set_name`), character span, sha256 of the item's text, its GPT-NeoX token count. The text itself lives outside git (`data/library/v1/`), rebuilt from the pinned file |
| the loader | `core/library.py`: `load(split, k)` returns the first k items in library order after recomputing every item's sha256 against the manifest (refuses on a mismatch, a missing file, an empty or short item); `library_hash(split, k)` hashes the manifest's first k entries, so a reader's record names its exact input (CLAUDE.md "Name the input"). A reader names k in its design; no reader loops over "the whole library" |
| the sealed split | `core/holdout.py` refuses the confirmation split (D4) to every loader call without `allow_sealed=True`, and `tests/test_holdout.py` checks that no file under `tools/`, `trackA_force/`, `trackT_timaeus/` or `prompt_library/` other than the builder passes it |
| `docs/battery_consumers.md` | gains a library section in U1: who reads it, which k, names its input, refuses on drift |
| text handling | no normalisation, no stripping; the item is a prefix of the document string, cut at the end character of its 512th GPT-NeoX token (the fast tokenizer's offset mapping), so the cut never splits a character. Each reader keeps its own tokenizer and special-token convention, and records its own token count per item |
| the draw | no model sees a candidate before inclusion (`core/prompts.py` rule 5's discipline): the builder reads text and a tokenizer only |

## The units, exit and budget

| unit | what | done when | cost |
|---|---|---|---|
| U0 (this) | scan, design, Blocked 140 | the user decides D1–D5 | writing |
| U1, the build | the draw (D1–D4), the manifest, `core/library.py`, the holdout extension, tests, the `battery_consumers.md` section | **first output populated, checked before the rest is drawn**: item 0 is a 512-token prefix with its subset and hash; then all items non-empty, 512 NeoX tokens each, hashes reproduce on a second build from the pinned file; per-subset shares of the drawn items within a binomial 99 % band of the eligible shares the builder counted; the eligible share of each subset reported (D2's selection, stated) | 2 × 338 MB download, CPU minutes |
| U2, the first use (D5) | T5 U2's trajectories re-read on the library | below | ≤ 2 GPU-hours (180 checkpoints × k items; U2 took 474 s for 7) |
| close-out | the one page, card, Parked | CLAUDE.md "Close out" | writing |

**Exit:** the library and its sealed split are built, pinned and loadable with refusing checks,
and (under D5 (a)) T5 U2's labels are read on it. **Budget: 3 units + close-out** (U0, U1, U2).
At the budget it closes at what it knows; under D5 (b) the exit drops U2 and the budget is 2 + close-out.

**U2, fixed now (under D5 (a)).** *Cells:* T5 U2's three scored trajectories (`dodecahedron-32m`,
`-67m`, `gpt-2-small`) at U2's steps; `pythia-70m`, `-160m`, `-410m` read beside, unscored, as U2
had them (`data/trackT/t5u2/2026-10-30/reading.json`, `"scored": false`). *Statistic and rule:* U2's, unchanged
(`trackT_timaeus/t5c.py`): Δ = ρ_mid(first) − min_t ρ_mid(t); spreads if Δ ≥ 0.15 and the
bootstrap 5th percentile > 0.05; does not spread if the 95th < 0.15; else not told apart; the
bootstrap now resamples library items (k = 1024). *Gate, before any Δ is read on the library:*
U2's own, with k: the known answer (the library path fed the 7 v1 texts reproduces U2's records at 410m
0 and 4000 and 32m 1 and 9536 within 1e-6), the synthetic planted 0.15 at k = 1024 seen "spreads"
≥ 90 % and flat ≤ 5 %, with s set from the library's own spread at 9536 on `-32m` (U2 set it from
the 7; that read enters no Δ). *What counts:* the three scored labels on the library, recorded
**beside** T5 U2's in `trackT_timaeus/status-T.md` as a reading of a different population of text,
not a correction: on the 7, Δ is set mostly by which kind of text (above), so a label that differs
on Pile `val` says the 7's text and Pile's differ, not that U2 was wrong (`/challenge-pr` on
#320, finding 2). The labels per Pile subset with ≥ 32 items, the Pythia labels, the series and
the 7-prompt overlay are described beside, no rule. U2's labels, for the comparison
(`reading.json`; Δ, bootstrap 5th–95th): scored, `-32m` spreads 0.736 (0.669–0.794), `-67m` spreads
0.734 (0.672–0.778), `gpt-2-small` spreads 0.168 (0.153–0.182); beside, 410m spreads 0.298, 160m
spreads 0.171 (5th 0.146), 70m does not 0.101. `gpt-2-small` and 160m sit nearest the bar.

**U2's details (fixed and pushed 2026-11-07, before any library output; nothing in them reads
a model on the library).** Producer `prompt_library/l2.py`, tests `tests/test_l2.py`.

| item | fixed as |
|---|---|
| input | `core.library.load("val", 1024)`, `library_hash("val", 1024)` = `47feaa321fa0…` in every record's meta; Blocked 141 decided (a), the user's: the 30 items kept as drawn |
| reading | T5 U2's loaders, steps and tokenizers (`t5c.TRAJ`, `t5c.load`, `t5c.tokenizer_of`); one item per forward pass as `c2_aniso.states` reads a prompt: the model's own tokenizer, truncated at 512 of its own tokens, float32, eager, TF32 off; per state and item ρ, ρ⁻⁰, m, m⁻⁰, n0 by `t5.state_stats`'s formulas, on the GPU in float64 (median as numpy's) |
| the start-token question (U1's Parked) | answered in code: `check_tokenizer` refuses a tokenizer whose default call adds a token (Pythia's and Dodecahedron's add none, `t2.tokenizer`); each record keeps every item's token count and whether its own tokenizer had to cut it (Dodecahedron's BPE can give > 512 for a 512-NeoX-token item) |
| the bootstrap | T5 U2's (`t5c.spread`: 1000 resamples of items, seed `20261030` per trajectory, one resample used at every step), its item mean taken as a count-weighted mean (`l2.count_spread`; equal to `t5c.spread` within 1e-12 on the same draws, and the synthetic's labels equal `t5c.synthetic`'s at 7, `tests/test_l2.py`); `t5c.spread` itself would hold 53 × 1000 × 1024 × 17 float64 |
| the known answer | `l2.py known`: the 7 v1 texts through this reader at 410m 0, 4000 and `-32m` 1, 9536 against U2's step records (`data/trackT/t5u2/2026-10-30/`): every per-prompt ρ and ρ⁻⁰, the prompt means of all five statistics, and the token counts, ≤ 1e-6. Run before this table was pushed (it reads no library text): max 2.3e-15, code `4d7962561795`; re-run if the code hash changes |
| the synthetic | `t5c.synthetic`'s plant, steps and draws at 1024 items i.i.d., s = SD over items of each item's middle-state median at `-32m` 9536 (`t5c.prompt_spread` on the library) |
| beside, no rule | per Pile subset with ≥ 32 items (8 in `val`) under the same rule and seed; all items but Pile-CC (D1's flag); ρ_mid⁻⁰'s label; per step the 10th, 50th, 90th percentiles over items of each item's middle-state median; the 7-prompt series from U2's `reading.json`; m and n0 at middle states |
| records | `data/library/u2/2026-11-07/` (main tree): per checkpoint an `.npz` (five statistics per item and state, token counts, cut flags) and a `.json` (commit, code, library hash, read time); `known.json`; `reading.json` |

**Pre-authorised fallbacks.** U1: a download whose sha256 differs from the pinned one refuses (no
fallback: the pin is the point); a missing `pile_set_name` becomes the stratum "unknown", counted;
a subset share outside its band is reported, not redrawn (a redraw is selection). U2: a known-answer
miss is a code defect, fixed and re-gated in the same unit; a synthetic-gate miss at k = 1024 stops
U2 and goes to the user.

## Decisions (Blocked 140: decided all (a), 2026-11-07, the user's, as recommended)

One addition in U1, to the cut's mechanics, not the rule: the offsets are taken with the ByteLevel
post-processor's `trim_offsets` off, so each token's end is its own: trimming moves a span's
edges inward past whitespace, which moves an end only for the 3 vocabulary tokens that end in
whitespace after other characters (ids are unchanged; `status-L.md` "U1, the build").

| # | choice | options | recommended, and why |
|---|---|---|---|
| D1 | source | (a) **one shared set**: `pile-uncopyrighted` `val`, read by every model; each item carries its Pile subset, and the web subset (`Pile-CC`) is flagged, so a FineWeb-trained reader can drop it; (b) **per family**: Pile val for Pythia, the FineWeb `sample-10BT` tail for Dodecahedron and the arms; (c) Pile val, used for Pythia only | **(a).** Held out from Pythia by the Pile's split. **For no other model is it known held out:** FineWeb is filtered Common Crawl, and a crawl can hold the same Wikipedia, StackExchange, arXiv or PubMed page as a Pile subset, not only Pile-CC's; the flag marks the most likely overlap, it does not remove overlap (`/challenge-pr` on #320, finding 3). `gpt-2-small`'s training data are unknown (`trackT_timaeus/status-T.md` "T5 U0"), so nothing is known held out from it either. T5 compares the families; on one text set the comparison reads the same prompts. (b) does not do better: its FineWeb tail is held out from T5's arms only, since FineWeb has no validation split and Dodecahedron's documents are not stated (`docs/lit-L.md` §1). Cost of (a): Pile text is off FineWeb's distribution, so Dodecahedron reads text it fits worse (Paloma; `lit-L.md` §2); per-subset reads beside show how much |
| D2 | an item | (a) **one document**, those with ≥ 512 GPT-NeoX tokens, cut to their first 512; (b) packed 512-token windows across documents (no length selection); (c) whole documents up to 512 tokens, lengths varying | **(a).** It keeps v1's shape (one text, ≤ 512 tokens, one cloud) and one length, so ρ is not read across lengths. (b) mixes documents inside one cloud (T5′'s ICL rows: 0.45 carry a break). (c) puts length into the spread. Cost of (a): short documents are excluded, a selection by length, so U1 reports the eligible share per subset |
| D3 | size, order, mixture | (a) **1024 items in a fixed order**: the val rows permuted once (`default_rng(20261107)`), then the first 1024 that meet D2; the mixture is Pythia's own (proportional, in expectation); a reader names a prefix k (256 for per-item costly readers, 1024 otherwise); (b) 256 items; (c) stratified, an equal count per Pile subset (Paloma's per-domain design) | **(a), re-argued after `/challenge-pr` on #320, finding 1.** The SE of Δ does not need 1024: on the 7's spread, 256 already gives a small fraction of the bar (`status-L.md` "U0, the design"; real draws may spread more). What sets the size is the per-subset reads that test text dependence: a subset with a 3 % share of the eligible documents gets about 31 items at 1024 and 8 at 256, so 1024 is what lets the larger subsets be read on their own (≥ 32 items). Drawing 1024 costs CPU minutes; a reader's cost is set by its own k. A prefix of a random permutation is itself a random draw, so every k is a sample of the same population. (b) is enough if no per-subset read is wanted. (c) answers "per domain" directly but weights rare subsets (EuroParl, Enron) as heavily as Pile-CC, so its pooled mean is no model's training mixture |
| D4 | the confirmation split | (a) **`pile-uncopyrighted` `test`, the same rule and seed, 1024 items, drawn and hashed in U1 and sealed** (no model reads it until a registry entry names it, CLAUDE.md "Name the family"); (b) a reserved tail of val (rows after the library's); (c) none now | **(a).** A separate official split, held out from the library as well as from training; drawn now, while no reading exists to select it on; costs a download. (b) shares a file and an order with the library. (c) leaves the next confirmatory claim to build its held-out set after seeing exploration output |
| D5 | first use, and re-reads | (a) **one re-read in U2, recorded beside**: T5 U2's three scored trajectories (three Pythia beside) under U2's frozen rule, per Pile subset too; a differing label is a reading of other text, not a correction to T5 (above); no other reader moves now; new designs take the library by default (T5′ excepted, ROADMAP §5); (b) build only: no reader moves and nothing is re-read until a design asks; (c) as (a), but a differing label is a correction to T5 if it also holds on the English-prose subsets alone | **(a).** The question that motivated the library is whether the 7-prompt ρ_mid readings hold on real text; T5 U2 is the cheapest re-read with a frozen rule and recorded labels, and it uses the library end to end, which (b) never does before a real design depends on it. Recording it beside keeps a change of text from reading as a fix to T5 (`/challenge-pr` on #320, finding 2). (c) is the version that could correct T5, but "English prose" is a subset choice made now with the 7's per-prompt Δ in view, and `gpt-2-small` (Δ 0.168 against the bar 0.15) would turn on it |

## Other ways to answer the question (simplest first)

1. Keep the 7 and widen the bootstrap's honesty: report the 7-prompt SE beside every ρ_mid. Free;
   says how thin the readings are, makes none of them thicker.
2. Add twelve to fifty more hand-picked prompts under the v2 rule. Cheap, but chosen text, and the
   user asked for real text.
3. The library as designed (D1–D5 (a)).
4. Per-family libraries (D1 (b)): matched to each family's data, at the price of comparing
   families on different text.
5. A Paloma-style domain benchmark (D3 (c)) with a decontamination pass against each training set.
   The most complete, and several units of work beyond a library.

## Worth challenging (for the PR)

- D1 (a) puts Dodecahedron on text it was not trained on. If ρ_mid depends on how well a model fits
  the text (`lit-L.md` §2, intrinsic dimension tracks loss), a Pythia-vs-Dodecahedron difference
  could be a data-fit difference. The per-subset reads and the 7-prompt overlay are the only check.
- The 512-token cut is in GPT-NeoX tokens. Dodecahedron's tokenizer splits the same text into a
  different count; a reader capped at 512 of its own tokens truncates or under-fills. Cutting by
  characters, or at the shortest count over named tokenizers, was rejected as more machinery
  than the per-item token counts that make it visible.
- D3's 1024 rests on per-subset reads, not on the SE of Δ (256 would do for that). If no
  per-subset read is wanted, (b) 256 is enough.
- Near-duplicates between the Pile's train and val/test were not checked. Pythia may have seen a
  val document's twin.
- D5 (a) records the re-read beside T5, so the library can never correct a T5 label on its own.
  (c) would let it, at the price of a subset choice made with the 7's per-prompt Δ in view.

## L′ (a): length or text, and the families' prefix (2026-12-13; frozen before any output)

Queue row X11 (`docs/EXTENDED_STATE.md`), ROADMAP §5 "Library L′" (a); from `/challenge-pr` on #322,
finding 2. Unblocked: no Blocked item reserves it. Tier 1, description; nothing is registered; the
library's `val` split only (`test` stays sealed). **Producer `prompt_library/l2p.py`** (a new file;
`l2.py` and its records are not touched), tests `tests/test_l2p.py`.

**Two questions, both stated before any prefix statistic is read.**

- **Q1 (length or text).** On the library, ρ_mid sits below the 7 v1 prompts in the fall by up to
  0.10–0.13 (`status-L.md` "U2"). Each item is read at 511–512 tokens, the 7 at 242–512. If each
  library item is read at the 7's lengths, does the gap close?
- **Q2 (the families' prefix).** Dodecahedron's BPE cuts every item at 512 of its own tokens, a
  shorter span of text than Pythia's 511–512 NeoX tokens. Reading the Pythia-tokenised models on
  that same span, how much does Δ move?

**What is read.** The same six trajectories, the same 180 checkpoints, the same 1024 `val` items
(`library_hash` pinned in every record), one item per forward pass, float32, eager, TF32 off,
as `l2.py`. Both families are causal, so ρ over the first n tokens of one pass equals ρ of the
n-token text read alone (checked, K2). Per item and state, `l2p.py` keeps ρ and ρ⁻⁰ over the first n
tokens for every n in the **prefix set** and, for the NeoX-tokenised models, at the item's **span
length**:

- **n = full:** the item's own length (511–512 NeoX; 512 of Dodecahedron's);
- **the 7's lengths** under the trajectory's tokenizer, each capped at 512 (NeoX 465, 242, 512, 446,
  286, 482, 467; Dodecahedron 512, 484, 512, 512, 323, 512, 512), and an item shorter than n reads
  its whole length;
- **a grid** 32, 64, 128, 192, 256, 320, 384, 448;
- **the span (NeoX-tokenised models only):** n_c(item) = the number of NeoX tokens whose end offset
  is ≤ the end offset of the item's 512th Dodecahedron token (`32m` tokenizer; `67m`'s is the same,
  checked). Probe on the first 64 items: n_c 206–493, median 446.

**Statistics (all on ρ_mid, T5 U2's: the median over the middle states of the item-mean).**

*Q1.* For each trajectory: s7(t) = the 7's ρ_mid series (T5 U2's records); sL(t) = the library at full
length (this run's n = full, which K1 ties to `l2.py`'s records); sM(t) = the library at the 7's
lengths: per item, the mean over the 7 lengths of ρ at that prefix, then the item mean. t\* = the step
of the largest gap s7 − sL on the point estimates; G = the gap there. **If G < 0.03 the trajectory
reads "no gap to explain"** (placed, not calibrated: below the 0.024 step jitter of
`status-L.md` "U2"). Otherwise **share = (sM(t\*) − sL(t\*)) / G**, the part of the gap that reading at
the 7's lengths removes, with an item bootstrap (the same 1000 resamples at both series, `l2.py`'s seed,
t\* held at the point estimate; the 7 are fixed, so their side has no interval, which is a limit).
**Label:** "length" if the 5th percentile of share > 0.67; "text" if the 95th < 0.33; "both" if the
5th ≥ 0.33 and the 95th ≤ 0.67; else "not told apart". The thresholds are placed (thirds), not calibrated.

*Q2.* For each of the four NeoX-tokenised models y: ΔΔ_y = Δ_y(span) − Δ_y(full), T5 U2's Δ on each
read, with an item bootstrap on the difference (same resamples). **Label:** "length matters" if the
5th percentile > 0.02 or the 95th < −0.02; "length does not matter" if both lie within ±0.02; else "not
told apart" (0.02 placed: about the step jitter). Beside, no rule: for each Dodecahedron d, how much of
Δ_d − Δ_y(full) the span removes, (Δ_y(span) − Δ_y(full)) / (Δ_d − Δ_y(full)); these two families
differ in model, size and data, so this share is not a decomposition of anything.

*Beside, no rule.* T5 U2's label on every one of the six trajectories at the 7-matched mix, at each
grid length, and (NeoX) at the span; Δ and its item bootstrap on each; ρ⁻⁰ for all of it.

**Gate, before any share is read** (a miss is a code defect fixed in the same unit, or a stop):
- **K1, prefix = full reproduces `l2.py`:** the 7 v1 texts through `l2p.py` at 410m 0, 4000 and `-32m`
  1, 9536 against T5 U2's records (every per-prompt ρ and ρ⁻⁰, token counts), and the first 8 library
  items at the same cells against `l2.py`'s stored records, both ≤ 1e-6 (`l2.py`'s bar).
- **K2, causality:** for the 7 texts and 3 library items at the same four cells, ρ and ρ⁻⁰ from the
  prefix of a long pass at n = 64, 242 (≤ the text's length) and the item's span equal the same
  tokens fed alone as an n-token input, ≤ 1e-4 (placed: 200 times below the 0.02 the labels turn on;
  float32 matmuls at two lengths differ in the last bits). **The observed maximum is quoted.**
- **K3, the span:** n_c ∈ [10, 512] for all 1024 items; its NeoX tokens end at or before the cut and
  the next one past it; `32m` and `67m` give the same n_c.
- **K4, the share's arithmetic, planted** (structural: it checks the arithmetic, not robustness to
  other noise, `LESSONS.md` 4 and 6): synthetic items at the real design points (k = 1024 items, the
  trajectory's real steps, s = the item SD of (matched − full) ρ_mid at t\* on the real records), a
  planted true share of 0, 0.5 and 1 at the real G: the label must read "text", "both", "length"
  in ≥ 90 % of 200 draws each.

**Cost.** ≈ 77 min on the RTX 3080 (the forward passes `l2.py` made; prefix statistics come from
cumulative sums on the GPU, one pass per state). Records: `data/library/l2p/2026-12-13/` (main tree).

**What would change a decision:** whether the library's lower fall against the 7 is text or length
(whether a later reader may use the 7's values as a stand-in for the library's); how much of a
Pythia-against-Dodecahedron difference on the library is prefix length (whether a family comparison on
it needs the span).

**Design preflight.** `tools.design_preflight` takes a detection rule's nulls, a trained population and
a planted control at three doses; this unit has no detection rule (its shares are descriptions) and no
null population, so the report does not apply. K4's planted control at three shares is the nearest check.
Not run; the user's to require otherwise.

**Worth challenging.** (1) Q1's share is read at one step (t\*), the step of the largest gap, picked from
the same data; the beside Δ at every length shows whether the answer depends on that step. (2) The 7 are
7 texts of one author's choosing, so "the 7's lengths" is 7 numbers; a share near 0 or 1 may reflect which
lengths they are. (3) The span matches *text*, not tokens: NeoX tokens ending inside the cut, so a Pythia
read ends at most one token short of Dodecahedron's last character. (4) Dodecahedron models have no
span reading (they are cut at 512 of their own already).

## X11b: which kinds of text carry the gap (2026-12-13; frozen before any reading; descriptive, no rule)

Queue row X11b, from L′ (a)'s Parked: L′ (a) read the library's lower fall against the 7 as **text, not prefix
length** (`status-L.md` "L′ (a)"). This reads *which* text, from L′ (a)'s own records at n = full, with no new forward
pass. **No label and no threshold**: three tables. Producer `prompt_library/l2k.py`, CPU, about a minute.

For each of the six trajectories, at **t\*, the step L′ (a) picked** (`reading.json`, not re-chosen):

1. **Where the 7 sit in the library's item distribution.** Each prompt's ρ_mid (the median over the middle states of
   its ρ, T5 U2's per-prompt records) as a percentile of the 1024 items' ρ_mid (the same functional per item). Reported:
   the seven percentiles and how many of the 7 lie above the library's median.
2. **The gap by subset.** s7(t\*) − s_sub(t\*) for each Pile subset with ≥ 32 items (`SUBSET_MIN`), with an item bootstrap
   (5th–95th, the 1000 resamples of L′ (a)); the whole library's gap beside.
3. **The nearest subset to each prompt.** For each prompt and subset, d = the largest |ρ_mid,p(t) − s_sub(t)| over the
   trajectory's steps (s_sub: the subset's item mean, then the median over the middle states); the nearest subset per
   prompt and trajectory, and whether it is the same on ≥ 5 of the 6 trajectories.

**Known answers (before any table is read; refused otherwise).** K1: the subsets pooled give L′ (a)'s full-length library
series s_L to ≤ 1e-12. K2: the 7's series rebuilt from the per-prompt records equals T5 U2's `reading.json` series to ≤ 1e-9.
**Limits.** The 7 are seven texts: a percentile among 1024 items says where one text sits, not what a population of such
texts would do. A subset with 36 items (DM Mathematics) has a wide interval. "Nearest" is a distance in series, not in text.

## Note after the first run of L′ (a) and X11b (2026-12-13, CodeRabbit round 5 on #482; the rule and thresholds are unchanged)

- **The share interval is conditional on the point gap.** The reported 5th–95th percentile of the share resamples the items in both
  library series (full length and the 7's lengths) and divides by the *point* G at the point t\*; `share_label` applies to that
  conditional interval. The reader now also records, beside and with no rule, a ratio bootstrap that retakes G in each resample
  (resamples with G below the 0.03 bar dropped; reported only if ≥ 90 % are kept), with its label.
- **`known.json` is bound to the records' k, library hash, span identity and seven texts** (a known answer on a shorter library prefix,
  or other prompt texts, is refused by `read`), and `code_sha()` now hashes T5 U2's `prompts_hash` of the 7 texts; `read` refuses
  records whose `prompts_hash` differs from T5 U2's `meta.json`. These changed the code hash, so the whole of L′ (a) was re-run on the
  corrected code into `data/library/l2p/2026-12-13-r2/` and compared with the first run (`2026-12-13`, kept): all 180 records are bit-identical, and the six labels are unchanged (`status-L.md`).
- X11b: `n_above_library_median` counts prompts whose value exceeds the median (not percentile > 50); tied nearest-subset modes are all
  listed in a fixed order; the record names the U2 inputs and the code by hash.

## L′ (b): near-duplicates against the Pile's train split (frozen 2026-12-29 11:51, before any train shard was scored whole)

The user's pick (2026-12-29, `docs/state_log.md`, X15). ROADMAP §5 puts it before any registry entry may name
`test`. No model is read; `test`'s text is read only to compare it.

| fixed | value |
|---|---|
| stream | the 30 `train` shards of `monology/pile-uncopyrighted` at the library's revision; each shard's size and sha256 are checked, nothing is kept on disk |
| candidate | a document containing any of an item's up to 32 windows of 48 bytes of its JSON-encoded text |
| score | the share of the item's 8-token shingles (words and punctuation marks) the document holds |
| near-duplicate | score ≥ **0.5** (placed); ≥ 0.2, ≥ 0.9 and = 1 reported beside |
| the family | the 1024 `val` and 1024 `test` items; the count of near-duplicates per split, and by Pile subset |
| refusals | fewer than 30 shards, mixed code, a canary text not found on a shard (`l3_dup.py`) |

**Known answer** (`l3_dup known`, run before this section): 20 exact copies all scored 1; 20 with 3 % of words
replaced all flagged (median 0.83); 20 with 25 % replaced none flagged (max 0.43); 40 items in no document none
flagged. Planted null fails if the windows or shingles match text that shares only its vocabulary.

**Tried before the freeze:** the known answer above; and a speed run on the first 1,697 documents of shard 00,
after the 0.5 bar was in the code, which printed one item at 0.81 (137 items hit). The bar did not move.

**Limits.** `pile-uncopyrighted`'s train is the Pile's with some subsets removed; Pythia trained on the full Pile,
so an item duplicated only in a removed subset reads as clean. A rewrite that leaves no 48-byte window intact is
not found. A share below 0.5 is not a clean bill: shorter overlaps (a licence, a quotation) stay. A preflight
report does not apply: there is no null population for a text match.

