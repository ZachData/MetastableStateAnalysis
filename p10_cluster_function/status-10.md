<!-- p10_cluster_function/status-10.md -->
# Phase 10 — STATUS

<!-- phase-card -->
## Card

- **Question:** What are the particles' metastable clusters made of and what do they do: is a cluster a parking lot that the metric makes cheap to leave but where particles stay, or a category with a functional and causal role, and can the drive that forms clusters be used as an instrument?
- **Inputs:** `pythia-410m` only. The Phase 1 sweep (152 dirs, 19 checkpoints × 8 v1 prompts, battery `1e47918ef77a`), with HDBSCAN labels backfilled from its activations, and the pilot sweep on `HDD_1TB` (243 dirs, 27 checkpoints, native labels) as the second measurement. Seven records at 2 000 permutations: `data/analysis/p10_*.json`. Stage 0 (option B): 20 v2 prompts × 19 checkpoints = 380 runs, battery `06790b90dcfe`, pin `64a4087`, selected only through `data/phase12/stage0_logs/stage0_index.json`; progress lives in `p10_cluster_function/handoff-10.md` §0.3. The 12 new prompts are held out (Registry)
- **Results:**
  - The trained-model attention flip toward unclustered tokens is all causal mask at initialisation on 410m (corrected gap 0.004 against a raw 0.26). Its trained part, and the "~94 % mask" share, are two tokens per prompt (R3, row below) — `p10_cluster_function/status-10.md` §1.1, `p10_cluster_function/status-10.md` §1.17
  - F0: the earliest member of a density cluster sits late, not early, against the prediction, and the within-cluster restricted null leaves the effect in place. It measured a proxy for the paper's strong Rényi centre, so it is not evidence on the parking account — `p10_cluster_function/status-10.md` §1.2, `p10_cluster_function/lit-10.md` §11.4
  - F1: the identity coupling is the optimal transport plan at 3 630 of 3 648 layer boundaries, so every per-layer displacement on record is the true `W_2`. `swap_fraction` counts repeated tokens, not motion. Clustered particles move less than noise only in a window, steps 32–512 — `p10_cluster_function/status-10.md` §1.3
  - F12: raw `log Z` is almost all position. The sink is the minimum of raw `Z` and the maximum of corrected `Z` at every β tried, so the β-unit convention does not touch it. The raw clustered-minus-noise sign is already present at step 0, because HDBSCAN clusters by density — `p10_cluster_function/status-10.md` §1.4
  - F1 and F12 together read "parked, not pinned" at steps 32–64, a window the trained model passes through. This rests on reading `Z` as a metric, and the density confound is argued from step 0, not controlled — `p10_cluster_function/status-10.md` §1.5
  - F1 and F12 on the pilot's partition: per-step means within 0.005 and 0.008 at the shared steps, and no changed unit flips sign at step 32, the least stable step (50/50, 159/159). Below-baseline `Z` lasts past 512 on both sweeps (to 4000 on WDS, non-monotonically to 11 000 on the pilot), which F12's baseline table had left out. Same activations clustered twice — `p10_cluster_function/status-10.md` §1.13
  - The 410m sweep had no density partition in 152 of 152 dirs, and `pair_agreement`, the only semantic instrument, wrote well-formed zero records. The backfill re-derives the labels, bit-checked against the pilot, and does not rerun the analysis — `p10_cluster_function/status-10.md` §2, `p10_cluster_function/handoff-10.md` §1.2
  - The stored HDBSCAN partition's run-to-run floor (ARI 5th percentile 0.347, almost all `repeated_tokens`) is float32 cosine distances: refit on float64 from the same activations, the two sweeps agree at ARI p5 1.000 over all 2 600 layer-records (99.1 % identical), and Stage 0's stored `repeated_tokens` labels are rounding (ARI to float64, mean 0.23); the other 7 prompts' stored labels hold (mean ≥ 0.998). Stored labels are still float32-derived, so every reader pooling `repeated_tokens` includes one noise prompt in eight (`p1d_cluster_ensemble/status-1d.md` "Float64 distances, and Phase 10 §3's floor re-run on them"). A0 and F0 hold on the second sweep; per-layer claims stay exposed — `p10_cluster_function/status-10.md` §3, `p10_cluster_function/status-10.md` §3.1, `p10_cluster_function/status-10.md` §1.11
  - Stage 1 steps 1 and 2 on the pilot agree with Stage 0 to ≤ 0.004 at all 13 shared steps; the handoff's first-look table averaged 9 prompts, not 8. No null — `p10_cluster_function/status-10.md` §1.11
  - The per-layer co-membership and lexical-carry claims hold on the pilot's partition: 3 103 of 3 120 and 383 of 384 per-layer readings agree, all but one disagreement a flip at the ±0.05 floor, and every quoted cell at a shared step (the trained model: 143000 only) is within 0.005. Most cells are bit-identical: 100 of 2 600 run-layers have a different partition. Same activations clustered twice, so this bounds HDBSCAN's instability only. No null — `p10_cluster_function/status-10.md` §1.12
  - 410m's step 0 and step 1 are the same weights, so the checkpoint axis has 18 distinct points — §3.51.3
  - `pair_agreement`'s "ext_semantic" count is mostly a repeat count on Pythia (repeats have cosine 1 at layer 0). Over training the repeat share of mutual-NN pairs falls, and the non-repeat pairs that replace them become similar in the trained embedding. No null — `p10_cluster_function/status-10.md` §1.6
  - Which tokens are clustered is mostly copy count at init and in shallow layers (`min_cluster_size=2`, copies coincide at layer 0), and a moderate effect in the trained model's deep layers. Among unique tokens BPE rank does not predict it; class does, weakly and against trash collection. No null — `p10_cluster_function/status-10.md` §1.7
  - At step 0 layer 0 the partition is what HDBSCAN makes of Gaussian noise with planted duplicates (twins noise at 0.14, singletons clustered at 0.43). At layer 0 the cluster count tracks the prompt's repeated token types at every checkpoint (7-prompt mean ratio 0.92–1.01; per run 0.78–1.24), and ≥ 63 % of clusters at any layer hold a repeat. Phase 1's `max_alive` falls at layer 0 in 92 of 133 runs, mean 57–63 at every step against 59.7 repeated types: on these runs the carrying capacity is mostly a repeat count. `repeated_tokens` is a different mechanism (~50 deep-layer clusters). No null — `p10_cluster_function/status-10.md` §1.8
  - Clustered unique tokens, against step 0: at init, clusters at depth already follow each token's own (random) embedding carried in the residual. Training adds their own class (Δ +0.20 over a random draw, by step 512) and moves them away from copy groups. Own-embedding similarity adds only +0.12, and adjacency a depth-only share. No null — `p10_cluster_function/status-10.md` §1.9
  - At step 512 the network computes that class effect (+0.20 beyond own-embedding similarity; a purely lexical cluster scores ≈ 0). Trained, it is mostly what the embedding already groups: L12 sits on the lexical control, L24 is +0.05 above it. The control was added post hoc. Clustered tokens keep less of their individual layer-0 direction. Context vs per-token feature is not separated. No null — `p10_cluster_function/status-10.md` §1.10
  - Lemma C.1's saturation is a formula for Phase 1's 50–55 carrying capacity — `p10_cluster_function/math-10.md` §5.4, §3.53
  - The re-read's label source (R0, an instrument, nothing re-read yet): 1d's working definition and its ladder (c0 → c3, two arms) at all 18 checkpoints on the 7 v1 passages, every P = 0 pass ≤ 2.9e-7 from Stage 0, nothing refused, reproducing the definition's 62 / 810 records exactly, member set by member set. A float64 refit of the stored partition (c0f) is identical to it in 2,924 of 3,024 records. Steps 0–32 have too few readable c3 records and read on c2, so the c2 / c3 switch falls inside F1's 32–512 window — `p10_cluster_function/status-10.md` §1.14, `p10_cluster_function/design-10.md`
  - R1, the token-composition (unique tokens), co-membership and lexical-carry rows re-read on the definition, c0 reproducing the published records exactly. No row holds at every cell; the quoted class claims keep their labels where they were quoted (rank does nothing trained; class co-membership +0.21; step 512's class effect +0.15 beyond a matched lexical cluster, ~0 trained at L12), and class against trash collection comes earlier, from step 512 rather than 16000, which flips its sign at 512. c0's 64–512 dip in the embedding lifts is the old partition's. Adjacency's Δ flips because stable step-0 groups are runs of neighbours (the c2 baseline) while c3's raw trained lift is larger than c0's. On the rules' own cells 16 / 18, 170 / 255 and 16 / 18 labels agree with c0 — `p10_cluster_function/status-10.md` §1.15
  - R2, F1 and F12's gap re-read on the definition, c0 reproducing the published records at every unit. F1 does not hold by its per-step rule (9 of 18 steps): the strong 64–512 difference is there on c3, and the late tail keeps its size but drops to none on c3's smaller member sets; c0 under the rule stays negative to 54000, so the published window was a magnitude reading. F12's gap reads "below" at every step on c3 because its baseline, c2's step 0, is the densest population on the axis (+1.32); c3's raw sign keeps c0's shape (below 32–256, above from 4000) and its own step 0 shows no density confound (−0.15, 15 records). Every changed label first changes at the token rules or the centred frame. The parked window (F1 negative with F12 below) is 64–512 on the primary. F12's label is replaced by R2m (next line) — `p10_cluster_function/status-10.md` §1.16
  - R2m, F12 against a matched control (each step's member set scored on step 0's activations at the same positions). On the definition (c3), members are less dense than the same tokens were at init at 32–256 (every prompt at 32–128), as dense at 512–1000, and denser from 2000 (+0.12 to +0.27, 6–7 of 7 prompts, sign p 0.016–0.125; mostly the learned groups at 143000); c2, the primary at 8–32, reads below from 8. c3's tokens were not dense at init (control −0.08 to +0.13 from 256 on), so R2's "below at every step" was c2's step-0 baseline. On the old partition the control is +0.09 to +0.35, part of the old step-0 density confound; its crossover lies between 1000–2000 and 8000–16000 (the control and the step-0 baseline bracket the selection effect). The parked window is 64–256 on the primary; c3 agrees with c0 at 16 of 17 steps (the primary at 14, two of them c2's). Selection, context and norm not controlled — `p10_cluster_function/status-10.md` §1.18
  - R3, A0 re-read under T4 (the sink and massive-token columns dropped, rows renormalised), c0 reproducing the published record at every unit. A0 does not hold. Its raw flip is position 0 and one massive token per prompt: out of the means on the old labels, the sweep's raw gap falls from +0.49 to +0.06 and reverses from step 16000, and the late residual goes with them; T4's renormalisation adds little. Under T4 the sweep-pooled raw gap is ≤ 0 in every column, and per step the mask explains under 0.4 of any flip from 1000 on. On the definition, members against the rest at the same positions leave a residual window, +0.05 to +0.09 at 2000–16000, gone from 32000 (the pooled late gap is position); never significant per unit — `p10_cluster_function/status-10.md` §1.17
  - R5c, 5c's flip on `gpt2-large` with the sink out (stored runs, 21 prompts, trained and random, 5c's partition). It does not survive. With position 0 in, random weights give the same raw gap as trained (+1.52 against +1.59), all causal mask, so the flip was never trained-specific on this random arm. Out of the means, trained's raw gap is −0.03 (7 of 21 prompts positive). The trained-only gap beyond the mask (+0.23, 16 of 21) is position 0. Position 0 is the only T1–T2 token and is unclustered in every trained unit. ALBERT not read — `p10_cluster_function/status-10.md` §1.19
  - R6, the cross-checkpoint matcher (an instrument: adjacent steps, same prompt and layer, containment ≥ 0.5, MONIC's kinds, on R0's labels). From 4000 to 54000, 56–67 % of the definition's groups survive each boundary, with changed members (median Jaccard 0.75–0.83). Few of its births and deaths are new groups: most are groups that persist in c2a and fail or pass a filter, or that c2a splits or merges. No 143000 group's unbroken lineage reaches back past 256, and 89 % start after 2000, though chains last about 3× longer than independent breaks would give. The old partition's 17 % of 143000 clusters traced back to step 0 lie off the definition's positions: the same call on the kept positions has none. Its null (permuted labels) only rules out chance overlap — `p10_cluster_function/status-10.md` §1.20
  - R6w, whether the co-membership and lexical-carry drift happens within lineages (each step's change split exactly into the persisting groups' change and entry / exit terms, on R6's links). On the definition, from 512 to 143000, replacement does not carry the drifts measured in the embedding: entering and leaving groups sit where the persisting ones do, and the persisting groups move, mostly by 2000 (class beyond a lexical cluster −0.12, own-embedding similarity +0.18). A shift of the layer-0 frame under every group would read the same way, and where the drift is, groups with identical members move at least as much as changed ones (few links). Same on the unfiltered groups and the old partition, and on both record sets. Layer mean only; descriptive, no null — `p10_cluster_function/status-10.md` §1.21
  - R6f, R6w's within split into members against frame (every step's groups re-scored in one fixed layer 0, step 512's and step 143000's). For own-embedding and within-class embedding similarity it is the frame, pooled and in 5–7 of 7 prompts: the token embedding moves under the definition's groups, mostly 512 → 2000, so there "trained, mostly what the embedding groups" reads as the embedding coming to group what the groups held. For class beyond a lexical cluster the prompts split, so whether the groups became lexical stays open (the pooled members part ≤ 0.03 is partly prompts cancelling). Same on the unfiltered groups; on the old partition about a third of the class-beyond-lexical drift is membership. Layer mean only; descriptive, no null — `p10_cluster_function/status-10.md` §1.22
  - R7, the context-shuffle test (each group's tokens re-clustered with their passage block-shuffled at four grains, and each token alone after the sink). From 512 on, the label depends on the bar: on each group's own floor it is mixed (39 % at 512 and 48–61 % after survive with their token alone, a third break under a token shuffle); on a fixed bar, and among the groups whose floor clears chance, breaking under a shuffle is the largest share (about half to two thirds). The own floor is below chance for a third or more of the groups, and those come out token-alone. Deeper groups survive alone less. Before 512 no shuffle moves any group: the model starts using order between 256 and 1000. The token-alone input moves states even at init, and a shuffle also breaks some token-alone groups, so neither label is a pure reading of context. At 512, groups that break under a shuffle are as same-class as token-alone ones, so the class grouping there is not only a per-token feature. Descriptive, no null — `p10_cluster_function/status-10.md` §1.23
  - R8, the own-floor check on the definition's "moves" filter (a chance level per group from 2000 random same-size sets against the passage's own partition, a proxy for the moved passages'). Requiring every moved passage's match to beat chance as well as the group's own floor keeps 87–91 % of the definition's records at steps 64–1000 and 93–97 % after: at the placed 90 % bar and not resolved by it (over 7 prompts the intervals straddle it; one passage carries 64–256). What holds: at init "moves" is mostly chance (step 0's 62 records halve), and the drop is about twice as large at 64–1000. Most groups whose floor is below chance still pass, intact. The stricter set is a candidate; the choice is the user's — `p10_cluster_function/status-10.md` §1.24
  - R8x, the exact check: the same test with each moved passage's own partition in place of the proxy. The proxy was close (exact in the median, a few records per step classified differently), and the stricter set keeps 0.88 and 0.89 of the definition's records at steps 128 and 1000, below the placed 90 % bar (93–98 % from 2000), so by the rule the drop holds and the stricter set is recommended as the definition; 7 prompts still cannot resolve the bar or the drop's size, and pooled over 64–1000 the stricter set keeps 0.905 — `p10_cluster_function/status-10.md` §1.25
  - R9 / R1, the token-composition, co-membership and lexical-carry rows read again with the chance-aware definition (c3x) leading, c0–c3 reproducing R1's records exactly. R1's reading is unchanged on it (it held on neither column by the design's rule): 15 of 432 labels change from c3 to c3x, every one a value moving across the ±0.05 floor from within 0.04 of it, single-layer values move by up to 0.07 (median 0.002–0.003), and the quoted claims keep their values to 0.01 (class co-membership +0.22, step 512's class effect beyond a lexical cluster +0.15). One rule cell changes: the trash-collection verdict reads against at 1000 as well as 2000 — `p10_cluster_function/status-10.md` §1.26
  - R9 / R2, the transport row (F1), the corrected-density gap (F12) and their joint "parked" reading, again with c3x leading, c0–c3 reproducing R2's records exactly. Nothing changes: 0 of 12 labels per row, the windows are R2's (negative and parked at 64–512), and at 64–143000 means move by up to 0.03 (F1) and 0.07 (F12, at 1000). Only F1's is a test: F12's gap label could not have changed, since it sits about 1 below its baseline on both columns, so the joint reading here is F1's — `p10_cluster_function/status-10.md` §1.27
  - R9 / R2m, F12 against its matched control and the joint "parked" reading, again with c3x leading, c0–c3 reproducing R2m's records exactly. Unchanged: the windows are R2m's (below the control at 8–256, parked at 64–256) and the late "above" is the same (+0.12 to +0.28, 6–7 of 7 prompts). One label of 12 changes: step 512 moves from as to above the control, a value crossing the floor from within 0.005 with 2 of 7 prompts below. So on c3x the "as dense" stretch is 1000 alone. The raw sign beside it changes at 1000 and 2000, but the control moves with it, so the matched gap moves by at most 0.02; a shift that size could flip only 512 and 1000, and the steps that set the windows sat 0.07 or more from the floor — `p10_cluster_function/status-10.md` §1.28
  - R9 / R3, A0 under T4 again with c3x leading, c0–c3 reproducing R3's record at every unit. By the rule no label moves (no flip in the sweep, the residual appears 1000–2000 and persists on the primary, 0 of 12 per-step labels change), and the same-position residual is still a window at 2000–16000 (+0.06 to +0.12 on c3x), gone from 32000. Where the residual starts is not resolved by 7 prompts on either column: at 2000 it reads residual in 0.60 (c3) and 0.52 (c3x) of prompt resamples; from 8000 it is stable — `p10_cluster_function/status-10.md` §1.29
  - R9 / R6, the cross-checkpoint matcher re-run with c3x as a column, c0–c3 reproducing R6's record exactly. None of R6's five headline readings changes by the rule fixed before the run: from 4000 the share of groups surviving each boundary is within 0.009 of c3's (0.56–0.67), survivors keep a median 75–83 % of their members, new births and deaths stay ≤ 7 %, no lineage at 143000 starts before 256, and chains still outlast independent breaks (10.9 % reach 2000 against 3.7 %). The columns differ by more than 0.05 only at 2–16; the groups c3x drops are less stable than those it keeps at almost every boundary, and too few from 4000 to move the pooled share. The clauses on survival, member change and new groups could hardly have failed; only the two lineage clauses had room to — `p10_cluster_function/status-10.md` §1.30
  - R9 / R6w, the drift-within-lineages split re-run with c3x as a column, c3, c2a and c0 reproducing R6w's record exactly. By the rule fixed before the run the headline changes in 1 of its 14 cells, at the floor: adjacency on R1's records, +0.050 → +0.060, its persisting groups' rise opposed by replacement on both columns, as on c3. What R6w quoted holds: the embedding drifts are carried by the persisting groups, not by replacement (on R1's records, 512 → 143000, layer mean, class beyond a lexical cluster −0.123, within −0.123; own-embedding similarity +0.185, within +0.165; within-class embedding similarity +0.150, within +0.115; each within 0.012 of c3), and `same_class` does not drift. 12 of 77 labels change in all, 9 of them on single layers R6w did not read; there is no reference for how many a random drop would move — `p10_cluster_function/status-10.md` §1.31
  - R9 / R6f, the members-against-frame split re-run with c3x as a column, c3, c2a and c0 reproducing R6f's record exactly, with a random-drop reference (100 draws dropping c3x's number of groups at random). The headline is unchanged: all 6 row labels read frame on both columns, and no random drop moves one. 6 of 60 per-passage labels change, within what random drops do (median 7, 95th percentile 10). Three of them come from records c3x empties, which every draw must empty too, so the reference cannot judge them; the other three are within the draws. Embedding similarity still reads as the embedding moving under the groups; class beyond a lexical cluster stays undecided per passage — `p10_cluster_function/status-10.md` §1.32
  - R9 / R7, the context-shuffle labels with c3x as a column, filtered exactly from R7's stored per-group records (no pass), c3 and c2 reproducing R7's record exactly, with the random-drop reference matched per (step, passage). The step labels are unchanged at every step (mixed on the own floor, context at 256; context on the fixed bar). 7 of 144 band and per-passage labels change, all toward context on the own floor, within what random drops do but at their 95th percentile (rank p 0.08). c3x is not a random drop: 98.5 % of what it drops has its own floor below chance, though that is only 14 % of such groups, chosen without regard to their label. So the own floor's token-alone share is 0.006–0.035 lower and the fixed bar's higher at 11 of 12 steps: c3x narrows the gap between the bars without moving a step label. Among groups whose floor clears chance it reads as c3 — `p10_cluster_function/status-10.md` §1.33
  - E1, energy against c3x's groups (one GPU pass per (step, passage), 1e U2's frame, each group's own-member field against 200 size-matched draws of other kept tokens). From step 4000, attention's token-specific move pulls c3x's members towards each other in L9–23, in every passage at 4000–54000 and in L9–16 at 143000, β-robust. Whether it follows membership or only nearness is not separated (its nearness control cannot tell them apart; corrected after `/challenge-pr` on #176). At 256–512 in L9–16 (and 512 in L17–23, 1000 in L1–8) attention pushes members apart while the MLP pulls them together. The MLP pulls groups together through 2000 everywhere and in L1–8 throughout, and leans towards pushing them apart in L9–16 from 8000, where attention pulls. Init carries none of it. Small: the median group's `X` is 0.03–0.05 of a cosine. E1's reading that attention "holds the groups against the rest" at L17–23, 32000–54000 did not survive E1m — `p10_cluster_function/status-10.md` §1.34
  - E1m, E1 again with each member's fellows paired to non-members of the nearest similarity to it (within 0.02), in the causal view (1e's) and the full. The pairing is not a null: a group-blind pull towards neighbours or the cloud's mean scores X +0.14 / +0.24 in planted clouds, so the labels are not read as membership. In the causal view attention's late move is more aligned with the members than with the paired non-members in L9–16 at every step from 4000 (2 pulls together, 4 leans; 4 of 6 at EPS 0.05) and at 4000 in L17–23, and away from them in L1–8 from 4000; single-token cosines and position distance agree on 13 of 14 such cells. 5 of E1's 13 "pulls together" cells do not hold in the causal view (11 of 13 in the full), and no cell has attention aligned with the members where 1e's attention descends, so E1's "holds the group against the rest" is not confirmed under it. The MLP is aligned with them at 64–2000 in L9–23 and away from them from 4000 in L9–16. Cell means 0.006–0.014; only about half the fellow relations have a pair — `p10_cluster_function/status-10.md` §1.35
  - E1p, E1m on each move less its projection on the idealised field's group-blind pulls (β 0 / 1.6 / 3.5 / 5.6 and the nearest 8; 1–2 % of the move's squared length). E1m's late alignment with the members in L9–16 does not remain (7 of its 9 alignment cells go mixed): not separable from the group-blind pulls. A lean push in L1–8 from 4000 is left but not read, because where members are each other's nearest (the real geometry) planted group-blind pulls still keep up to +0.14 after the projection. No membership effect is shown by E1, E1m or E1p. The parked pseudo-group placebo failed its planted null and was replaced (the user's call) — `p10_cluster_function/status-10.md` §1.36
  - OV1, every head's OV cut to the attractive part of its folded symmetric part (`S₊`), against random cuts of the same rank and size. At 16000 in L9–24 the stream collapses to a few groups and c3x's merge in every passage; the repulsive-only cut merges fewer than its controls. So at 16000 the OV's repulsive part keeps the stream from collapsing, c3x's groups among the rest (not shown specific to c3x). 4000–8000 lean the same way, 64–2000 is mixed, and from 32000 every cut wrecks the stream. The controls match the cut's weights, not its effect: `att` moves the stream 2–3× as far. Tier 1 — `p10_cluster_function/status-10.md` §1.37
  - OV1s, OV1's cut against its exact sign flip (`−S₊`: same eigenvectors, same size), and removing only the repulsive part (`K + S₋`) against removing only the attractive part (`K − S₊`), with every stored group's kind kept. The sign does it at fixed size: `S₊` merges the groups more than `−S₊` at 4000 L17–24 and 8000–16000 L9–24, in every readable passage, while `−S₊` merges about as much as OV1's random cuts and mostly dissolves the groups (42–50 % die at 16000). Removing only the repulsive part merges more than removing only the attractive part at 8000–32000 in L9–24 (and in 5 other windows), but `S₋` is the larger part there, so that adds no sign evidence. c3x's groups are not singled out: they merge no more than the other stored groups by the rule (one exception, 143000 L9–16, not read as a finding). `S₊` still moves the stream 2–3× as far as `−S₊`, so "sign" and "moved further" are still not separated. Tier 1 — `p10_cluster_function/status-10.md` §1.38
  - OV1d, a dose curve (`±t·S₊`, and the same with position 0's attention channel left at base) read at matched centred distance. At 8000 L17–24 `S₊` merges c3x's groups more than `−S₊` at the same distance, in 7 of 7 passages, and still does with position 0 at base: there the sign is not the distance moved and not one shift through the sink. 4000 L17–24 labels the same, but a merged share of distance alone reaches that label on its distances, so it is not read. At 16000, OV1's own window, it is not shown: scaled up, `−S₊` moves the stream as far and merges the groups too (L17–24 mixed, L9–16 a lean). Every arm, the OV removed included, sits about one stream-size from base, so the match is among far-moved arms, mostly interpolated between t = 0.5 and 1. Tier 1 — `p10_cluster_function/status-10.md` §1.39
  - The OV thread (OV1, OV1s, OV1d), closed at tier 1: the sign of the OV's attractive part matters beyond the distance it moves the stream at 8000 L17–24; not shown at 16000, OV1's own window; c3x's groups are not singled out. What removing the repulsive part does at 16000 closes unanswered — `p10_cluster_function/status-10.md` §1.40
  - F13 with A9 and F15, the strong / ordinary Rényi centres per layer (unit LN1 rows, δ = 1.07 rad), crossed with position-divided received attention and c3x membership. No cell reads anchor and ballast (ballast testable in 5 cells): strong centres are attended more at 64–128 L1–16 and 1000–8000 L17–23 and less late (L1–8 from 8000, L9–16 from 32000, L17–23 from 54000), an arc that holds at a fixed 10 % centre share; the late "less" is shared across frames and c 1.5–2 only by L1–8 from 16000. At a fixed δ in 1024 dimensions the centre count is near all-or-nothing, so F13's count and F15 read in few cells, and the ordinary rule's excess over a random order is there at init — `p10_cluster_function/status-10.md` §1.41
  - F13r: the late less-attended strong centres are rarer in the Pile (2–4× in L1–16) but are not rare tokens in effect: in L9–23 rare non-centres are attended more. The sign survives everywhere; in L1–8 frequency takes 14–24 % of the gap and all three covariates 24–51 % (a lean left), in L9–23 none — `p10_cluster_function/status-10.md` §1.42
  - Stage 3 (F13, A9, F15, F13r), closed at tier 1: H-ANCHOR/BALLAST has no cell; strong centres are attended more early and in a deep middle window and less late; token properties take part of the late "less" only in L1–8, its one robust band. Met on Stage 0's v1 dirs only (the pilot sweep dropped) — `p10_cluster_function/status-10.md` §1.43
  - LC, loss coupling, for next-token loss: no cell labels c3x's members lower than kept tokens at the same positions, so no gap opens with A0's residual; every labelled cell is the next token's. Calibrated first: no onset excludes a gap of ~20 % or more; the positive control (before a word continuation) reaches −0.41 to −0.56 trained. The members' own-token surprisal points the other way (read as LCo, the next line) — `p10_cluster_function/status-10.md` §1.44
  - LCo, the members' own-token surprisal, adjusted for the token's own Pile frequency and class: early (64–256) the gap is that frequency and class; late, the members' own tokens are less surprising beyond them in L17–24 (full at 4000, leans at 2000–16000 and 54000, 32000 mixed; −0.15 to −0.28 log) and lean so in L9–16 from 16000. By the rule an onset at 4000, whose place the gate does not calibrate; not specific to c3x (c2 too); the trained step unlabelled. A full label needs all 7 passages (the sign rule's null is 3.1 % at 6) — `p10_cluster_function/status-10.md` §1.45
  - Phase 10 closed at tier 1 (10.5, 2026-10-11), its exit condition met with 10.3 (F14) dropped by the unit budget. On one page: the inherited headline numbers were the instrument's; the cluster object is weak and late; parked is a window; anchor and ballast have no cell; no membership effect is shown; the one large effect, the OV cut's collapse, is global; next-token loss has no gap. Every Parked item is carried or dropped — `p10_cluster_function/status-10.md` "The phase on one page (10.5, closed 2026-10-11)", `p10_cluster_function/handoff-10.md` "At close (10.5)"
- **Superseded / wrong:**
  - Row A0's "~94 % causal mask, with a learned residual from ~2000–4000 that persists": from step 4000 both the flip and the residual are position 0 and one massive token per prompt in the unclustered population — `p10_cluster_function/status-10.md` §1.17
  - F0's reading as a test of the parking account: a density cluster's earliest member is not the paper's strong Rényi centre; F13 is the real row — `p10_cluster_function/lit-10.md` §11.4, `p10_cluster_function/status-10.md` §5.1
  - The Rényi packing law "as a function of `n`": the law is in β and dimension, not `n` — `p10_cluster_function/lit-10.md` §5, `docs/AXES.md` §7
  - §3.53's "no gradient-flow structure": Lemma 5.3 makes the causal dynamics a sequential gradient flow — §3.52.5
  - `handoff-10.md` §0.4's "Stages 1–5 re-run on all 20 prompts for free", which contradicted registering on prompts chosen blind: the 12 are held out on 410m — `p10_cluster_function/handoff-10.md` §0.4, `docs/PHASE_REVIEW.md` "Decisions"
  - §5's order: replaced by §5.1 after the papers were read (F13 first) — `p10_cluster_function/status-10.md` §5.1
  - `handoff-10.md` §1.1's reading that neighbourhoods go "lexical → contextual": on Stage 0's v1 runs they go from repeats to repeats plus embedding-similar tokens — `p10_cluster_function/status-10.md` §1.6
- **Registry:** none, because the phase is pre-design and deliberately unregistered (`claims/EXPERIMENTS.md`). F14 is named as the one to register (`handoff-10.md` "Standing constraints"). The 12 new v2 prompts are held out on 410m as a confirmation set, only partly blind (`CLAIM-C` ran them on 1.4b and gpt2-large); whether F14 is scored on them, on all 20, and in what order is undecided and the user's (`docs/PHASE_REVIEW.md` "Open" 1–4). At close F14 goes to the first-registration decision, with A5 and `P-I7` (`docs/ROADMAP.md` §10, item 7)
- **Depends on:** 1@30c0d54cc5, 1e@02fc532205, 5c@574eba0e4a, 7d@14927fe3d6, 7e@0c1071db50, 8@8cc3fb223c, 9@e70efd632b
- **Feeds:** 9, 1e
- **Open threads:** at close each names its home; the full list, Parked items included, is `p10_cluster_function/handoff-10.md` "At close (10.5)"
  - F5, the four-signature concordance (H-PARK against H-CAT), never ran; dropped at close with the J-lens rows F2–F10 (`docs/ROADMAP.md` §4) — `p10_cluster_function/status-10.md` §4
  - Why a token far from every predecessor is attended less late is open (rarity takes part of it in L1–8 only); dropped at close (anchor/ballast has no cell, so no decision waits on it; the joins are free on the stored centre records). `⟨Qx, Ky⟩` per head is carried to Track B (B2) — `p10_cluster_function/status-10.md` §1.43
  - `CLAIM-C`'s two HDBSCAN metrics against the reproducibility floor (the only item bearing on a registered prediction): carried to `CLAIM-C`'s deferred calibration (`docs/ROADMAP.md` §5); **dropped 2026-11-01 with the claim** (calibrated, refused by design, withdrawn by the user) — `p1_mstate_tracking/status-1.md` "`CLAIM-C` closed"
  - No norm-matched random twin per checkpoint, so F12's density confound is controlled for tokens and positions only: carried to C1 as a stated limit — `p10_cluster_function/status-10.md` §1.18
  - Context or a per-token feature at 512: R7 says not only per-token; `alone` at its own offset and a word-level shuffle are carried to C1, needed only if C1 quotes R7's shares — `p10_cluster_function/status-10.md` §1.23
  - Which set leads: decided, c3x (Blocked 27 (a)). Whether a well of `φ_β` is a better cluster went to 1e, which found one well at the measured β — `p10_cluster_function/status-10.md` §1.25, `p1e_energy_field/status-1e.md` "U1, the field at the tokens"
  - The pilot's "50–55" `max_alive` at layer 0, and what sets `repeated_tokens`' deep-layer clusters (re-ask on float64): carried to C1 as the Blog 1 carrying-capacity retest — `p10_cluster_function/status-10.md` §1.8, `p1d_cluster_ensemble/status-1d.md` "Matched k on `repeated_tokens`, and the float32 defect"
  - Whether 410m is spent on the induction axis for a registration that joins 7d's sweep: carried to the rung decision (`docs/ROADMAP.md` §10, item 7) — `docs/PHASE_REVIEW.md` "Parked"
  - Position is a confound in every row, with three separate corrections and none shared in `core/`: carried to B0, the nudge harness — `p10_cluster_function/handoff-10.md` "Standing constraints on all of it"
  - HDBSCAN's tie order: answered by the re-read for c2a–c3x, the definition's columns, which are built on 1d's tie-free level-set tree; c0 (the old partition) and the ladder's c1 / c1c steps still carry it — `p1d_cluster_ensemble/status-1d.md` "Admission", `p10_cluster_function/design-10.md`
  - The older `p10_*` readers' default glob mixes sweeps: dropped (they are not re-run; Stage 0's index and `core/holdout.py` are the fix if one is) — `p10_cluster_function/handoff-10.md` "Parked"
  - Everything in Stages 1–5 again on all 20 prompts once registrations are frozen: dropped 2026-11-01 when Stage 0's 380 run directories were deleted (the user's, cluster-identity work done; the 12 v2 prompts' 410m runs went with them; `data/p10`'s derived records stay) — `p1_mstate_tracking/status-1.md` "`CLAIM-C` closed"
- **After Phase 10:**
  - Rebuild a cluster ensemble (1d's intent), carried to C1 with 1d's write-up: drift measured 2026-09-25. Tuning HDBSCAN makes it move less often, not less far. The consensus is stable, but its stable families pick coarse k or group identical strings, so the ensemble waits on 1d's scale design (free on the 7 v1 prompts' 2026-08-31/09-01 runs, which remain; Stage 0's were deleted 2026-11-01). Matched k done: the drift is float32 distances, upstream of every method, and k-means at fine k is seed-dependent — `p1d_cluster_ensemble/status-1d.md` "Float-noise drift", "Matched k on `repeated_tokens`, and the float32 defect"
  - F14, the strong-centre count against Lemma C.1, if it registers on a reserved rung (forward pass: Stage 0's 380 run directories were deleted 2026-11-01, the user's; re-extraction ≈ 21 h CPU, 380 × ~200 s, and HDBSCAN labels would not reproduce byte for byte)
- **Reviewed:** 2026-12-03 · body `887e48a327`
<!-- /phase-card -->

## The phase on one page (10.5, closed 2026-10-11)

Tier 1 throughout: nothing registered, nothing adjudicated. `pythia-410m`, 18 distinct
checkpoints, the 7 v1 passages through Stage 0's index unless a row says otherwise; the 12 v2
passages held out and never read on 410m. Numbers live in the section each line points to.

**What it asked.** Is a metastable cluster a parking lot where particles are held cheaply ("trash
collection", H-PARK), a category with a functional and causal role (H-CAT), or one attended
anchor with ignored ballast (H-ANCHOR/BALLAST, the paper's strong Rényi centre)? And can the
drive that forms clusters be used as an instrument? (`notes-10.md` §0, `questions-10.md` §0.)

**What it established.**

| # | finding | where |
|---|---|---|
| 1 | **Inherited headline numbers were the instrument's.** The attention flip toward unclustered tokens is the causal mask at init and, trained, position 0 plus one massive token per prompt, on 410m and on `gpt2-large`; the ~50-cluster carrying capacity is mostly a repeated-token count at layer 0; HDBSCAN's run-to-run floor was float32 distances; `pair_agreement` wrote zeros | §1.1, §1.17, §1.19, §1.8, §3, §2 |
| 2 | **The cluster object is weak and late.** On 1d's working definition (level-set groups that move; c3x leads after R8x), 89 % of the trained step's lineages start after 2000 and none before 256; 56–67 % of groups survive each boundary from 4000 to 54000, with changed members. No headline moved between c3 and c3x | §1.14, §1.20, §1.25–§1.33 |
| 3 | **What groups is class early, then what the embedding already groups.** At 512 the network computes a class grouping beyond own-embedding similarity; trained, the token embedding has moved under the groups (the frame, not the members). From 512 a group's dependence on context depends on the bar: mixed on its own floor, context on a fixed one | §1.10, §1.15, §1.21–§1.23 |
| 4 | **"Parked, not pinned" is a window, not a state.** Against a matched control, members are less dense than the same tokens at init at 32–256, as dense at 512–1000, denser from 2000; transport and density read parked together at 64–256 only | §1.16, §1.18, §1.27, §1.28 |
| 5 | **Anchor and ballast: no cell.** Strong Rényi centres are attended more at 64–128 (L1–16) and 1000–8000 (L17–23), less late; the late "less" is not rarity (token properties take part of it in L1–8 only) | §1.41–§1.43 |
| 6 | **No membership effect.** Attention's late pull on c3x's members is not separable from pulls that ignore the group (E1 → E1m → E1p); the effects are small (median `|X|` 0.03–0.05 of a cosine) | §1.34–§1.36 |
| 7 | **The one large effect is global.** Cutting every head's OV to its attractive part collapses the stream at 16000 (2.5–3.4 groups per layer); the sign matters beyond the distance moved at 8000 L17–24, is not shown at 16000, and c3x's groups are never singled out | §1.37–§1.40 |
| 8 | **Loss.** For next-token loss, no gap between members and kept tokens at the same positions, so no onset (no onset excludes a gap of ~20 % or more). The members' own tokens are less surprising than their frequency and class predict, late in L17–24 from 4000; c2's groups too, so not c3x's | §1.44, §1.45 |

**The reading.** On the training axis the strong signal is global: a stream that resists
collapse, carried in part by the OV's repulsive part. Everything asked of particular clusters
came out small, carried by position, token frequency or step 0, and no instrument singled out
c3x's groups.

**The hypotheses at close.**

| hypothesis | at close | pointer |
|---|---|---|
| H-PARK | not confirmed: one window (64–256), and the flip that motivated it was the instrument's | #1, #4 |
| H-CAT | not refuted, not tested as posed: F5 needs the J-lens (F2–F4), never run and dropped (`docs/ROADMAP.md` §4); the functional column has #8, the causal one OV1, which is global | #7, #8 |
| H-ANCHOR/BALLAST | no cell | #5 |
| `questions-10.md` §4, "is a clustered token a low-surprisal token?" | **two answers, the user's to pick:** next-token loss, no (§1.44); the token's own surprisal, late cells in L17–24, not specific to c3x (§1.45) | #8 |
| the drive as an instrument (Stage 7) | not tested; carried to Phase 9, revisited after B4 | `docs/ROADMAP.md` §4 |
| H-THERMOSTAT, H-WARP (Stage 4) | not tested here; carried to Track A (A1, A2) | `docs/ROADMAP.md` §4 |

**1d and 1e as they bear on it.** 1d supplied the cluster every re-read row reads (level-set
groups that move; `p1d_cluster_ensemble/status-1d.md` "Blocked 22 decided"), the float64
distances behind #1, and the backdrop: at the theory's fixed scales the trained clouds show no
large structure beyond re-initialised weights' (one plateau in 1,680 clouds; weak evidence,
`p1d_cluster_ensemble/status-1d.md` "The trained reading"). 1e: at the measured β the field has
one well in every trained band (one exception, the early layers at step 128), and attention's token-specific move descends its heads' kernels
at 128–2000 and ascends only as a sum over heads from 4000 (`p1e_energy_field/status-1e.md` "U1, the
field at the tokens", "U2's per-head arm"); E1–E1p (#6) read c3x's groups in 1e's frame.

**Exit condition** (`docs/ROADMAP.md` §4): (i) the OV thread is closed (§1.40); (ii) F13 with
the anchor/ballast cross ran (§1.43); (iii) loss coupling has a number (§1.44, §1.45); (iv) this
section. 10.3 (F14) did not run: 10.2 took three units and 10.4 two, so by §4's rule the last of
10.3 / 10.4 drops; F14 goes to the first-registration decision (`docs/ROADMAP.md` §10.3, §10.7)
with both of its paths: register on a reserved rung, or run exploratory on 410m (free, stored
activations). Whether you meant 10.3 dropped or only after the close is yours (Blocked 40).
Every Parked item's fate: `p10_cluster_function/handoff-10.md` "At close (10.5)". The card's open
threads each name their home.

---

**Registered predictions:** none, and none yet can be. `claims/registry.json` is
untouched and `claims/EXPERIMENTS.md` lists this phase as *pre-design and
deliberately unregistered*. **Nothing below may be quoted as an adjudication.**

**Last verified:** 2026-09-20.
**Overall:** **four rows of `notes-10.md` §8's ladder have RUN on real
checkpoints** — F0, F1, F11-A0 and F12 — plus a producer that unblocked them
and a measurement that was not on the ladder and matters more than two of the
rows. All tier 1, exploratory. Two headline rows were **replicated on a second
sweep with an independently-derived partition** and both hold.

Read `notes-10.md` for what the phase is for, `math-10.md` for the derivations
these rows test, `attention-10.md` for row A0's audit, **`handoff-10.md` for the
cluster-function thread's ordered plan and `questions-10.md` for its
hypotheses**, and `PROJECT.md` §3.51 for the cross-cutting findings (three of which are about the project's
instruments rather than about clusters).

> **2026-09-20, a scoped thread opened out of this one: `handoff-10.md`, and
> its first action is COMPUTE — Stage 0, taking the Phase-1 battery from 8
> prompts to 20.** Eight prompts is the power ceiling under which every e-value
> in this phase sits; the 12 unused v2 prompts were already chosen blind under a
> committed rule, so running them retires no selection risk that has not already
> been retired.**
> The cluster-function question — what clusters are made of, what they do, and
> whether the drive that forms them is usable as an instrument — has its own
> ordered plan in **`handoff-10.md`** and its hypotheses in
> **`questions-10.md`**. It starts at Stage 0, *what is actually in a cluster*,
> and **that stage found a fourth casualty of the HDBSCAN outage §2 records**:
> `pair_agreement` — the project's only semantic instrument — wrote a
> well-formed record of zeros into all 152 WDS directories rather than failing.
> The pilot sweep's copy is populated in 6 066 of 6 075 layer-records and had
> never been reported. First read in `handoff-10.md` §1.1.

> **2026-09-20, later the same day: five papers were READ as primary text**
> (`lit-10.md` §11–§15) — `2411.04990`, `2501.10573`, `2605.12765`,
> `2505.16831`, `2601.02932`. **No number below changes. One interpretation
> does, and it is F0's.** The paper's cluster nucleus is a token separated by
> more than `δ` from *every preceding token* — a geometric acceptance rule on
> positions and distances, with no partition in it — not the earliest member of
> a density cluster. **F0 therefore measured a proxy, and its failure is not
> evidence against the parking account** (`lit-10.md` §11.4). The real row is
> **F13** and it is free. §4 and §5 below are updated accordingly.

**Decision taken 2026-09-20 (user):** F0 runs **exploratory first**, which caps
it at tier 1 — the answer was seen before any wording was frozen. If it is ever
to be the project's first adjudication it needs a fresh axis: 70m, or the
battery prompts that have never been through Phase 1.

**Corrected 2026-09-20: it is 12, not 13** — `core/prompts.py`'s v2 battery is
21 prompts, Phase 1's sweep used 8, and the thirteenth (`short_heterogeneous`,
115 characters) is almost certainly too short to cluster. **Running those 12 is
now the first action of the cluster-function thread** — `handoff-10.md` Stage 0,
which carries the measured storage budget and the four checks. Because they were
chosen blind under a rule committed ahead of the text (`PROJECT.md` §3.42),
running them is not a new selection decision, and **the enlarged battery can
carry a registered prediction where the current one cannot.**

---

## 0. The instruments, and where they live

| what | where | tier |
|---|---|---|
| the holdout guard | `core/holdout.py` — `refuse_held_out`, `add_holdout_args`; every `tools/run/p10_*.py` calls it, and `tests/test_holdout.py` fails any that does not | pure |
| statistics + content-free baselines | `core/parking.py` | pure |
| the arbitrary-dependence e-merger | `core/evalues.py` — `average`, `average_p`, `max_attainable_average_E` | pure |
| tie-tolerant p, restricted null | `core/nulls.py` — `p_from_null_tolerant`, `label_permutation_null_within` | pure |
| the HDBSCAN backfill | `tools/run/backfill_hdbscan.py` | deps |
| row A0 | `tools/run/p10_attention_baseline.py` | — |
| F0 | `tools/run/p10_anchor.py` | — |
| Stage 1 steps 1, 2, co-membership | `tools/run/p10_ext_sem_threshold.py`, `tools/run/p10_token_composition.py`, `tools/run/p10_comembership.py` (read only `stage0_index.json`) | — |
| F1 | `tools/run/transport.py` | — |
| F12 | `tools/run/p10_partition_function.py` | — |
| the reproducibility floor | `tools/run/p10_partition_stability.py` | — |

**Records** under `data/analysis/`, every one at **2 000 permutations** with
`max_attainable_E` **22.37** and `design_can_reject` on its face:
`p10_row_a0.json` (3 646 units), `p10_row_a0_pilot.json` (5 593),
`p10_f0_anchor.json` (3 800), `p10_f0_anchor_pilot.json` (5 835),
`p10_f1_transport.json` (3 648), `p10_f12_z.json` (11 400), and
`p10_partition_stability.json` (2 600 — a floor, **no p-value by design**).

**How to re-run anything here.** From the worktree. Every `tools/run/*.py`
derives `sys.path` from `METS_REPO`, which since 2026-09-24 defaults to the
runner's own checkout (it used to default to the main tree; `docs/PHASE_REVIEW.md`
Parked 2). `METS_DATA` still has to point at the main tree's `data/`:

```bash
METS_REPO=$PWD METS_DATA=/run/media/system/WDS_500/Mets/data \
  /run/media/system/WDS_500/miniforge3/envs/mets/bin/python tools/run/<runner>.py
```

**The conda `mets` env, not `.venv`,** for anything touching HDBSCAN — §2.

**The holdout guard (2026-09-24).** Readers (the four `p10_*` and F1's
`transport.py`) refuse held-out inputs by default. `--v1-only` drops per-prompt ones
and `--allow-holdout` reads them; both are recorded under `"holdout"` in the output
record. It holds out: a run dir for one of the 12 keys (any model; by
`manifest.json` `prompt_key`, else by name), any file named for one, and three
**pooled** kinds that `--v1-only` refuses rather than drops, because they hold v1
values too: a file beside such a run dir (`pair_agreement.json`),
`claim_c_real_run.json`, and `stage0_logs/*.out|*.log`. P-I1's `behavioural.py` refuses
the 12 outright. The other runners over `data/phase12` are exempt, each for a reason
listed in `tests/test_holdout.py`. Dry run on `data/phase12` at 12:40, chunk 2 mid-step512,
reading names and manifest `prompt_key` only: 632 `pythia-410m-*` dirs, 193 held
out, 439 kept. Of the 8 `2026-09-19_*` `CLAIM-C` dirs, the four v2 ones (21 run dirs
each, 48 held out in total) are flagged, and so is each one's `pair_agreement.json`; the four
v1-only ones (9 each) are not. **The records above predate the guard and Stage 0.**
Re-running a reader on the default `--pattern pythia-410m-*` now also globs Stage 0's
v1 dirs beside the Phase 1 sweep (handoff Parked).

---

## 1. What is answered

### 1.1 Row A0 — **the attention flip is ~94 % causal mask**

*Re-read 2026-10-05 (§1.17): the step-0 reading stands; from step 4000 the flip and the residual
below are position 0 and one massive token per prompt in the unclustered population. Out of the
means, the raw gap reverses from 16000 and the residual goes. On `gpt2-large` (§1.19, R5c) the
flip does not survive the sink either, and its random arm already has it in full.*

152 directories, **3 646 layer-units**. `math-10.md` §1's content-free baseline
divided out per layer, with the partition/attention pairing matching
`noise_importance_proxy` exactly (a test plants a signature in one attention
index and checks it lands on the right partition layer).

| | unclustered | clustered | gap |
|---|---|---|---|
| raw, as this project reports it | 1.417× | 0.825× | 0.592 |
| causal-mask-corrected | 1.034× | 0.998× | **0.036** |

**6.2 % of the gap survives**, and the sweep mean hides the finding:

| step | raw gap | corrected gap | position bias |
|---|---|---|---|
| 0–16 | 0.26–0.39 | **0.003–0.004** | 0.061–0.088 |
| 32–512 | 0.10–0.36 | −0.006 to −0.164 | 0.038–0.083 |
| 4000 | 0.949 | **0.245** | 0.035 |
| 143000 | 1.689 | **0.172** | 0.013 |

**Entirely mask at initialisation** — corrected gap 0.004 against a raw 0.26,
exactly as derived. A residual appears at **step ~2000–4000** and persists,
while the position-bias confound *falls* with training. The learned effect is
real in the means and about a sixth the size the uncorrected number implies.

**Verified against an independent reimplementation** written from the closed
form on one layer of `step143000_wiki_paragraph`: raw 1.6685 / 0.4490,
corrected 1.0925 / 0.9238 — exact to four decimals against the runner.

**What may NOT be said.** The 5c number was measured on `gpt2-large` and
ALBERT; this re-measures the same statistic on the 410m sweep rather than
refuting it. And **no arm here is a norm-matched random twin** — step 0 is an
untrained checkpoint, the right baseline for a developmental read but a weaker
control than the `-random` arms, because it shares the initialisation scheme
rather than being matched to a trained model's norms.

### 1.2 F0, the anchor test — **nuclei are LATE, and it is not the confound**

`2411.04990`'s mechanism says early tokens are the nuclei of cluster formation.
Direction fixed in code, before the sweep was read: **"less"**.

- observed **0.3164** against an ordinary-permutation null mean of **0.2077**
- median p **1.00**, fraction below 0.05 **0.18 %**, merged E **0.536**
- the design *could* have rejected at 2 000 draws and did not

**The first version was confounded, and the fix is the result's main
methodological content.** The ordinary permutation is free to move whole
clusters between the early and late halves of a sequence. The sweep has
clustered tokens sitting later than unclustered ones (`position_bias` +0.051),
so a late clustered population produces late cluster minima with nothing said
about nucleation. `label_permutation_null_within` holds the clustered/noise
split **fixed** and shuffles only which clustered token carries which id.

**Both nulls agree.** The restricted null's mean moves only 0.2077 → **0.2311**
against an observed 0.3164, median p 0.9995, E 0.556. The confound accounts for
about a fifth of the gap and the effect survives it.

**AMENDMENT 2026-09-20 — what this row does and does not bear on.** Both
numbers stand; both nulls stand; the confound analysis stands and is still this
row's main methodological content. What does not stand is the inference from
here to the parking account. `2411.04990` §5.1 defines a *strong Rényi centre*
as a token `δ`-separated from **every** preceding token, `δ = cβ^{−1/2}`, and
its Lemma 5.1 remark claims only that the accepted indices `s_j` *"are mostly
small"* and that the early ones among them are near-stationary. **A density
cluster's earliest member is a different object**: it need not be separated
from anything, and a strong centre need not be in any cluster. §6's line "F0 is
not an adjudication of the parking account" was written for a weaker reason and
is true for a stronger one.

### 1.3 F1, transport — **the identity coupling IS optimal, and parking is a window**

3 648 layer boundaries.

**`swap_absorbed_fraction` is 0 to machine precision in 3 630 of 3 648** (mean
5.2e-05, largest 7.0e-02). Displacement across a layer is genuinely motion of
the measure, not tokens changing places, so **every per-layer displacement
number this project has recorded — all identity-coupling — IS the true `W_2`**
rather than the upper bound it was known to be. A validation of a whole class
of existing numbers, with no forward pass.

**`swap_fraction` (0.023 → 0.041, rising with training) is NOT motion.** At
layer 0 a Pythia hidden state is the token embedding alone, so repeated tokens
have identical vectors and swapping their assignments is an exact tie in cost.
Quoting it as transport means quoting repeated tokens. A test fixture pins
this, and pins that the tie argument needs a *small perturbation* — under a
random target the optimal matching genuinely beats identity.

**Straightness falls with training**, 0.151 → **0.122**: net displacement is a
sixth of arc length, and the mature model wanders more per unit of progress.

**The kinematic signature of §3.1 exists and is a window:**

| step | clustered − noise step | median p | merged E |
|---|---|---|---|
| 0–16 | +0.02 to +0.03 | 0.15–0.17 | 5.2–6.9 |
| **32–512** | **−0.29 to −0.49** | **0.0005 (floor)** | **12.9–17.6** |
| 16000–32000 | −0.13 to −0.15 | 0.024–0.039 | 8.7–8.8 |
| 143000 | −0.01 | 0.092 | 7.3 |

### 1.4 F12 — **`math-10.md` §2 confirmed, β-independently; the raw sign is a trap**

11 400 units, three betas.

| | β = 1 | β = 2 | β = 4 |
|---|---|---|---|
| raw `log Z` variance explained by `log(i+1)` | **0.995** | 0.979 | 0.893 |
| percentile of position 0 in **raw** `Z` | **0.0014** | 0.0014 | 0.0014 |
| percentile of position 0 in **corrected** `Z` | **0.9986** | 0.9986 | 0.9986 |

The raw partition function is **99.5 % position** at β = 1. The sink is the
**minimum** of raw `Z` and the **maximum** of corrected `Z`, identical to four
decimals across the grid — so `docs/AXES.md` §4's factor-of-8 convention
question **does not touch this result**. `math-1.md` §1A.6's "high-`Z` = sink"
is right about the corrected quantity and inverted about the raw one.

`position_r2_corrected` of 0.32 is the **known** unit-diagonal residual —
sphere-projected states give `Z_i = e^β + i e^{βγ}`, affine in `i` rather than
proportional to `(i+1)` — not unexplained structure. Both forms are test
fixtures.

**The raw clustered-minus-noise sign is mostly definitional.** It is +0.364
standardised (median p at the floor, 79 % of units below 0.05, E 14.60), which
on the metric reading is *pinned*. But HDBSCAN clusters by density and
`Z_i/(i+1)` IS a density, so a clustered token has high `Z` because that is what
put it in a cluster — and **the effect is +0.465 at step 0, under random
weights, before any training**, with 86 % of units below 0.05.

**Against the step-0 baseline:**

| step | clustered − noise | vs baseline |
|---|---|---|
| 0 (random init) | +0.465 | — |
| **32–64** | **−0.12 to −0.14** | **−0.59 to −0.61** |
| 256–512 | +0.12 to +0.22 | −0.25 to −0.35 |
| 1000–4000 *(rows added 2026-09-25, §1.13)* | +0.34 to +0.37 | −0.09 to −0.13 |
| 8000 | +0.469 | +0.004 |
| 16000–54000 | +0.57 to +0.64 | +0.11 to +0.17 |
| 143000 | +0.676 | +0.21 |

### 1.5 F1 + F12 together — **parked, not pinned, and a window**

At **steps 32–64** clustered particles **move less (F1) AND sit below the
untrained baseline in corrected `Z` (F12)**. Low `Z` on §1A.6's reading means
the metric makes them *cheap* to move — and they do not move.

> **That is the PARKED signature, not the pinned one.** It is a phase the model
> passes through rather than a property of the trained model: by step143000 the
> kinematic difference is −0.01 and the metric difference +0.21 over baseline.

`attention-10.md` §5 named this as the distinction displacement alone cannot
make. It took both rows.

**Where the window ends (2026-09-25, §1.13).** The negative raw sign is 32–64
only. Below-baseline `Z` lasts to 4000 on WDS (back at baseline by 8000) and,
not monotonically, to 11 000 on the pilot; F1's strong difference ends at 512.
Which of these bounds "the window" is not decided here.

**Held as a hazard, not a result.** The density confound is argued from the
step-0 value, not proved — the proper control is a norm-matched random twin per
checkpoint, which the sweep does not carry. And the whole reading rests on
§1A.6's **interpretation** of `Z` as a metric, not on a causal measurement.
**`notes-10.md` §3.1's functional and causal columns are untouched and F5 is
still what discriminates.**

### 1.6 Stage 1 step 1, the `ext_sem_threshold` sweep — **mostly repeats; the rest become embedding-similar**

Tier 1, descriptive, no null. Reader `tools/run/p10_ext_sem_threshold.py
--v1-only`, record `data/analysis/p10_s1_ext_sem_threshold.json`. **Input:**
Stage 0 through `stage0_index.json` (pin `64a4087`, battery `06790b90dcfe`),
8 v1 prompts × 17 steps = 136 runs (16000 and 54000 were not yet indexed;
chunk 2 was running), inputs sha256 `61127896b17d`. Every run reproduced its
stored `n_ext_semantic` at 0.5 exactly, per layer. **Re-run at 152/152 on
2026-09-24** (inputs `c558b210c08f`, the same set as §1.7's re-run): all 2036
summary numbers of the 136-run record are unchanged, 236 are new (steps 16000
and 54000), and the verdicts are the same (frozen dead, self mixed). The table
below has no row for either new step, so it stands.

Means over 8 prompts × 25 layers. "Repeat": the pair is two copies of one token.
Non-repeat columns use the **frozen** frame (layer 0 of step 143000), against
the non-repeat pairs of the same prompt. Base rate of cos > 0.2 in that frame: 0.145.

| step | repeat share | `ext_semantic_fraction` @0.5 (self) | non-repeat: cos > 0.2 | non-repeat: mean percentile | same-cluster among repeats |
|---|---|---|---|---|---|
| 0 | 0.875 | 0.875 | 0.010 | 0.37 | 0.700 |
| 64 | 0.914 | 0.914 | 0.079 | 0.44 | 0.704 |
| 512 | 0.839 | 0.839 | 0.311 | 0.69 | 0.743 |
| 2000 | 0.769 | 0.769 | 0.425 | 0.79 | 0.722 |
| 8000 | 0.733 | 0.747 | 0.477 | 0.80 | 0.703 |
| 143000 | 0.696 | 0.735 | 0.483 | 0.78 | 0.697 |

- **The stored statistic is mostly a repeat count.** Pythia adds no position
  embedding before layer 0, so repeats have cosine exactly 1 in every frame.
  In the self frame, no non-repeat mutual pair passes 0.5 before step 4000,
  so through step 2000 `ext_semantic_fraction` @0.5 *equals* the repeat share.
  After that the cut starts to act: at step 143000 the 0.1 and 0.5 cuts
  differ by 0.15 and self vs frozen by up to 0.03 in between.
- **The repeat share falls 0.875 → 0.696**, mostly between steps 64 and 4000,
  after a rise to 0.914 at step 64. The same-cluster rate among repeats is flat.
- **The non-repeat pairs that replace them become embedding-similar.** Take
  the trained model's layer-0 embedding as the reference. At init, the
  non-repeat mutual pairs sit *below* the typical pair (percentile 0.37). From
  step ~1000 they sit near the 80th percentile, and half have cos > 0.2 against
  a 0.145 base rate. The rise is steps 64–2000. **§1.1's "lexical →
  contextual" is backwards on this measure:** neighbourhoods go from "same
  token" to "same token or a token the trained embedding calls similar".
  Whether that similarity is semantic is step 2's question.
- **The pre-stated verdicts.** Self is "mixed" because of the 0.1 cut, below
  the non-repeat range. Frozen is "dead" because of the all-pairs median cut,
  which sits in the continuous part. Both are in the record. Neither answers
  §1.3's scale question, which the split above answers. The all-pairs quantile
  and rank columns land in the cosine-1 pile when a prompt repeats a lot, so
  the non-repeat block replaces them (`LESSONS.md` lesson 6).
- **Caveats.** No null. Layer 0 is 1 of the 25 layers averaged, and there the
  mutual-NN graph comes from the frame's own Gram. The stored-count gate at 0.5
  could not have failed on the cosines, since none sit near 0.5; it checks the
  tags only (the tokens-vs-pairs check is separate). Re-run when Stage 0
  completes (152 v1 runs). The pilot sweep (§1.1's source): §1.11, which
  agrees to ≤ 0.002 at every shared step.

### 1.7 Stage 1 step 2, the token-composition table — **copy count dominates at init and in shallow layers; among unique tokens rank does nothing**

*Re-read on 1d's working definition (unique tokens): §1.15.*

Tier 1, descriptive, no null. Reader `tools/run/p10_token_composition.py
--v1-only`, record `data/analysis/p10_s1_token_composition.json` (full cells:
feature × level × copies, per layer per step, pooled and prompt-balanced).
**Input:** Stage 0 through `stage0_index.json` (pin `64a4087`, battery
`06790b90dcfe`), 149 v1 runs: 8 prompts × 19 steps less 3 at step 54000
(chunk 2 running). Inputs sha256 `564020cf46e1`, tokenizer.json `c24618a1b3e6`,
native labels only. **Re-run at 152/152 on 2026-09-24** (inputs `c558b210c08f`,
with §1.8's columns): the tables below show no step-54000 row, so they are
unchanged, and so are the verdict counts.

"Clustered" = HDBSCAN label ≠ −1. Rates are per prompt per layer, then averaged.
Copies: *unique* (one copy in the prompt), *first* (first of several), *repeat*
(has an earlier copy; §1.3's column). Rank = token id = BPE merge index + 245, a
frequency proxy.

| step | noise rate | unique | 2 copies | 3–5 copies | 6–20 copies | unique, rank < 1k | unique, rank ≥ 20k | unique word_start | unique punct |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 0.389 | 0.179 | 0.381 | **1.000** | 0.945 | 0.171 | 0.209 | 0.196 | 0.237 |
| 64 | 0.416 | 0.117 | 0.298 | 0.999 | 0.953 | 0.157 | 0.102 | 0.145 | 0.108 |
| 512 | 0.340 | 0.250 | 0.416 | 0.955 | 0.975 | 0.270 | 0.276 | 0.268 | 0.289 |
| 2000 | 0.355 | 0.277 | 0.489 | 0.900 | 0.882 | 0.242 | 0.310 | 0.321 | 0.290 |
| 8000 | 0.392 | 0.258 | 0.472 | 0.861 | 0.820 | 0.243 | 0.262 | 0.288 | 0.233 |
| 143000 | 0.397 | 0.257 | 0.456 | 0.801 | 0.782 | 0.238 | 0.271 | 0.291 | **0.146** |

(2 copies: the first copy; the later one is within 0.03. 3–5 and 6–20: later copies.)

| step | pre-stated, non-repeat: freq / class contrast | post hoc, unique only: freq / class |
|---|---|---|
| 0 | +0.132 / +0.059 | −0.015 / +0.078 |
| 64 | +0.222 / +0.035 | +0.076 / −0.022 |
| 512 | +0.172 / +0.161 | +0.031 / +0.060 |
| 2000 | +0.088 / +0.095 | −0.037 / +0.007 |
| 8000 | +0.113 / +0.133 | +0.015 / −0.027 |
| 143000 | +0.089 / +0.108 | +0.000 / −0.130 |

By layer (pooled over prompts; added after `/challenge-pr` on #90). Later copies
of 3–5-copy tokens / first copy of a 2-copy token / unique; then the unique-only
contrasts, freq / class:

| step | L0 | L12 | L24 | unique contrasts L0 · L12 · L24 |
|---|---|---|---|---|
| 0 | 1.00 / 0.87 / 0.43 | 1.00 / 0.33 / 0.17 | 1.00 / 0.33 / 0.19 | +0.01/−0.20 · −0.03/+0.09 · −0.02/+0.32 |
| 512 | 1.00 / 0.85 / 0.43 | 0.97 / 0.45 / 0.34 | 0.91 / 0.38 / 0.33 | |
| 2000 | 1.00 / 0.74 / 0.38 | 0.92 / 0.44 / 0.30 | 0.84 / 0.48 / 0.41 | |
| 143000 | 1.00 / 0.74 / 0.34 | 0.80 / 0.45 / 0.26 | **0.70 / 0.48 / 0.44** | +0.03/−0.29 · +0.01/−0.16 · −0.05/−0.05 |

- **Clustered vs noise is mostly copy count at init and in shallow layers.**
  HDBSCAN runs at `min_cluster_size=2` (`p1_mstate_tracking/clustering.py`),
  and copies of one token coincide at layer 0. At step 0 every token with 3–5
  copies is clustered at every layer. Training erodes the copy groups in depth:
  at layer 24 of step 143000 it is 0.70 against 0.44 for unique tokens, and a
  2-copy token is only 0.04 above unique. In the deep layers of the trained
  model, copy count is a moderate effect, not the whole story. The whole-prompt
  noise rate barely moves (0.34–0.42).
- **The pre-stated trash-collection criterion reads "consistent" at 11 of 18
  distinct checkpoints (step 0 = step 1, §3.51.3), but twins carry it.** Its
  non-repeat set keeps first copies, which have cosine-1 twins later in the
  prompt, and high-frequency tokens recur more. Among **unique** tokens the
  verdict is "unclear" at all 18.
- **Among unique tokens, rank does not predict clustering.** The frequency
  contrast is within ±0.08 at every step (0.000 at step 143000) and within
  ±0.05 at L0, L12 and L24. Rank < 1k is the *least* clustered unique bin from
  step 2000 on. This is the solid result.
- **Class does predict, weakly and against trash collection.** Unique
  punctuation is less clustered than word starts late in training (0.146 vs
  0.291 at step 143000), and the class contrast is negative at every layer
  shown there. At step 0 its sign flips with depth (−0.20 at L0, +0.32 at L24).
  The verdict reads "unclear" because the two contrasts disagree, not because
  nothing predicts. Thin: 28 unique punctuation and 3 unique whitespace tokens
  across the 8 prompts. Unique numerals climb to 0.55, the highest class (30
  tokens, 4 prompts).
- **What this does to the semantic question.** It narrows it. The clustered
  unique tokens are the residual to explain, but part of it is there at random
  init (the "unique" column at step 0), so the quantity is trained minus step 0,
  not the trained rate. The next step asks what they cluster *with* (their
  co-members' copies, classes, positions), against step 0 as the baseline. That
  is a new reader, not this table. How much of the copy effect is the
  instrument's: §1.8 (at step 0 layer 0 all of it is).
- **Caveats.** No null. The first two tables average layers.
  The HDBSCAN floor (§3, ARI p5 0.347) applies to every rate. Rank is merge
  order, not corpus frequency. `repeated_tokens` has no unique word starts, so
  the unique contrasts rest on 7 prompts. The pilot sweep agrees to ≤ 0.004
  at every shared step (§1.11).

### 1.8 Two checks on §1.7 — **at step 0 layer 0 the partition is what HDBSCAN makes of noise with duplicates; the carrying capacity is mostly a repeat count at layer 0**

Tier 1, descriptive, no null. Both were parked by `/challenge-pr` on #90.

**(a) Known answer: duplicates planted in Gaussian noise.**
`tools/run/p10_hdbscan_planted.py`, record `data/analysis/p10_hdbscan_planted.json`.
**Input:** 250 background points N(0, I₁₀₂₄) plus 40 groups of 2 exact copies,
10 of 3, 6 of 4 and 4 of 5 (≈ 404 points), seeds 0–19, partitioned by the exact
call `clustering.py` makes (cosine, `min_cluster_size=2`). Conda `mets`,
hdbscan 0.8.41. Step 0's embeddings are a random Gaussian init, so this is close
to the real layer-0 input.

| | planted (20 seeds) | real, step 0 layer 0 (§1.7) |
|---|---|---|
| 2-copy groups: noise | 0.141 (113/800) | 0.13 (26/205) |
| 3–5-copy groups: noise | 0.000 (0/400) | 0.00 |
| singletons clustered | **0.43** (2159/5000 background) | **0.43** (unique tokens) |
| clusters / groups of ≥ 2 | 1.09 (65.3 / 60) | 0.99 (below) |

- **The step 0 layer 0 rates are the instrument's.** Twins labelled noise,
  every 3+-copy group clustered, and 43 % of singletons clustered all come out
  of structureless noise at the rates §1.7 measured.
- **HDBSCAN at `min_cluster_size=2` clusters structureless points.** The known
  answer for the background is 0; it gets 0.43. Of 1307 clusters, 902 hold
  exactly one planted group, 88 hold several, and 317 hold background points
  only (207 of those are pairs). A planted group is its own cluster in only 271
  of 1200 cases; 806 absorb 1–16 background points, and 10 are split between
  labels despite identical coordinates (ties).
- **Pure noise gives no stable count.** The second arm (404 points, nothing
  planted) gives 2–55 clusters per seed, mean 14.7: a few large clusters, not
  a floor near 50. Duplicates are what make the count track the groups.
- **So step 0 is the right baseline for the next reader and cannot be skipped:**
  a clustered unique token at init is a noise point glued to a copy group.

**(b) Cluster count vs repeated token types.** New columns in
`tools/run/p10_token_composition.py` (the §1.7 record). **Input:** the 152 v1 runs,
inputs `c558b210c08f`. Per run per layer: HDBSCAN cluster count, token types
with ≥ 2 copies (a property of the prompt, the same at every checkpoint), and
the share of clusters holding ≥ 2 copies of some token. Means over the 7
prompts other than `repeated_tokens` (59.7 repeated types per prompt):

| step | L0: clusters / repeated types · hold a repeat | L12 | L24 |
|---|---|---|---|
| 0 | 0.99 · 0.89 | 0.85 · 0.91 | 0.83 · 0.87 |
| 512 | 0.98 · 0.87 | 0.75 · 0.83 | 0.72 · 0.82 |
| 2000 | 0.96 · 0.87 | 0.84 · 0.76 | 0.61 · 0.77 |
| 16000 | 0.97 · 0.89 | 0.79 · 0.74 | 0.51 · 0.73 |
| 143000 | 0.93 · 0.89 | 0.79 · 0.74 | 0.59 · 0.70 |

- **At layer 0 the cluster count tracks repeated types at every checkpoint**:
  the 7-prompt mean ratio is 0.92–1.01 over all 19 steps. Per run it is
  0.78–1.24, so "tracks", not "equals". At every layer and step, ≥ 63 % of
  clusters hold a repeat (minimum: step 143000, L19).
- **Training lowers the deep-layer count** (L24: 0.83 at step 0, 0.46–0.59 from
  step 16000). It does not raise it: the trained model merges or dissolves copy
  groups rather than forming clusters without copies.
- **`repeated_tokens` is a different mechanism, not evidence against.** Its
  text has 1 repeated token type; HDBSCAN finds 2 clusters at L0 (ratio 2.00 at
  every step) but 52 at L12 and 55 at L24 at step 0 (43 / 42 at step 143000).
  Its `max_alive` is 41–65 and peaks anywhere from L2 to L22, so it is neither
  fixed nor at the embedding. Something else (position is the first suspect)
  makes ~50 clusters there; pure noise does not (arm 2 of (a)).
- **Phase 1's carrying capacity, on these runs, is mostly a repeat count taken
  at the embedding layer** (measured after `/challenge-pr` on #91 pointed out
  the record already held it). `max_alive` (`cluster_tracking.py:264`) is the
  most clusters at any one layer, from these same labels. Over the 7 prompts it
  falls at L0 (the embedding lookup, before any attention) in 92 of 133 runs,
  and its mean is 57.0–63.0 at every one of the 19 steps, against 59.7 repeated
  types per prompt, which training cannot change. So its invariance across
  training is what a repeat count predicts, and Lemma C.1's formula
  (`math-10.md` §5.4) is not needed to explain it here. **Still open:** the
  "50–55" came from `max_alive` on the pilot's 27 checkpoints, and what it
  averaged over is not recorded; on these runs the 8-prompt mean is 56–63.
  Whether the pilot behaves the same is one pass over its labels.
- **Caveats.** No null. The HDBSCAN floor (§3) applies. Means over 7 prompts
  hide their spread. "Holds a repeat" does not mean "is a copy group": at L0
  only 0.33–0.49 of clusters are a single token type.

### 1.9 What clustered unique tokens cluster with — **trained, their own class and away from copy groups; embedding similarity is mostly there at init**

*Re-read on 1d's working definition: §1.15 (class holds; adjacency turns on the baseline).*

Tier 1, descriptive, no null. Reader `tools/run/p10_comembership.py --v1-only`,
record `data/analysis/p10_s1_comembership.json`. **Input:** the 152 v1 runs
through `stage0_index.json` (pin `64a4087`, battery `06790b90dcfe`), inputs
`c558b210c08f`, tokenizer.json `c24618a1b3e6`, native labels only. Record
schema 2, after `/challenge-pr` on #92 (below).

Focal token: a clustered unique token (one copy in the prompt) at position > 0.
For each, properties of its co-members against a uniform random draw of the
same size (exact expectations): from the rest of the prompt (pre-stated), and
from its other clustered positions (`_cl`, added). Lift = observed − expected,
per run-layer, then the mean over prompts. The reading, fixed in the docstring
before the first run: Δ = lift(step) − lift(step 0), "above" or "below" step 0
past ±0.05. `repeated_tokens` has 1 unique token, never clustered, so 7
prompts contribute.

**What the review changed.** The first version's headline property, `emb_pct`,
scores co-members in the *trained* layer-0 embedding (the frozen frame). Step
0's clusters come from an unrelated random embedding, so their lift there is
~0 by construction, and the Δ only tracks the embedding moving toward its
final form. Its Δ is now not read. `emb_pct_own` scores them in each run's
**own** layer 0, which has a valid step-0 baseline. At layer 0 it is circular
(the partition was made from that geometry). The first version's reading ("trained, they cluster with tokens the
trained embedding calls similar, emerging over steps 64–2000") was that
artifact, and it is withdrawn.

Lift at layer 0 / 12 / 24 · mean over 25 layers, all-positions draw. Expected at L12: copy_share 0.65, no_copy ≈ 0.13, adjacent 0.02, same_class ≈ 0.51, emb_pct_own 0.50.

| step | same_class | copy_share | no_copy | adjacent | emb_pct_own |
|---|---|---|---|---|---|
| 0 | +0.04 / +0.07 / +0.02 · +0.06 | −0.05 / −0.02 / +0.00 · −0.03 | +0.15 / +0.14 / +0.11 · +0.13 | +0.02 / +0.10 / +0.10 · +0.08 | +0.39 / +0.22 / +0.15 · +0.20 |
| 64 | +0.04 / +0.19 / +0.22 · +0.17 | −0.06 / −0.03 / −0.13 · −0.05 | +0.16 / +0.10 / +0.21 · +0.13 | +0.00 / +0.02 / +0.02 · +0.04 | +0.39 / +0.11 / +0.05 · +0.14 |
| 512 | +0.07 / +0.33 / +0.33 · +0.33 | −0.07 / −0.19 / −0.20 · −0.17 | +0.18 / +0.28 / +0.21 · +0.24 | +0.02 / +0.04 / +0.09 · +0.06 | +0.39 / +0.10 / +0.11 · +0.15 |
| 2000 | +0.29 / +0.31 / +0.28 · +0.32 | −0.13 / −0.23 / −0.17 · −0.21 | +0.23 / +0.35 / +0.26 · +0.32 | −0.01 / +0.26 / +0.17 · +0.17 | +0.43 / +0.34 / +0.21 · +0.32 |
| 16000 | +0.30 / +0.29 / +0.24 · +0.30 | −0.13 / −0.24 / −0.13 · −0.17 | +0.25 / +0.33 / +0.18 · +0.28 | −0.01 / +0.20 / +0.19 · +0.14 | +0.46 / +0.34 / +0.17 · +0.35 |
| 143000 | +0.29 / +0.26 / +0.23 · +0.27 | −0.13 / −0.19 / −0.08 · −0.15 | +0.25 / +0.31 / +0.12 · +0.26 | −0.01 / +0.20 / +0.19 · +0.13 | +0.47 / +0.33 / +0.17 · +0.32 |

Δ at step 143000, layer mean, all-positions draw / clustered draw: same_class
+0.20 / +0.20, copy_share −0.12 / −0.06, no_copy +0.13 / +0.11, adjacent
+0.04 / +0.04 (L12: +0.10 / +0.10), emb_pct_own +0.12 / +0.11 (L12 +0.10, L24
+0.02). Share of unique tokens clustered (layer mean): 0.21 at step 0, 0.30 at
step 143000. Distinct clusters behind the focal tokens: 16–21 per run-layer at
the layer mean, so no single cluster carries a cell.

- **At init, clusters at depth follow each token's own embedding.**
  Step 0's `emb_pct_own` lift is +0.22 at L12 and +0.15 at L24 (L0 is
  circular). The embedding is random, so this is the residual stream carrying
  the token's own vector, not meaning. Copy share is at chance (−0.03), and
  24 % of focal tokens sit in a cluster with no copies, which planted noise
  also makes (§1.8(a): 317 of 1307 clusters are background only).
- **Training adds class, the clearest effect.** `same_class` Δ is +0.20 at
  the layer mean, and the same under the clustered draw, so it is not
  §1.7's class-predicts-clustered effect leaking into the expectation. Per
  prompt it varies widely (+0.03 to +0.60 at L12, step 143000). It moves
  first: +0.19 at L12 by step 64, full size by step 512.
- **Training moves them away from copy groups.** Copy share falls below
  chance (Δ −0.12; −0.06 under the clustered draw, whose pool is copy-heavy),
  and clusters of unique tokens only rise (Δ +0.13 / +0.11).
- **Embedding similarity adds a little.** `emb_pct_own` rises from +0.20 to
  +0.32 at the layer mean (Δ +0.10 at L12, +0.02 at L24). At L12 Δ is
  positive in 6 of 7 prompts (−0.07 in `hdbscan_code`). It dips at steps
  64–512 (+0.10 at L12) and comes back by step 2000, when the embedding
  settles (§1.6). Class and embedding similarity are not separated.
- **Position is a depth-only part.** Adjacent co-members: Δ +0.10 at L12 and
  +0.09 at L24, none at L0, near the floor at the layer mean. At L12, 22 % of
  focal tokens have a neighbour in their cluster against 2 % by chance, so
  most co-members are not neighbours.
- **Caveats.** No null beyond the random draw; no e-value. The ±0.05 floor is
  placed, not calibrated. At trained L24 one cluster holds most of the prompt
  in some runs (mean k 76 at step 143000; `homer_iliad` has 190 focal tokens
  there), so their lifts are near 0 and the L24 column is weaker than it
  looks. Whether trained depth clusters are still the token's own embedding
  (lexical) or contextual is not answered here (§1.10 answers part of it).
  The HDBSCAN floor (§3) applies. Stage 0's v1 runs; on the pilot sweep, §1.12.

### 1.10 §1.9's class effect, lexical or not — **early in training the network computes it; trained, it is mostly what the embedding already groups**

*Re-read on 1d's working definition: §1.15 (the step-512 and trained readings hold). Within
lineages: §1.21 (replacement does not carry the 512 → 143000 fall; the persisting groups move
with the whole population, consistent with the layer-0 frame moving).*

Tier 1, descriptive, no null. Reader `tools/run/p10_lexical_carry.py --v1-only`,
record `data/analysis/p10_s1_lexical_carry.json` (schema 4, after
`/challenge-pr` on #93 and #94). **Input:** as §1.9: 152 v1 runs through
`stage0_index.json`, pin `64a4087`, battery `06790b90dcfe`, inputs
`c558b210c08f`, tokenizer `c24618a1b3e6`. 4 min on 16 cores. Same focal tokens
and all-positions draw as §1.9. Both checks were parked in `handoff-10.md`.
"Class" is §1.7's orthographic category (word start, continuation, punct,
numeric, whitespace, byte fragment), not meaning. Word start vs continuation
depends partly on the previous token.

- **Carry** (`self_pct`): the percentile of cos(x_L[i], x_0[i]) among
  cos(x_L[i], x_0[j]). This removes the common direction. Raw `self_cos` is
  0.05 at L12, trained.
- **Split**: `class_given_emb` is the same-class lift with each co-member
  redrawn from its own-embedding similarity bin, so class is measured beyond
  similarity. `emb_given_class` is the reverse: similarity with each
  co-member redrawn within its own class, so similarity is measured beyond
  class.

**Post hoc, and it decides the reading.** The pre-stated control used
deciles. It cannot work: a purely lexical cluster of the same size at the same
layer (each focal token's k nearest in its own layer 0, `*_knn`) scores +0.21
at trained L12 under it, more than the observed +0.15. At 40 bins that lexical
control is +0.04 at L12. The observed value is read against it, and beside a
class-only cluster's expected score (`*_classonly`: same-class tokens, the
embedding ignored; a reference, not a maximum: one run exceeds it, and per
prompt it runs 0.04–0.44). The pre-stated 10-bin reading ("above step 0",
Δ +0.13 at the layer mean) is recorded but does not settle it. Trained L0, the
first reference used, agrees with the kNN control at 40 bins (+0.03 / +0.03).

`class_given_emb` at 40 bins: observed / lexical control (kNN) / class-only
reference. Step 0 is observed −0.04 to +0.01, kNN −0.04 to −0.01, class-only
0.28–0.30 at every layer. 10 bins, observed / kNN, in brackets:

| step | L12 | L24 | layer mean |
|---|---|---|---|
| 512 | **+0.20** / −0.00 / 0.32 (+0.28 / +0.04) | **+0.20** / −0.00 / 0.30 (+0.27 / +0.05) | +0.20 / +0.00 / 0.31 |
| 2000 | +0.12 / +0.04 / 0.27 (+0.20 / +0.14) | +0.13 / +0.02 / 0.30 (+0.19 / +0.11) | +0.13 / +0.04 / 0.28 |
| 143000 | **+0.04** / +0.04 / 0.26 (+0.15 / +0.21) | **+0.07** / +0.02 / 0.26 (+0.15 / +0.13) | +0.05 / +0.03 / 0.25 |

Carry, focal (clustered unique) / unclustered unique, `self_pct` · `self_top1`,
over the 7 prompts with both groups (`repeated_tokens` has no focal token):

| step | L12 | L24 |
|---|---|---|
| 0 | 0.97 / 0.97 · 0.43 / 0.44 | 0.90 / 0.91 · 0.20 / 0.20 |
| 512 | 0.82 / 0.82 · 0.08 / 0.12 | 0.66 / 0.65 · 0.02 / 0.02 |
| 143000 | 0.84 / 0.88 · 0.13 / 0.20 | 0.61 / 0.72 · 0.00 / 0.05 |

`emb_given_class` Δ at step 143000: +0.07 L12, −0.02 L24, +0.08 mean. `emb_same`
Δ +0.11 L12, `emb_cross` Δ +0.02.

- **Step 512: the network computes the class grouping.** The embedding
  barely groups by class yet: §1.9's same_class lift at L0 is +0.07, and a
  lexical kNN cluster scores +0.04 / +0.05 at L12 / L24 under deciles, against
  +0.21 / +0.13 trained. Depth clusters are +0.20 same-class beyond embedding
  similarity at 40 bins, about two thirds of the class-only reference (0.31). This check cannot
  say whether the source is context or a per-token feature computed after
  layer 0.
- **Trained: mostly what the embedding already groups.** At 40 bins, L12's
  +0.04 is on the lexical control (+0.04). L24's +0.07 is +0.05 above its
  control (+0.02), on the floor. Taken the pre-stated way, each against its
  step-0 value, the L24 excess is +0.04, inside the floor. The class-only
  reference stays 0.26, so the measure could have shown more. Two to three of 7 prompts carry the L24 excess
  (`latex_monograph` +0.23, `hdbscan_code` +0.16, `camus_letranger` +0.08; the
  rest −0.03 to +0.01).
- **Not individual carry, which is a narrower claim.** Clustered unique tokens
  keep less of their *own* layer-0 direction than unclustered ones at trained
  depth (`self_pct` −0.04 at L12, −0.10 at L24; no gap at steps 0 and 512).
  `self_pct` does not look at class, so it cannot rule out tokens carrying a
  direction their class shares in the embedding. That would still be
  lexical, and the kNN control above is consistent with it.
- **Within class, embedding neighbours at mid-depth only.** `emb_given_class`
  Δ is above step 0 at L12 (+0.07) and as step 0 at L24. The embedding
  preference is among same-class co-members (`emb_same` +0.11, `emb_cross`
  +0.02).
- **Caveats.** Binning always leaves some similarity inside a bin, and each
  co-member's own s shrinks a 40-bin lift by ~10 %. "Beyond the own layer-0
  vector" is not "contextual". Position, attention and per-token computed
  features are not separated. A context-shuffle test would separate them
  (Parked in `handoff-10.md`). The floor, no null and HDBSCAN (§3) apply as in
  §1.9. The first version's carry table averaged 7 prompts against 8 and is
  replaced; its "17 %" was 5 % on matched runs.

### 1.11 Stage 1 steps 1 and 2 on the pilot sweep — **the pilot agrees with Stage 0 to ≤ 0.004 at every shared step; its 14 extra steps fill the gaps smoothly**

Tier 1, descriptive, no null. `handoff-10.md` §1.3 step 3. **Inputs:** the pilot
sweep `HDD_1TB/Mets_archive/2026-08-12_05-01-35` (native labels, battery
`1e47918ef77a`, git `3726289`), read with `--run-root` and `--prompts` set to Stage 0's
8 v1 keys: 8 × 27 steps = 216 runs, inputs sha256 `c183a7fcbd9e`, beside Stage 0's
152 v1 runs (`c558b210c08f`, §1.6–§1.7). Records `data/analysis/p10_s1_ext_sem_threshold_pilot.json`,
`p10_s1_token_composition_pilot.json`. Side by side: `tools/run/p10_s1_compare.py`
(prints every row; it reproduces §1.6 and §1.7's Stage 0 columns exactly; its
`--raw` mode produces every label and activation number in this section). Every
pilot run reproduced its stored `n_ext_semantic` at 0.5.

**The inputs are the same, so only the labels can differ.** On the 104 (step,
prompt) runs both sweeps hold (13 steps × 8 prompts), `tokens.txt` is identical
and activations differ by ≤ 2.5e-7 up to step 1000 and ≤ 7.9e-5 at step 143000.
Stage 0's native labels are **bit-identical to the WDS backfill's** in all 3 800
layer-records of the 152 v1 runs, and so are its activations. So "the WDS sweep"
and Stage 0 are one measurement, and the pilot is the only second one. Pilot vs
Stage 0 labels: 2 165 of 2 600 layer-records identical (104/104 at layer 0,
79–90 at every other layer), ARI p5 0.347, min 0.166, which is §3's floor on the
same pairs. `max_alive` is equal in 92 of 104 runs.

| on the 13 shared steps, max \|pilot − Stage 0\| | value |
|---|---|
| §1.6: repeat share, `ext_semantic_fraction` @0.5, non-repeat cos > 0.2, mean percentile | 0.000 |
| §1.6: same-cluster among repeats | 0.002 |
| §1.7: noise rate, unique, 2 / 3–5 / 6–20 copies, unique by rank and class | ≤ 0.003 |
| §1.7: unique freq / class contrast | 0.001 / 0.004 |
| pre-stated verdicts (frozen / self) | dead / mixed in both |

Pilot-only steps (3000, 5000 … 19000, 40000 … 120000), so the 14 not in Stage 0:

| step | repeat share | nr cos > 0.2 | unique clustered | 3–5 copies | unique punct | unique class contrast |
|---|---|---|---|---|---|---|
| 3000 | 0.751 | 0.451 | 0.269 | 0.884 | 0.229 | −0.045 |
| 9000 | 0.730 | 0.468 | 0.243 | 0.847 | 0.179 | −0.067 |
| 19000 | 0.731 | 0.518 | 0.224 | 0.830 | 0.139 | −0.092 |
| 60000 | 0.718 | 0.510 | 0.240 | 0.809 | 0.147 | −0.100 |
| 120000 | 0.695 | 0.487 | 0.247 | 0.793 | 0.144 | −0.116 |

- **§1.6 and §1.7 hold on the independent sweep.** Every Stage 0 number they
  quote is within 0.004 on the pilot, and the pilot's extra steps sit between
  Stage 0's neighbours: the repeat share keeps falling slowly after step 4000
  (0.74 → 0.70), non-repeat similarity is flattest at steps 17 000–40 000 (0.52–0.53),
  and unique punctuation falls from 0.23 at step 3000 to ~0.14 by step 15 000.
  The class contrast goes negative after step 2000 and stays there.
- **What the agreement tests, and what it does not** (after `/challenge-pr`
  on #95). Four of §1.6's five columns never read a label (they read the
  mutual pairs and the embedding), so they could not have differed. The label
  columns (same-cluster among repeats, all of §1.7) average over layers. The
  partitions differ in 17 % of layer-records, but the differences are small
  (mean |Δ n_clusters| ≤ 0.8 per layer), none are at layer 0, and every column
  is a mean over thousands of tokens. §3.1 found the same for A0 and F0. The
  per-layer claims, which are §1.9–§1.10's, are **not** tested here.
- **§1.1's source table is 9 prompts, not 8.** Run over all 9 pilot prompts
  (`short_heterogeneous` included; inputs `1b32908600b1`,
  `p10_s1_ext_sem_threshold_pilot_all9.json`), the reader reproduces every
  §1.1 value: 0.833 / 0.856 / 0.788 / 0.752 / 0.692 / 0.723 / 0.708, and the
  same-cluster column. `handoff-10.md` §1.1 said 8. The 8-prompt pilot starts at
  0.875, as Stage 0 does.
- **The floor is HDBSCAN moving under float noise** (corrected after
  `/challenge-pr` on #95; the first version said the floor was "between the
  pilot and today", which was wrong). At steps 0–1000 the two sweeps'
  activations differ by ≤ 2.5e-7, about one float32 rounding step, and 24–60
  of each step's 200 layer-records still differ. The toolchain did not change:
  the backfill re-clustered the pilot's own activations with today's code and
  matched its labels (§2). That today's pipeline repeats itself bit for bit
  (Stage 0 vs the WDS backfill) shows only that it is deterministic on this
  machine. A change of thread count, library build or hardware would bring
  the floor back.
- **Caveats.** No null. The pilot's 9th prompt is left out of the tables so the
  step means compare. The co-membership and lexical-carry readers (§1.9–§1.10)
  carry the per-layer claims; §1.12 runs them on the pilot.

### 1.12 §1.9–§1.10 on the pilot sweep — **the per-layer claims hold on the second partition: 3 103 of 3 120 and 383 of 384 readings agree**

Tier 1, descriptive, no null. `handoff-10.md` Parked (from `/challenge-pr` on
#95). **Inputs:** the pilot as in §1.11 (216 runs, inputs `c183a7fcbd9e`,
`--run-root` + `--prompts` = the 8 v1 keys), tokenizer `c24618a1b3e6`,
against Stage 0's §1.9–§1.10 records (`c558b210c08f`). Records
`data/analysis/p10_s1_comembership_pilot.json`, `p10_s1_lexical_carry_pilot.json`
(1 min 52 s and 5 min 53 s on 16 cores). Side by side and agreement:
`tools/run/p10_s1_compare.py --per-layer`. A reading is §1.9's "above / below /
as step 0" at ±0.05 on Δ = lift(step) − lift(step 0), counted over the 12
shared steps > 0. For §1.9 it is re-derived from the lifts at all 25 layers and
the mean, because the record's `reading` holds only L0/L12/L24/mean; §1.10's
record holds those four layers only.

| | readings agree | max \|Δ value\|, pilot vs Stage 0 |
|---|---|---|
| §1.9: 5 properties × 2 draws × 26 layers × 12 steps | 3 103 / 3 120 | ≤ 0.021; copy_share and no_copy up to 0.052 |
| §1.10: 8 quantities × 4 layers × 12 steps | 383 / 384 | ≤ 0.020 |

- **The numbers §1.9 and §1.10 quote are the same on the pilot, at the steps
  both sweeps have.** Shared: 0, 1, 2, 4 … 1000 and 143000. The steps §1.9 and
  §1.10 also quote (2000, 16000) are not in the pilot. At steps 0, 64, 512 and
  143000, every quoted cell is within 0.005: same_class lift
  +0.29 / +0.26 / +0.23 at L0 / 12 / 24, `class_given_emb` at 40 bins +0.20 at
  step 512 against kNN ≈ 0, trained L12 +0.04 on +0.04, L24 +0.07 on +0.01–0.02,
  carry `self_pct` 0.84 / 0.88 at L12 and 0.61 / 0.72 at L24. 11 of the 12
  shared steps > 0 are ≤ 1000, so the trained-model claims get one step
  (143000) on the second partition.
- **Most of the agreement is identical cells.** 100 of 2 600 run-layers (13
  steps × 8 prompts × 25 layers; none in `repeated_tokens`) have a different
  partition; the rest are bit-identical. Where one does change, a single prompt's value moves by up to
  0.36 (`latex_monograph`, step 32, L12, `copy_share`). The per-prompt numbers
  §1.9–§1.10 quote hold within 0.027 at 143000 (`/challenge-pr` on #96).
- **The 18 disagreements are threshold flips.** In 17 both Δs are within
  0.011 of ±0.05. The one real gap is step 32 L12 (no_copy Δ −0.071 vs −0.030;
  copy_share_cl and emb_cross flip in the same cell). Step 32 is the least
  stable step (`/challenge-pr` on #96): 29 run-layers differ there, in 16 of 25
  layers, against 15 at step 16, 13 at step 64 and ≤ 8 at every other shared
  step. It is inside §1.9's 32–512 window and the
  32–64 window §1.3 and §1.5 rest on (parked, `handoff-10.md`).
- **§1.10 at all 26 layers** (`/challenge-pr` on #96, the reviewer's own code
  over the records): 7 disagreements in 2 184 cells, all at the floor. The
  table above counts the 4 layers the record's reading holds.
- **The pilot's extra steps fill in §1.10's decline.** `class_given_emb` at 40
  bins, layer mean: 0.20 at step 512, 0.09 at 3000, 0.055 at 13 000–19 000,
  0.05 from 40 000 on; the kNN control is 0.015–0.03 throughout. L24 is
  0.06–0.10 over steps 3000–120 000 against kNN 0.005–0.04, so its "+0.05 over
  the control, on the floor" reads the same on both sweeps.
- **What this shows and what it does not.** It is the same activations
  clustered twice (§1.11), so it measures how far HDBSCAN's float-noise
  instability moves these claims, and here it moves them little. It is not a
  second model, a second prompt set or a null. The ±0.05 floor stays placed,
  not calibrated.

### 1.13 F1 and F12 on the pilot sweep — **the 32–64 window holds on the second partition**

Tier 1, the same statistics and nulls as §1.3–§1.4 (2 000 permutations).
`handoff-10.md` Parked (from `/challenge-pr` on #96). **Inputs:** the pilot's
216 v1 runs, the same set as §1.11 (inputs `c183a7fcbd9e`: 8 v1 keys × 27 steps
of `HDD_1TB/Mets_archive/2026-08-12_05-01-35`, native labels). Git `10e44ea`,
`--v1-only`. `transport.py` and `p10_partition_function.py` take only
`--root`/`--pattern`, so they read a symlink root, which also keeps Stage 0's
dirs out (handoff Parked, "default glob"). The records' `root` is that
throwaway path. Rebuild it and re-run:

```bash
P=/run/media/system/HDD_1TB/Mets_archive/2026-08-12_05-01-35; R=<scratch>/pilot_v1/$(basename $P)
mkdir -p $R; for d in $P/pythia-410m-step*/; do case $d in *short_heterogeneous/) ;; *) ln -sfn ${d%/} $R/;; esac; done
<env as §0> python tools/run/transport.py --root <scratch>/pilot_v1 --v1-only --out data/analysis/p10_f1_transport_pilot.json
<env as §0> python tools/run/p10_partition_function.py --root <scratch>/pilot_v1 --v1-only --out data/analysis/p10_f12_z_pilot.json
```

Records `data/analysis/p10_f1_transport_pilot.json` (5 184 boundaries, 9 min) and
`p10_f12_z_pilot.json` (16 200 units, 21 min, 16 cores), beside §1.3–§1.4's
`p10_f1_transport.json` and `p10_f12_z.json` (152 runs, the same 8 prompts).
Per-unit counts below drop step 1 (step 0's weights, §3.51.3) and count only
units whose value differs between the sweeps: the rest are identical and
cannot disagree.

| on the 12 distinct shared steps | F1 clustered − noise step | F12 clustered − noise |
|---|---|---|
| max \|pilot − WDS\|, per-step mean | 0.005 | 0.008 |
| step 32, WDS / pilot | −0.294 / −0.290 | −0.122 / −0.118 (vs step 0: −0.587 / −0.588) |
| step 64, WDS / pilot | −0.317 / −0.318 | −0.141 / −0.145 (vs step 0: −0.606 / −0.615) |
| units whose value differs, same sign | 361 / 366 (step 32: 50 / 50) | 1 126 / 1 126 (step 32: 159 / 159) |
| largest single-unit move | 0.37 (step 64) | 0.60 (step 64) |

- **§1.3's and §1.5's numbers hold on the second partition.** At step 32, the least
  stable step between the partitions (§1.12), no changed unit flips sign in either
  row. Single units move by up to 0.4–0.6; the per-step means do not.
- **Per-unit p is not compared.** Both runners draw every null from one
  generator seeded once per sweep, so a unit's p depends on how many directories
  ran before it; most p disagreements are in units with bit-identical
  statistics (`/challenge-pr` on #97). Parked in the handoff.
- **Below the step-0 `Z` baseline lasts past 512 on both sweeps**, which §1.4's
  table left out (now added there). WDS: −0.10 / −0.09 / −0.13 at 1000 / 2000 /
  4000, +0.004 at 8000. Pilot: −0.19 at 3000, −0.13 at 5000, −0.04 at 7000,
  +0.04 at 9000, −0.05 at 11 000, then +0.06 to +0.21 from 13 000. F1's weaker
  late dip was in §1.3's 16000–32000 row; the pilot's 13 steps from 3000 to
  100 000 all sit between +0.012 and −0.153, then +0.044 at 120 000 and −0.017
  at 143 000.
- **What this shows.** The same activations clustered twice (§1.11): it bounds
  HDBSCAN's float-noise instability on these two rows, and it is small. It is
  not a second model, a second prompt set, or the missing control.

### 1.14 The re-read, R0: the label source on 1d's working definition — **built at 18 checkpoints; nothing refused; it reproduces the definition's counts exactly**

**What it is** (`design-10.md` "Order" R0; branch `claude/p10-r0`). An instrument, not a
reading: no Phase 10 row is re-read yet. Unit 1 (`move_text`) ran at all 18 distinct Stage 0
steps on unit 2's token set, and each P = 0 pass was checked against the stored Stage 0 run;
then the label source (`tools/run/p10_label_source.py`) was built from it. Per (step, prompt,
layer L1–24), the source holds c0 (stored labels, float32 distances) and c0f (the same call on float64; *added after `/challenge-pr` on #145*), both on every position, and c1, c1c, c2a, c2b, c2,
c3, plus the arms c3_c4 (centred, size 4) and c3_r2 (raw, size 2), all on the kept positions.
At step 143000 it also holds "learned" per c3 group. Its refusal rules are in the module
docstring.

**Inputs.** 410m, seed 0; the 7 v1 passages; token set `arch_null_trained_2026-10-02/step0/
token_sets.json` (sha `b1eaa3ab`; corrected in `design-10.md`); Stage 0 through
`stage0_index.json` only; learned from `candidates_2026-10-02/candidate_rows.json`. Code
`be309f8` (every record's `meta.git`). Output `data/p10/reread_r0_2026-10-05/` (`unit1/`, 84 MB; `labels/`, 23 MB;
`labels/summary.json` md5 `d9d41708`, rebuilt with c0f and record hashes at `ce37e1b`; logs `run_*.log`). 18 × 7 × 115 = 14,490 forward passes
on CPU (14 workers), ~6.5 min per checkpoint, ~2 h in all.

**Checks, all passed.**

| check | result |
|---|---|
| P = 0 against Stage 0 (126 (step, passage)) | max 2.9e-7 (direction), 1.6e-7 (relative norm); tolerance 1e-5 |
| token set at every step (`--kept-from` refuses otherwise) | no refusal: besides position 0, the only massive tokens are the two `\n` (`hdbscan_code` 34, `latex_monograph` 10), from step 8000 |
| re-run against unit 1's stored records, steps 0 and 143000 | identical in 672 / 672 cells each (groups, floors, classes, best Jaccards) |
| groups recomputed from Stage 0's activations against unit 1's (centred 2 and 4, raw 2) | equal at every (step, prompt, layer): 0 refused of 3,024 |
| c3 against `candidates definitions`' "moves" (centred / 2) | step 0: 35 / 21 / 6 = 62; step 143000: 317 / 336 / 157 = 810; exact |
| c3's member sets against `candidate_rows.json`'s non-bulk moving groups (*added after `/challenge-pr` on #145, finding 3*: counts alone cannot see a class on the wrong group) | 0 mismatched records at steps 0 and 143000 |
| c0 (stored, float32 distances) against c0f (same call, float64), every position | identical in 2,924 of 3,024 records; ARI mean 0.9995, p5 1.000, min 0.92 (`latex_monograph` L14, step 0): precision moves little on these 7 prompts (as `status-1d.md` "Float64 distances" found for 7 of 8) |
| learned at 143000 | 325 of c3's 810 records learned (= the moves ∧ learned set) |
| first checks (step 0 opening, designed prompts) | pass, as unit 1 |

**Group-layer records per column, and the readable (prompt, layer) records on c2 / c3 (of 168).**

| step | c1 | c1c | c2a | c2b | c2 | c3 | c3_c4 | c3_r2 | readable c2 / c3 |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 1000 | 2937 | 1930 | 1925 | 520 | **62** | 1 | 22 | 160 / 15 |
| 2 | 997 | 2917 | 1936 | 1931 | 521 | 61 | 1 | 22 | 160 / 15 |
| 4 | 903 | 2928 | 1955 | 1950 | 527 | 63 | 2 | 17 | 161 / 10 |
| 8 | 568 | 3056 | 1944 | 1939 | 505 | 55 | 3 | 11 | 160 / 10 |
| 16 | 495 | 3116 | 2020 | 2016 | 512 | 96 | 2 | 13 | 161 / 24 |
| 32 | 445 | 1200 | 865 | 857 | 349 | 67 | 8 | 57 | 150 / 34 |
| 64 | 610 | 1369 | 1004 | 968 | 445 | 248 | 70 | 56 | 156 / 110 |
| 128 | 972 | 1895 | 1421 | 1389 | 621 | 307 | 94 | 102 | 156 / 107 |
| 256 | 1295 | 1996 | 1591 | 1546 | 822 | 326 | 106 | 154 | 148 / 95 |
| 512 | 1194 | 2370 | 1857 | 1815 | 947 | 598 | 237 | 214 | 160 / 119 |
| 1000 | 1653 | 2638 | 1974 | 1927 | 869 | 670 | 245 | 290 | 128 / 111 |
| 2000 | 2216 | 3117 | 2260 | 2229 | 1055 | 817 | 282 | 570 | 143 / 128 |
| 4000 | 2549 | 3144 | 2440 | 2419 | 985 | 849 | 258 | 612 | 146 / 139 |
| 8000 | 2074 | 3323 | 2365 | 2337 | 1004 | 872 | 226 | 441 | 144 / 132 |
| 16000 | 1690 | 3329 | 2472 | 2448 | 1050 | 932 | 242 | 324 | 145 / 136 |
| 32000 | 1484 | 3294 | 2518 | 2495 | 1045 | 967 | 237 | 286 | 143 / 140 |
| 54000 | 1452 | 3431 | 2515 | 2493 | 1020 | 934 | 244 | 302 | 142 / 138 |
| 143000 | 1596 | 3031 | 2243 | 2209 | 926 | **810** | 211 | 328 | 138 / 130 |

**What it means for R1–R3 (counts only; no row is read).** (1) Under `design-10.md`'s
readability rule (half the records readable on c3), **steps 0–32 read on c2, not c3**: c3 has
10–34 readable records of 168 there, and from step 64 on it has 95–140. The switch is at
**32 → 64, inside F1's 32–512 window** (*corrected after `/challenge-pr` on #145, finding 2*;
the first version put it at F1's 16 → 32 edge), so R2's design must say how a window that
spans the switch is read. (2) The step-0
floor holds through step 16 (55–96 records against 62) and rises from step 64. (3) c1c
(shipped, centred) gives ~1.3–1.6× c2a's groups at most steps, the tie artefacts of
`status-1d.md` "Admission" on this token set; the bulk filter (c2a → c2b) removes ≤ 4 % (most at step 64). (4) c2
→ c3 (the move filter) removes 81–89 % at steps 0–16 and 7–23 % from step 2000 on, as unit 1
found at the two ends.

**Caveats.** "Learned" exists at step 143000 only: unit 2's bars are stored, but each group's
`s` needs Gaussian draws at the step's clouds, which were not run (Parked in `handoff-10.md`).
One passage set (7); one seed. Each R-unit adds its reader's `--labels <dir> --column <c>`
and refuses without it (R1's three readers: §1.15) (`load_column` refuses a refused record,
an unknown column, and a column's positions outside its domain).

**Re-run:** `data/p10/reread_r0_2026-10-05/run_r0.sh step0 step512 step54000 …` from the
worktree root (resumable; step 0 first, since its first checks gate the rest), then
`python tools/run/p10_label_source.py summary --src <out>/labels --definitions
data/p1d/candidates_2026-10-02/definitions.json --rows data/p1d/candidates_2026-10-02/candidate_rows.json`.
Tests: `tests/test_p10_label_source.py` (13),
`tests/test_phase1d_move_text.py`. **Next: R1** (§1.7 unique tokens, §1.9, §1.10), after
this PR merges.

### 1.15 The re-read, R1: §1.7 (unique tokens), §1.9 and §1.10 down the ladder — **no row holds by `design-10.md`'s rule (one label at every cell it names); the quoted class claims keep their labels at the steps they were quoted, except §1.7's class sign at step 512; adjacency and the 64–512 embedding dip change, and adjacency turns on the step-0 baseline**

**What ran** (`design-10.md` "Order" R1). The three readers take one column by `--labels
<R0 source> --column <c>` and refuse without it (`--old-partition` reads the stored labels, to
reproduce §1.7–§1.12). Under a column, the draw, `adjacent`'s neighbours, the kNN control and
carry's reference set range over the column's domain (kept tokens; all positions for c0 / c0f),
and unreadable (prompt, layer) records are left out and counted. Each column is one record;
`tools/run/p10_r1_ladder.py` applies each row's own rule to every column, c3 taking c2's step-0
baseline and c0–c2 their own, and names for each label that differs from c0 the first column
that changed it and the column it **settled at** (the first from which every column through
the primary carries the primary's label; added here because c1, the raw frame, swings and later
columns swing back).

**Inputs.** The R0 label source (`data/p10/reread_r0_2026-10-05/labels/`, `summary.json` md5
`d9d41708`); 7 v1 passages × 18 steps, L1–24; 12 columns (the ladder, the two arms, and c3 split
by learned at step 143000). Code at this PR. Output `data/p10/reread_r1_2026-10-05/` (36
records, `ladder.json` md5 `ddd48bbb`), 32 min on 6 processes. **Primary column:** c2 at steps
0–32, c3 from 64 (c3 readable in 15–34 of 168 records at 0–32). **Floor:** 62 c3 group-layer
records at step 0, 15 of 168 records readable, 1–2 prompts at each of 11 layers and none at L12
or L24. **What the quoted values rest on:** c0 168 / 168 readable records (7 prompts at L12 and
L24); c3 119 at step 512 and 130 at 143000 (6 prompts at L12 / L24); c3_learned 84 (3 prompts
at L12, 5 at L24), c3_unlearned 114 (6 / 6).
**Baselines** (*departure from `design-10.md`, flagged after `/challenge-pr` on #146*): c3, the
arms and the learned split subtract c2's step-0 value, as the design says; c0–c2b subtract their
own step 0, so c0 stays the published reading, where the design's words ("at every column")
read literally put c2's step 0 under every column. Both are counted below; the literal reading
changes §1.9 most (144 against 170 agreeing). For the user (`STATE.md` Blocked 24).

**Checks, all passed.** c0 reproduces the published per-run records of all three readers
exactly on the shared runs (3,015 readable of 3,024 records each; same 126 run dirs). c3's
readable counts equal the label source's. **BLAS threads matter at the record level:** a first
run at `OMP_NUM_THREADS=1` (kept in `omp1/`) differed from the published §1.9 records by ≤ 0.003
and from §1.10's by up to 0.27 in one record's 40-bin kNN control, because the float32 layer-0
Grams change with the thread count (5e-7 between 1 and 16) and copies sit on exact ties; at the
default threads c0 is identical. **No reading label changes between the two runs** (0 of 648
primary labels; `ladder.py --against`).

**Labels that agree with c0** (primary vs c0; by the design's rule a row holds only at all of
its cells, so **none holds**). "Rule cells" are the cells the row's own rule names (§1.7: its
verdict per step; §1.9: every Δ; §1.10: readings 1–3 at step 143000 and the 40-bin kNN excess at
512, 2000, 143000; *added after `/challenge-pr` on #146*, finding 2: the first count used extra
quantities and a three-way carry label where rule 3 is binary at +0.05).

| row | all cells | the rest settled at | rule cells | literal baseline: all / rule |
|---|---|---|---|---|
| §1.7 (freq, class, verdict per step) | 41 of 54 | c1c 6, c2 5, c1 1, c2a 1 | 16 of 18 (32 "consistent", 2000 "against") | 41 / 16 |
| §1.9 (5 lifts × L12, L24, mean × 17 steps) | 170 of 255 | c2 38, c3 16, c1 16, c1c 7, c2a 7, c2b 1 | 170 of 255 | 144 / 144 |
| §1.10 (6 readings × 3 layers × 17 steps) | 232 of 306 | c1 23, c2 21, c3 10, c1c 8, c2a 6, c2b 6 | 16 of 18 (L24 at 143000: `emb_given_class`, kNN excess) | 222 / 17 |

**§1.7, unique tokens** (contrasts per step; ±0.05; c2 at ≤ 32):

| step | 0 | 8 | 32 | 64 | 128 | 512 | 2000 | 8000 | 143000 |
|---|---|---|---|---|---|---|---|---|---|
| freq c0 / primary | −0.02 / −0.00 | −0.05 / −0.00 | −0.03 / +0.08 | +0.08 / +0.21 | +0.12 / +0.15 | +0.03 / +0.03 | −0.03 / −0.08 | +0.01 / −0.04 | −0.00 / +0.01 |
| class c0 / primary | +0.09 / +0.29 | +0.01 / +0.27 | −0.03 / +0.32 | −0.02 / +0.02 | +0.02 / +0.02 | +0.07 / −0.11 | +0.01 / −0.11 | −0.03 / −0.13 | −0.13 / −0.07 |

- **Rank does nothing, trained: same label** (within ±0.05 from 4000 on). On c3 rank matters at
  64–256 (+0.21, +0.15, +0.07), where c0 already read "+" (+0.08, +0.12, +0.14), and at 1000–2000
  (−0.10, −0.08).
- **Class predicts, against trash collection: same label at 143000 (−0.07 / −0.13), and it
  comes earlier, which flips the sign at step 512** (c0 +0.07, c3 −0.11). c3's class contrast is
  −0.07 to −0.14 at every step from 512 on but 1000 (−0.03); c0's turns only at 16000. At 0–32 (on
  c2) unique punctuation is *more* often a member than word starts (+0.27 to +0.32). The rule's
  verdict changes at 2 of 18 steps: "consistent" at 32 (c2), "against" at 2000.

**§1.9, Δ against step 0** (L12 / L24 / mean; c0 against its own step 0, c3 against c2's):

| lift | 512 c0 | 512 c3 | 143000 c0 | 143000 c3 | c3 floor (step 0; mean of 11 layers, 15 records) | 143000 learned / not |
|---|---|---|---|---|---|---|
| same_class | +0.25 / +0.31 / +0.28 | +0.22 / +0.20 / +0.24 | +0.19 / +0.21 / +0.20 | +0.17 / +0.16 / +0.21 | +0.01 | +0.27 / +0.16 |
| copy_share | −0.17 / −0.21 / −0.14 | −0.11 / −0.05 / −0.09 | −0.17 / −0.08 / −0.12 | −0.08 / −0.19 / −0.12 | −0.10 | −0.13 / −0.09 |
| no_copy | +0.14 / +0.09 / +0.11 | −0.04 / −0.04 / −0.00 | +0.16 / +0.00 / +0.13 | +0.04 / +0.25 / +0.14 | −0.06 | +0.13 / +0.07 |
| adjacent | −0.05 / −0.00 / −0.02 | −0.18 / −0.21 / −0.16 | +0.10 / +0.09 / +0.05 | +0.10 / −0.14 / −0.11 | −0.28 | −0.14 / −0.09 |
| emb_pct_own | −0.12 / −0.05 / −0.06 | −0.01 / +0.04 / +0.02 | +0.10 / +0.02 / +0.12 | +0.20 / +0.12 / +0.21 | +0.07 | +0.23 / +0.19 |

- **Class: same label at every cell from step 64 on** (3 differ, at 8–32). Learned groups carry
  more of it (+0.27 against +0.16; learned rests on 3 prompts at L12).
- **Away from copy groups: same label at the layer mean** (−0.12 both); L12 and L24 trade places.
  **Unique-only clusters: same label trained at the mean and L24** (+0.14, +0.25; L12 +0.04), but
  on c3 they rise at 2000, not 512.
- **Own-embedding similarity: same label trained, and larger** (+0.21 against +0.12 at the mean);
  **c0's dip at 64–512 is the old partition's** (as step 0 on c3; most settle at c2).
- **Adjacency: the label changes, and the reason is the baseline.** 29 of 51 cells differ, 23
  settle at c2. c3's raw trained lift is *larger* than c0's (L12 0.44 observed against 0.05
  expected, +0.39; c0 +0.20), but stable step-0 groups (c2) are runs of neighbours (lift +0.29 /
  +0.37 at L12 / L24), so against c2's step 0 the trained L24 reads "below". **c3's own step 0
  cannot stand in** (*corrected after `/challenge-pr` on #146*, finding 1): it has no readable
  record at L12 or L24; its layer mean (0.03 against 0.03) rests on 15 records, 1–2 prompts at
  each of 11 layers, and the design calls the floor "a count, not a baseline" (`STATE.md`
  Blocked 24).

**§1.10** (L12 / L24 / mean; the deciding reading first, a level; the rest Δ as §1.9):

| reading | 512 c0 | 512 c3 | 143000 c0 | 143000 c3 |
|---|---|---|---|---|
| class beyond a lexical cluster, 40 bins (CGE40 − kNN) | +0.20 / +0.20 / +0.20 | +0.15 / +0.15 / +0.16 | −0.01 / +0.05 / +0.02 | +0.04 / +0.07 / +0.04 |
| class_given_emb (10 bins) Δ | +0.24 / +0.27 / +0.25 | +0.21 / +0.19 / +0.23 | +0.11 / +0.15 / +0.13 | +0.09 / +0.11 / +0.12 |
| emb_given_class Δ | −0.13 / −0.06 / −0.07 | −0.02 / +0.02 / +0.01 | +0.07 / −0.02 / +0.08 | +0.16 / +0.09 / +0.15 |
| carry gap (focal − unclustered `self_pct`) | −0.00 / +0.01 / −0.01 | +0.01 / −0.02 / +0.00 | −0.04 / −0.10 / −0.04 | +0.00 / −0.06 / −0.01 |

- **Step 512, the network computes the class grouping: same label** (+0.15 beyond the matched
  lexical cluster at L12 and L24). **Trained, mostly what the embedding groups: same label at L12**
  (+0.04); L24 is +0.07 on c3 against +0.05 on c0, which crosses the floor (one of the two rule
  cells that differ).
- **Within class, embedding neighbours: now at L12 and L24 trained** (+0.16 / +0.09; c0 only
  L12; the other rule cell that differs). c0's 64–512 dip below step 0 (here and in `emb_same`,
  `emb_cross`) is the old partition's.
- **Carry, rule 3 (focal − unclustered `self_pct` > +0.05): "not" on both.** The gap is smaller
  on c3: −0.06 against −0.10 at L24, +0.00 against −0.04 at L12.

**Arms** (where a label differs from c3's, steps read on c3): c3_c4 in 9 / 41 / 51 of 36 / 180
/ 216 cells (§1.7 / §1.9 / §1.10), c3_r2 in 11 / 53 / 60; in `ladder.json`, not read here.

**Caveats.** Tier 1, no null; ±0.05 placed. 7 prompts, one seed. The c2 / c3 switch at 32 → 64
makes the step-64 Δs the first on c3 against a c2 baseline. "Settled at" is post hoc. Learned
exists at 143000 only. **Re-run:** `data/p10/reread_r1_2026-10-05/run_r1.sh` from the worktree
root (default BLAS threads), then `python tools/run/p10_r1_ladder.py --dir <out> --labels <R0
labels> [--against <out>/omp1]`. Tests: `tests/test_p10_r1_ladder.py`, the readers' tests,
`tests/test_p10_label_source.py`.

### 1.16 The re-read, R2: F1, F12's gap and §1.5 down the ladder — **F1 does not hold by the rule (9 of 18 steps): the strong 64–512 difference is there on the definition, and the late tail keeps its size but loses significance on c3's smaller member sets; F12's gap reads "below" at every step because c2's step 0 is the densest population on the axis, so its label is the baseline's; §1.5's parked window is F1's, 64–512**

**What ran** (`design-10.md` "Order" R2). `transport.py` (F1) and `p10_partition_function.py`
(F12) take one column by `--labels <R0 source> --column <c>` and refuse without it
(`--old-partition` reads the stored labels). Under a column the per-token quantity is unchanged
(each particle's step L → L+1; corrected log Z over **every** stored position, the model's own
context), so a column changes the partition and not the quantity; **members − rest** compares the
column's members with the kept tokens in no group, permuted among kept tokens, 2,000 draws, one
generator per unit (closes the "per-directory seeds" Parked item for these two readers). F1 reads
boundaries from L1 (L1–23); F12 pools β = 1, 2, 4 per step, as §1.4. `tools/run/p10_r2_ladder.py`
applies the rules: F1 negative / positive / none (median p ≤ 0.05 and the mean's sign); F12 Δ vs
step 0, below / as / above at ±0.05, **raw value and baseline printed beside every Δ** (Blocked 24
(a), user 2026-10-05); c3, the arms and the learned split against c2's step 0, c0–c2b against their
own (Blocked 24 (b), user 2026-10-05: the departure is accepted); §1.5 parked iff F1 negative ∧ F12
below. The 32 → 64 c2 / c3 switch (§1.14) is handled by reading every window on the primary and
also on c2 and c3 throughout (table below).

**Inputs.** The R0 label source (`summary.json` md5 `d9d41708`); 7 v1 passages × 18 steps; 12
columns. Code at this PR (base `88ead8e`). Output `data/p10/reread_r2_2026-10-05/` (24 records,
`ladder.json` md5 `220c972d`, 15 MB), 14 min on 14 processes at one BLAS thread each.

**Check, passed.** c0 against the published records, matched by run-dir name, layer and β: **2,891
of 2,891 F1 units and 9,045 of 9,045 F12 units identical**. The published records read the earlier
WDS sweep (2026-08-31 dirs), not Stage 0, so on these 7 prompts the two sweeps' activations and
stored labels agree at every unit. c3's readable counts equal the source's.

**Per step** (primary: c2 at 0–32, c3 from 64; F1 mean / median p; F12 raw value, baseline):

| step | F1 c0 | F1 primary | F12 c0 raw (base +0.35) | F12 c2 raw (base +1.32) | F12 c3 raw |
|---|---|---|---|---|---|
| 0 | +0.01 / 0.21 | −0.20 / 0.21 (c2) | +0.35 | +1.32 | −0.15 (15 records) |
| 16 | −0.12 / 0.08 | **+0.41 / 0.009 (c2)** | +0.33 | +0.44 | −0.06 |
| 32 | −0.48 / 0.0005 | −0.31 / 0.064 (c2); c3 −0.86 / 0.0005 | −0.35 | −0.10 | −0.29 |
| 64 | −0.49 / 0.0005 | −0.54 / 0.0035 | −0.38 | −0.28 | **−0.75** |
| 128 | −0.48 / 0.0005 | −0.51 / 0.0005 | −0.16 | +0.08 | −0.38 |
| 256 | −0.60 / 0.0005 | −0.46 / 0.0055 | −0.05 | −0.10 | −0.27 |
| 512 | −0.33 / 0.0005 | −0.25 / 0.035 | +0.08 | +0.01 | −0.01 |
| 1000 | −0.15 / 0.012 | −0.03 / 0.065 | +0.25 | +0.13 | −0.03 |
| 4000 | −0.01 / 0.013 | −0.02 / 0.14 | +0.21 | +0.25 | +0.17 |
| 16000 | −0.11 / 0.036 | −0.13 / 0.17 | +0.54 | +0.35 | +0.31 |
| 143000 | −0.01 / 0.10 | −0.08 / 0.11 | +0.59 | +0.27 | +0.24 |

| window (steps whose label is…) | c0 | c2 | c3 | primary |
|---|---|---|---|---|
| F1 negative | 32–54000 | 64–512 | 32–512 | 64–512 |
| F12 below baseline | 32–4000 | 8–143000 | 0–143000 | 8–143000 |
| §1.5 parked | 32–4000 | 64–512 | 32–512 | 64–512 |

Labels that agree with c0 (primary vs c0): **F1 9 of 18, F12 10 of 17, §1.5 13 of 17**; every
differing label first changes at c1 (the token rules) or c1c (the centred frame), none at the
definition's own filters (c2a–c3).

- **F1: does not hold by the rule; the strong window is there, the late tail is a power change.**
  On the primary the label is negative at 64–512 (−0.25 to −0.54) and none from 1000 on (median p
  0.065–0.17); c0 under the same rule is negative from 32 to 54000. **The rule reads significance,
  not size:** the published 8-prompt record gives the same long tail (median p 0.005–0.039 at
  1000–54000, means −0.15 to +0.04), so §1.3's "window" was a magnitude reading (published −0.29 to
  −0.49 at 32–512, −0.15 or smaller after) that `design-10.md`'s rule did not encode. **The late
  tail's size is about the same on c3** (−0.02 to −0.13 at 1000–143000, against c0's −0.01 to
  −0.15) and its label drops to none because c3's records are smaller: median 50 members against
  c0's 252 (*corrected after `/challenge-pr` on #147*, finding 1; the first version said the tail
  "goes"). At 32 the primary is c2 (none, −0.31, median p 0.064); c3 alone reads −0.86 on ≤ 34
  readable records. At step 16 stable groups (c2) move *more* than the rest (+0.41).
- **F12: the gap's label is the baseline's.** c2's step-0 value is +1.32 at every β (1.27 / 1.31 /
  1.37): stable step-0 groups are the densest population on the axis in corrected Z. Against it, c3 reads "below" at every step (Δ −2.07 at 64,
  −1.08 at 143000). Each column's own step 0 rises down the ladder (c0 +0.35, c1 +0.91, c1c +0.58,
  c2a +0.70, c2b +0.69, c2 +1.32) while trained values fall (143000: +0.59, +0.92, +0.38, +0.38,
  +0.32, +0.27), so c0's "above baseline from 16000" reverses at c1c, the centred frame. **The raw
  trajectory keeps c0's shape on c3:** members sit below the rest at 32–256 (−0.29 to −0.75, median
  p ≤ 0.043), at the rest at 512–2000, above from 4000 (+0.17 to +0.36); the β = 1, 2, 4 means differ by ≤ 0.16 (most at step 32).
  c3's own step 0 is −0.15 (median p 0.19, 15 records, 1–2 prompts per layer): **on the definition
  the step-0 density confound is not visible** (§1.4's +0.465 was c0's), but 15 records are the
  floor, "a count, not a baseline" (`design-10.md`). *Replaced by §1.18* (Blocked 25 (iv), user
  2026-10-05): against a matched control the definition reads below at 32–256, above from 2000.
- **§1.5: parked, not pinned, at 64–512 on the primary.** With F12 below at every step on c3, the
  parked window is F1's, so it inherits F1's power caveat. On the raw sign instead (members below the rest in Z by more
  than 0.05), it is 32–256 on c3: §1.5's 32–64 holds on both readings, and the raw window ends at
  256 on c3 and on the c0 re-read (−0.05 there; the published 8 prompts ended at 64).
- **Arms:** F12's labels identical to c3's at every step on both arms; F1's differ at 5 (c3_c4,
  negative at 1000, 2000, 32000–143000) and 3 (c3_r2) of 12. **Learned at 143000:** F1 −0.08 / −0.06
  (learned / not), F12 raw +0.43 / +0.09.

**Caveats.** Tier 1; the permutation p is per unit and the merge is a median, not an e-value. 7
prompts, one seed. c3 at 0–32 is too thin to read (primary c2). "Settled at" is post hoc. Z on every
position includes position 0 and the two `\n` tokens in every context sum; only the members − rest
split is on the kept tokens. **Re-run:** `data/p10/reread_r2_2026-10-05/run_r2.sh` from the
worktree root, then `python tools/run/p10_r2_ladder.py --dir <out> --labels <R0 labels> --published
data/analysis`. Tests: `tests/test_p10_r2_ladder.py`, `tests/test_p10_transport.py`,
`tests/test_p10_partition_function.py`.

---

### 1.17 The re-read, R3: A0 under T4 down the ladder — **A0 does not hold: the raw flip (§1.1's "~94 % mask") is two tokens per prompt, position 0 and one massive token. Out of the means on c0's own labels, the sweep's raw gap falls from +0.49 to +0.06 and reverses from 16000 on; c0's late "learned residual" goes with them. Under T4 the sweep-pooled raw gap is ≤ 0 in every column, and where a step has a flip the mask explains under 0.4 of it from 1000 on. On the definition a residual beyond the mask and beyond position (members against the rest in the same position bins) is a window, +0.05 to +0.09 at 2000–16000, gone from 32000; never significant per unit**

**What ran** (`design-10.md` "Order" R3). `p10_attention_baseline.py --labels <R0 source>` reads
all 12 columns on one load of each run's attention (`--old-partition` reads the stored labels; one
or the other, else it refuses). c0 and c0f run the published `measure_layer` unchanged. From c1 on,
**T4**: the columns of the prompt's T1–T2 positions (position 0 and the token set's massive token,
one per prompt: `\n` in `hdbscan_code` / `latex_monograph`, the first `.` in the prose; unit 2's
`token_sets.json`, sha `b1eaa3ab`, checked) are dropped and rows renormalised
(`core.parking.t4_attention`); the mask baseline is the content-free one under the same rule
(`t4_received_baseline`, closed form checked in `tools/math_checks/causal_mask_attention_baseline.py`
§5 and against the explicit matrix in `tests/test_core_parking.py`). Means and nulls are on the
column's domain (the kept tokens), position bias in the prompt's own n − 1. One generator per unit
(step, prompt, layer), the same in every column. `tools/run/p10_r3_ladder.py` applies the rule
(its docstring): **gap** = rest − members (A0's published sign); sweep **mask share** 1 − corrected
/ raw, ≥ 0.9 or < 0.9, **no flip** where the raw gap is ≤ 0; per step **residual** iff corrected gap
≥ 0.05 (placed; checked first on the published record, where it gives 2000–4000 and "persists", as
§1.1 reads it, `LESSONS.md` 6); **appears** = the interval before the first residual step;
**persists** iff residual at every step after. Judged on the primary against **c1** (T4 changes
the statistic). Significance beside, never in a label.

**Inputs.** R0's label source (`summary.json` md5 `d9d41708`), 7 v1 passages × 18 steps, L1–23
(L24 has no block above it, as published). Code at this PR (base `5b58411`). Output
`data/p10/reread_r3_2026-10-05/` (`a0.json` md5 `4b2ec6ab`, `ladder.json` `09df92da`,
`sink_split.json` `5fef0bed`; 11 MB), 5 min on 14 processes.

**Check, passed.** c0 against the published record (`data/analysis/p10_row_a0.json`, the 2026-08-31
WDS sweep, 8 prompts) by run-dir name and layer: **2,891 of 2,891 units identical** in all seven
per-unit values. c0 on the 7 prompts reads as §1.1 does: sweep share **0.96** (≥ 0.9), residual
appears 2000–4000 and persists.

**Which half of c0 → c1 removes the flip** (`tools/run/p10_r3_sink_split.py`, c0's own labels,
no permutations; gap rest − members, raw / corrected):

| step | all positions (c0) | T1–T2 out of the means | out, and T4 |
|---|---|---|---|
| 0 | +0.14 / +0.003 | +0.12 / +0.003 | +0.12 / +0.003 |
| 256 | +0.17 / −0.085 | +0.15 / −0.085 | +0.16 / −0.085 |
| 2000 | +0.07 / +0.024 | +0.06 / +0.030 | +0.06 / +0.047 |
| 4000 | **+0.74 / +0.154** | +0.10 / +0.027 | +0.16 / +0.072 |
| 16000 | +1.10 / +0.133 | −0.08 / −0.054 | −0.02 / −0.008 |
| 143000 | **+1.58 / +0.105** | −0.24 / −0.150 | −0.16 / −0.082 |
| sweep | **+0.49 / +0.018** | +0.06 / −0.045 | +0.09 / −0.027 |

Both T1–T2 tokens are noise in 42 % of c0's units. Up to 2000 the two tokens move the raw gap by
≤ 0.02 and the corrected gap not at all: §1.1's "entirely mask at initialisation" stands. From 4000,
where §1.1 found the flip at its largest and the residual, both are these two tokens; T4's
renormalisation changes little beside taking them out.

**Per step** (primary: c2 at 0–32, c3 from 64; corrected gap (raw gap)):

| step | c0 | c1 | c2 | primary | primary median p |
|---|---|---|---|---|---|
| 0 | +0.00 (+0.14) | +0.00 (−0.52) | +0.00 (−1.18) | (c2) | 0.36 |
| 256 | −0.09 (+0.17) | +0.01 (+0.07) | −0.03 (−0.18) | −0.08 (−0.03) | 0.96 |
| 512 | −0.19 (+0.02) | +0.06 (+0.22) | −0.04 (−0.13) | −0.08 (−0.10) | 0.85 |
| 1000 | −0.10 (+0.02) | +0.22 (+0.21) | +0.03 (−0.14) | +0.02 (+0.02) | 0.45 |
| 2000 | +0.02 (+0.07) | +0.39 (+0.50) | +0.08 (−0.01) | **+0.07** (+0.11) | 0.34 |
| 4000 | +0.15 (+0.74) | +0.24 (+0.14) | +0.10 (+0.03) | **+0.08** (+0.05) | 0.28 |
| 16000 | +0.13 (+1.10) | +0.09 (−0.25) | +0.10 (−0.07) | **+0.10** (−0.06) | 0.35 |
| 143000 | +0.10 (+1.58) | −0.04 (−0.44) | +0.05 (−0.21) | **+0.11** (−0.14) | 0.29 |

| label | c0 | c1 | primary | holds (primary = c1) |
|---|---|---|---|---|
| sweep share | 0.96, ≥ 0.9 | no flip (raw −0.02) | no flip (raw −0.48) | same |
| residual appears | 2000–4000 | 256–512 | 1000–2000 | **no** |
| persists to 143000 | yes | no (none from 32000) | yes | **no** |

Per-step residual labels: 13 of 18 agree with c1. The five that differ first change at c1c (512,
1000: the centred frame), c2a (32000), c2 (54000) and c3 (143000).

- **The flip.** The share label reads the sweep pooled over training (as §1.1 did), which
  `aggregate`'s own docstring warns against; per step there are flips (*corrected after
  `/challenge-pr` on #148, finding 1*; the first version said "no column has a flip"). c1's raw gap
  is positive at 9 of 18 steps: the mask explains 0.98–1.00 of it at 8–32, 0.75–0.88 at 64–512,
  0.22 at 2000 (+0.50 raw), and less than none at 1000 and 4000. The primary's is positive only at
  1000–4000 (+0.02 to +0.11; shares 0.36 or below), and its pooled −0.48 is mostly c2's steps 0–32
  (−1.18; stable step-0 groups sit early, position bias −0.23). c3 alone is positive at 0–16
  (+0.05 to +0.21, share ≥ 0.96, on too few records to be primary). §1.1's "~94 % mask" was a share
  of a gap that two tokens per prompt carried from 4000.
- **The residual on the definition is mostly position after 16000** (*added after `/challenge-pr`
  on #148, finding 2*). The mask correction divides out uniform attention only, so a trained
  model's own position profile stays in it, and from 8000 the definition's members get *more* raw
  attention than the rest while sitting earlier. `tools/run/p10_r3_position_bins.py` (sizes only)
  reads the corrected gap inside 8 equal-count position bins of the domain (placed), members
  against the rest at the same positions (`position_bins.json`, md5 `c3891a72`):

  | corrected gap, pooled / binned | 2000 | 4000 | 8000 | 16000 | 32000 | 54000 | 143000 |
  |---|---|---|---|---|---|---|---|
  | c0 | +0.02 / +0.02 | +0.15 / +0.16 | +0.12 / +0.12 | +0.13 / +0.13 | +0.13 / +0.12 | +0.12 / +0.11 | +0.11 / +0.09 |
  | c1 | +0.39 / +0.32 | +0.24 / +0.14 | +0.22 / +0.07 | +0.09 / −0.09 | +0.03 / −0.16 | −0.01 / −0.20 | −0.05 / −0.21 |
  | c3 | +0.07 / +0.09 | +0.08 / +0.09 | +0.12 / +0.06 | +0.10 / +0.05 | +0.12 / +0.00 | +0.10 / −0.00 | +0.11 / +0.01 |

  On c3 the binned residual is a window, +0.05 to +0.09 at 2000–16000, ≤ 0.014 from 32000: by the
  rule on binned values, residual appears 1000–2000 and does **not** persist, at floors 0.03, 0.05
  and 0.075. c0's residual is not position (binned ≈ pooled); it is the two tokens (split table
  above). c1's large 1000–2000 gap (+0.39 at 2000, not position) is shipped HDBSCAN on the
  uncentred kept tokens; its label drops at 1000 in c1c, the frame column (c2 pooled: +0.03 / +0.08 at 1000 / 2000).
  Not significant per unit: median p 0.28–0.39 from 2000, merged E 2.7 over c3's sweep (2.2 on
  c0; rejection at 20), and the permutation null does not hold position either.
- **The 0.05 floor** (*finding 3*): "A0 does not hold" is the same at every floor from 0.024 to
  0.105 (where c0 reproduces the published labels). The primary's pooled "appears" moves with it
  (1000–2000 up to 0.06, 2000–4000 at 0.075, 4000–8000 from 0.09), so that interval is not a
  finding; the binned one above is steadier.
- **Arms** agree with c3 at all 12 steps read on c3. **Learned at 143000:** pooled corrected gap
  +0.18 on learned groups (79 units), +0.04 on the rest (108), but binned −0.05 and +0.01: the
  learned groups' gap is their position (the first version read it as "the residual sits on
  learned groups").

**Caveats.** Tier 1; the per-unit p is a permutation p and the merge is the mean. 7 prompts, one
seed. The 0.05 floor and the 0.9 bar are placed. The split table is sizes only, on c0's labels,
not a re-read. T4's content-free baseline is uniform causal attention through the rule, not a model
of where a trained network sends the sink's mass. **Re-run:**
`data/p10/reread_r3_2026-10-05/run_r3.sh` from the worktree root, then `python
tools/run/p10_r3_ladder.py --record <out>/a0.json --labels <R0 labels> --published
data/analysis/p10_row_a0.json` and `python tools/run/p10_r3_sink_split.py --labels <R0 labels>
--out <out>/sink_split.json --jobs 14`, and `p10_r3_position_bins.py` the same way
(`<out>/position_bins.json`). Tests: `tests/test_p10_attention_baseline.py`,
`tests/test_p10_r3_ladder.py`, `tests/test_core_parking.py`.

### 1.18 The re-read, R2m: F12 against a matched control — **on the definition (c3), members are less dense than the same tokens were at init at 32–256, as dense at 512–1000, and denser from 2000 (+0.12 to +0.27, 6–7 of 7 prompts; sign p 0.016 at 4000, 8000, 16000, 54000, 0.125 at the rest); c2, the primary at 8–32, already reads below from 8; c3's members were not dense at init (control −0.08 to +0.13 from 256 on), so R2's "below at every step" was c2's step-0 baseline; §1.5's parked window on the primary is 64–256**

**What ran** (`design-10.md` "R2m", rule fixed before any control output was read; `STATE.md`
Blocked 25 (iv), user 2026-10-05). `p10_partition_function.py --activations-step 0` scores
each column's labels at step s on step 0's activations of the same prompt (`matched_runs`
refuses unless `tokens.txt` matches); everything else is R2's (statistic, β grid, unit
generator, domain). `tools/run/p10_r2m_ladder.py` pairs every R2 unit with its control
(refuses an unpaired unit, and any Δ ≠ 0 at step 0: none), labels the mean matched Δ below / as /
above control at ±0.05, with the raw sign (Blocked 25 (ii)) and the control beside; §1.5 = R2's F1
negative ∧ F12m below. *Added after `/challenge-pr` on #149 (finding 3), beside and not a label:*
a two-sided sign-test p over the 7 prompts (`sign_p`; a prompt at Δ = 0 has no sign; 0.016 is
7 of 7, 0.125 is 6 of 7).

**Inputs.** The R0 label source (`summary.json` md5 `d9d41708`); R2's records
(`data/p10/reread_r2_2026-10-05/`, unchanged); 7 v1 passages × 18 steps; 12 columns. Output
`data/p10/reread_r2m_2026-10-05/` (12 records + `ladder.json` md5 `9300a087`, 12 MB), 11 min on
11 processes at one BLAS thread each. Code at this PR (base `f8672a8`).

**Per step** (Δ = trained − control, mean over units; prompts with mean Δ < 0, of 7):

| step | c0 Δ (trained, control) | primary | primary Δ (trained, control) | prompts Δ<0 | label |
|---|---|---|---|---|---|
| 0–4 | 0.00 (+0.35) | c2 | ≤ 0.01 (+1.32) | — | as |
| 8 | +0.07 (+0.35, +0.28) | c2 | −0.22 (+1.14, +1.36) | 7 | below |
| 16 | +0.12 (+0.33, +0.20) | c2 | −0.88 (+0.44, +1.33) | 7 | below |
| 32 | −0.57 (−0.35, +0.22) | c2 | −0.99 (−0.10, +0.89) | 7 | below |
| 64 | −0.64 (−0.38, +0.25) | c3 | −0.84 (−0.75, +0.10) | 7 | below |
| 128 | −0.39 (−0.16, +0.23) | c3 | −0.44 (−0.38, +0.06) | 7 | below |
| 256 | −0.23 (−0.05, +0.18) | c3 | −0.19 (−0.27, −0.08) | 6 | below |
| 512 | −0.09 (+0.08, +0.17) | c3 | +0.04 (−0.01, −0.06) | 1 | as |
| 1000 | +0.01 (+0.25, +0.23) | c3 | +0.01 (−0.03, −0.03) | 4 | as |
| 2000 | +0.06 (+0.25, +0.19) | c3 | +0.12 (+0.06, −0.05) | 1 | above |
| 4000 | +0.13 (+0.21, +0.09) | c3 | +0.18 (+0.17, −0.02) | 0 | above |
| 16000 | +0.41 (+0.54, +0.13) | c3 | +0.27 (+0.31, +0.04) | 0 | above |
| 143000 | +0.46 (+0.59, +0.12) | c3 | +0.18 (+0.24, +0.06) | 1 | above |

| window (steps whose label is…) | c0 | c2 | c3 | primary |
|---|---|---|---|---|
| F12m below control | 32–512 | 8–256 | 32–256 | 8–256 |
| F12 raw below the rest | 32–256 | 32, 64, 256 | 0–256 (thin at 0–32) | 32–256 |
| §1.5 parked | 32–512 | 64–256 | 32–256 | 64–256 |

Labels that agree with c0 (primary vs c0): **F12m 14 of 17, raw sign 15 of 17, §1.5 15 of 17.**
F12m differs at 8 and 16 (c0 above, c2 below; changes at c1c, the centred frame) and at 512 (c0
below, c3 as; settles at c2); §1.5 differs at 32 (c2's F1 is none there) and 512. **Two of
F12m's three are c2's** (*added after `/challenge-pr` on #149, finding 1*): c3 itself reads above
its control at 8 and 16 (+0.05 on 30 units, +0.12 on 72; 2 of 5 and 0 of 5 prompts below), as
c0 does, so **c3 against c0 agrees at 16 of 17, differing only at 512**, and the definition's
own below-window is 32–256 (−0.68 at 32, 7 of 7 prompts, on ≤ 34 readable records).

- **The density confound, on the definition, is the baseline's, not the tokens'.** The control
  (members' tokens on init activations) is +0.89 to +1.36 on c2 at 0–32, where c2's members are
  step-0-like groups, but **−0.08 to +0.13 on c3 from 256 on** (median control p 0.17–0.25; +0.10
  and +0.06 at 64–128, p 0.35), so
  the tokens training puts in c3 were not denser at init. c0's control is +0.09 to +0.35 at every
  step: part of the old partition's raw sign is token-level density present at init (§1.4).
- **The late "above" is training's.** From 2000, c3's members are denser than the same tokens at
  init by +0.12 to +0.27, in 6–7 of 7 prompts at every step (sign p 0.016 at 4000, 8000, 16000,
  54000; 0.125 at 2000, 32000, 143000, so the window is weakest at its first and last steps). On c0
  the crossover is **between 1000–2000 (this control) and 8000–16000 (§1.4, its step-0 baseline)**:
  the two bracket the selection effect from either side (next bullet).
- **What the control does not remove** (*added after `/challenge-pr` on #149, finding 2*): members
  are chosen by closeness at step s, and Z is a density, so a member set is denser than the rest
  partly by selection. At step 0 the control equals the trained value and holds that selection in
  full; later it holds it only as far as the members' tokens stay close at init, so what it
  subtracts changes along the trajectory. On c3 this is smaller (its own step 0 is −0.15, 15
  records). The reviewer's position checks on c3 (states unit-norm; position 0 out: Δ +0.10 to
  +0.24 late; each token's own term out: +0.26 to +0.40; members' mean position within ~15 tokens
  of the rest's) say the late "above" is not R3's position mechanism; they are the review's, not
  re-run here.
- **Learned at 143000:** Δ +0.37 (learned) against +0.07 (not), so the late excess is mostly the
  learned groups'.
- **Arms:** c3_r2 identical to c3 on every row; c3_c4 differs at 512 (below) and 1000 (above),
  and is parked at 512.

**Caveats.** Tier 1; the only per-step test is the sign test over 7 prompts (minimum p 0.016);
the units within a prompt are not independent. c3 at 0–32 is thin (10–34 readable records), so the primary there is
c2, whose members are a different population (step-0-like stable groups); the "below" at 8–32 is
c2's. The control holds tokens and positions, not context: Z at init is computed from init
activations everywhere, so a Δ is training's change in those positions' density, not in their
neighbours'. No norm-matched random twin; one init. **Re-run:**
`data/p10/reread_r2m_2026-10-05/run_r2m.sh` from the worktree root, then `python
tools/run/p10_r2m_ladder.py --dir <out> --r2 <R2 out> --labels <R0 labels>`. Tests:
`tests/test_p10_r2m_ladder.py`, `tests/test_p10_partition_function.py` (incl. that step s's
labels are scored on step 0's run, *after `/challenge-pr` on #149, finding 4*).

### 1.19 R5c: 5c's flip on `gpt2-large` with the sink out — **does not survive. On this random arm it was never trained-specific: with position 0 in, random weights give the same raw gap (+1.52 against trained +1.59; trained above random in 11 of 21 prompts). With position 0 out of the means, trained's raw gap is −0.03 (7 of 21 positive) and random's stays +1.44, all of it causal mask. The one trained-specific part, the gap beyond the mask (+0.23, 16 of 21), is position 0: out, −0.02 (9 of 21)**

**What ran** (`design-10.md` "R5c", rule fixed before any output was read; `STATE.md` Blocked
26 (e), user 2026-10-05). `tools/run/p10_r5c_gpt2_sink.py` applies R3's sink split
(`p10_r3_sink_split.run`) to each stored run's own HDBSCAN labels (5c's partition), per
(prompt, layer), with the prompt as the unit (mean over its 36 layers).

**Inputs.** `gpt2-large` `data/phase12/2026-09-19_13-40-48/`, `gpt2-large-random`
`…_15-47-26/` (CLAIM-C's arms; battery v2 `06790b90dcfe`, the 8 v1 prompts, `short_heterogeneous`
and the 12 v2 prompts held out on 410m only; numpy / torch seed 0, so one random draw; the
battery corrected after `/challenge-pr` on #150, finding 4), 21 prompts × 36 layers = 756 units per arm, all readable; per-file sha256 in the
output's `inputs`. The 9-prompt pair (10-51-00 / 11-52-10) is byte-identical on labels and tokens
over its overlap. Output `data/p10/reread_r5c_2026-10-05/r5c.json` (md5 `b16433a1`, 388 KB),
90 s on 6 processes. Code at this PR (base `a1f89b6`).

**T1–T2 is position 0 alone, in every prompt.** At layers 2–32 trained position 0's norm is
25.5–28.5× its layer median (min, median over prompts); no other position exceeds 2.03×, so the
10× bar is not near a decision. In the random arm position 0 is 1.1–1.4×: there it is dropped by
T1, not as a massive token. **Position 0 is unclustered in 756 of 756 trained units** (752 of 756
random): the Parked question's answer is yes, the sink sat in 5c's unclustered population.

| arm (gap = unclustered − clustered enrichment) | trained | random | trained > 0 | trained > random | reading |
|---|---|---|---|---|---|
| `all`, raw (5c as published) | +1.59 | +1.52 | 21 | 11 | does not survive |
| `all`, mask-corrected | +0.23 | +0.00 | 16 (p 0.013) | 16 (p 0.013) | survives |
| **`drop`, raw (primary)** | **−0.03** | **+1.44** | **7** | **4** | **does not survive** |
| `drop`, mask-corrected | −0.02 | +0.00 | 9 | 9 | does not survive |
| `drop+T4`, raw | +0.02 | +1.53 | 7 | 4 | does not survive |
| `drop+T4`, mask-corrected | +0.01 | +0.00 | 11 | 11 | does not survive |

(of 21 prompts; one-sided sign test.)

- **5c's sign flip is not reproduced even with the sink in.** `all`'s enrichments: trained
  unclustered 2.18×, clustered 0.61× (5c: ~1.6×, ~0.5×, same order); random 2.50× and 0.98×,
  not "near parity or clustered-favored". Random's gap is entirely mask (corrected +0.004; +0.004
  pooled, +0.004 in R3's position bins): its unclustered tokens sit early, where a causal mask
  routes attention. 5c's random arm cannot have been this one: neither `gpt2-large-random` nor
  `albert-base-v2-random` could load through `run_1` before 2026-09-17 (`e191d77`; the handler
  skipped the model and the sweep finished without it). So **both of 5c's random arms have no
  recorded run**, and the disagreement is not resolved here. *(ALBERT added after `/challenge-pr`
  on #150, finding 1.)*
- **What is trained-specific is the gap beyond the mask, and it is position 0.** With it in, the
  corrected gap is +0.23 against random's +0.00 (16 of 21 both ways); out, −0.02 (pooled) and
  −0.016 within position bins, 9 of 21. As on 410m (§1.17), where the trained part was position 0
  and one massive token.
- **By depth, `drop` raw (thirds of 12 layers):** trained +0.00, −0.09, +0.01; random +1.08,
  +1.67, +1.57. No third holds a trained flip once position 0 is out.
- **Does not control:** token frequency (`archive/p5c_unclustered/lit-5c.md` §1); a random arm
  matched in norm (this one is HF's default re-init); ALBERT (no run survives; Parked in
  `handoff-10.md`). One HDBSCAN partition (`min_cluster_size=2`), as 5c read: not 1d's
  definition, which would need gpt2-large's own label source.

Re-run: `python tools/run/p10_r5c_gpt2_sink.py --trained <…_13-40-48> --random <…_15-47-26>
--out <file> --jobs 6` with `METS_DATA` set. Tests: `tests/test_p10_r5c_gpt2_sink.py`.

### 1.20 R6: the cross-checkpoint matcher — **built; between adjacent checkpoints from 4000 to 54000, 56–67 % of the definition's groups (c3) survive into the next step (51 % over the long last step), mostly with changed members (median Jaccard 0.75–0.83, identical 22–30 %). Few of c3's births and deaths are new groups (from 4000, 14–49 per boundary): the group is in c2a, either unchanged and failing or passing a filter (332–388) or split or merged by c2a (169–313). No 143000 c3 group traces an unbroken chain back past 256 and 89 % start after 2000, yet chains last longer than independent breaks would give (11.5 % reach 2000 against 3.9 %). The old partition's 17 % of 143000 clusters back to step 0 sit off the definition's positions: the same call on the kept positions (c1) has none**

**What ran** (`design-10.md` "R6", rule fixed before any matcher output was read; `STATE.md`
Blocked 26 (b), user 2026-10-05). `tools/run/p10_r6_matcher.py` links each step's groups to the
next step's at the same (prompt, layer) with `merge_tree.link_layer_pair` (containment ≥ 0.5;
components stable / split / merge / tangle / birth / death), on columns c0, c1, c1c, c2a, c2,
c3 (c1 and c1c added after `/challenge-pr` on #151, finding 2; the other four columns reproduce
the first run exactly). No forward pass.

**Inputs.** R0's label source `data/p10/reread_r0_2026-10-05/labels/` (summary sha256
`28498b12`); 7 v1 passages × L1–24 × 18 steps (17 boundaries); every record read, none refused;
each column's domain identical at every step of a prompt (checked; the run refuses otherwise).
Output `data/p10/reread_r6_2026-10-05/r6.json` (md5 `8a956856`; the first run, before the
review, kept as `r6_v1_620e9f7.json`), ~1 min on 14 processes.
Null: 200 draws, seed (0, prompt index, layer). Code at this PR (base `86bd460`).

**First check passes:** c2a at 0 → 2, stable share 0.9995 (bar 0.9); 1,925 of 1,929 stable links
identical. *Corrected at reading:* the rule called 0 → 2 **and 2 → 4** the matcher's floor; 2 → 4
already moves (c2a stable 0.86, 82–89 % per prompt; R0's c1 count goes 997 → 903 there), so only
0 → 2 is a floor.

**Per boundary, pooled over 168 (prompt, layer) chains.** Stable = share of the earlier step's
groups whose component is 1–1; death = share with no link; J = the stable links' Jaccard (median;
share identical); c3's births + deaths by the same id's fate in c2a's matching: **kept** (c2a
1–1: the group persisted and passed or failed a filter), **restr.** (c2a split, merged or tangled
it), **new** (no c2a link). *Kept and restructured split after `/challenge-pr` on #151, finding
1: the first version called both "filter flips".*

| from → to | c3 groups | c3 stable | c3 death | c3 J (med; ident) | c3 flips kept / restr. / new | c2a stable | c2a merge | c2a J (med; ident) | c1 stable | c0 stable |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 → 2 | 62 → 61 | 0.97 | 0.03 | 1.00; 1.00 | 3 / 0 / 0 | 1.00 | 0.00 | 1.00; 0.99 | 0.87 | 0.94 |
| 2 → 4 | 61 → 63 | 0.64 | 0.36 | 1.00; 0.92 | 39 / 6 / 1 | 0.86 | 0.06 | 1.00; 0.72 | 0.41 | 0.89 |
| 4 → 8 | 63 → 55 | 0.29 | 0.71 | 1.00; 0.72 | 55 / 25 / 2 | 0.67 | 0.13 | 0.83; 0.44 | 0.20 | 0.84 |
| 8 → 16 | 55 → 96 | 0.22 | 0.78 | 0.88; 0.33 | 74 / 39 / 14 | 0.54 | 0.13 | 0.67; 0.28 | 0.18 | 0.81 |
| 16 → 32 | 96 → 67 | 0.06 | 0.94 | 0.30; 0.00 | 56 / 37 / 58 | 0.21 | 0.16 | 0.43; 0.19 | 0.16 | 0.78 |
| 32 → 64 | 67 → 248 | 0.36 | 0.63 | 0.40; 0.08 | 115 / 64 / 85 | 0.41 | 0.19 | 0.42; 0.15 | 0.18 | 0.79 |
| 64 → 128 | 248 → 307 | 0.35 | 0.62 | 0.65; 0.06 | 136 / 121 / 102 | 0.44 | 0.13 | 0.54; 0.12 | 0.29 | 0.77 |
| 128 → 256 | 307 → 326 | 0.33 | 0.66 | 0.67; 0.10 | 257 / 124 / 44 | 0.54 | 0.19 | 0.64; 0.20 | 0.43 | 0.74 |
| 256 → 512 | 326 → 598 | 0.40 | 0.55 | 0.62; 0.28 | 252 / 236 / 142 | 0.45 | 0.20 | 0.60; 0.20 | 0.28 | 0.59 |
| 512 → 1000 | 598 → 670 | 0.39 | 0.54 | 0.52; 0.08 | 267 / 273 / 166 | 0.37 | **0.34** | 0.56; 0.15 | 0.34 | 0.64 |
| 1000 → 2000 | 670 → 817 | 0.44 | 0.48 | 0.57; 0.08 | 284 / 414 / 79 | 0.43 | **0.30** | 0.60; 0.18 | 0.39 | 0.64 |
| 2000 → 4000 | 817 → 849 | 0.50 | 0.43 | 0.67; 0.15 | 388 / 285 / 72 | 0.55 | 0.22 | 0.67; 0.23 | 0.42 | 0.66 |
| 4000 → 8000 | 849 → 872 | 0.56 | 0.36 | 0.75; 0.22 | 344 / 268 / 19 | 0.57 | 0.23 | 0.75; 0.33 | 0.35 | 0.68 |
| 8000 → 16000 | 872 → 932 | 0.62 | 0.33 | 0.78; 0.24 | 367 / 217 / 31 | 0.65 | 0.16 | 0.80; 0.36 | 0.37 | 0.68 |
| 16000 → 32000 | 932 → 967 | 0.67 | 0.30 | 0.80; 0.26 | 388 / 169 / 32 | 0.68 | 0.14 | 0.80; 0.37 | 0.40 | 0.71 |
| 32000 → 54000 | 967 → 934 | 0.64 | 0.32 | 0.83; 0.30 | 384 / 197 / 14 | 0.69 | 0.16 | 0.83; 0.41 | 0.44 | 0.73 |
| 54000 → 143000 | 934 → 810 | 0.51 | 0.44 | 0.80; 0.28 | 332 / 313 / 49 | 0.55 | 0.24 | 0.80; 0.40 | 0.46 | 0.70 |

**Lineage origin of the groups at 143000** (cumulative share whose unbroken stable chain starts at
or before the step; c3 on its own links and, by id, on c2a's). In brackets, *added after
`/challenge-pr` on #151, finding 3*: the share if every boundary broke chains independently at
its own pooled rate (the product of stable components / later groups over the boundaries
crossed; a baseline, not a null):

| column (groups) | ≤ 0 | ≤ 256 | ≤ 2000 | ≤ 16000 | ≤ 54000 |
|---|---|---|---|---|---|
| c0, every position (7161) | 0.168 (0.006) | 0.217 (0.032) | 0.376 (0.128) | 0.531 (0.381) | 0.711 (0.711) |
| c1, kept positions, c0's call on float64 (1596) | 0.000 (0.000) | 0.007 (0.000) | 0.075 (0.006) | 0.183 (0.084) | 0.415 (0.415) |
| c1c (3031) | 0.000 (0.000) | 0.011 (0.000) | 0.081 (0.013) | 0.245 (0.138) | 0.512 (0.512) |
| c2a (2243) | 0.000 (0.000) | 0.021 (0.003) | 0.140 (0.053) | 0.383 (0.282) | 0.617 (0.617) |
| c3, own links (810) | 0.000 (0.000) | 0.007 (0.001) | 0.115 (0.039) | 0.351 (0.251) | 0.594 (0.594) |
| c3, by id on c2a (810) | 0.000 | 0.021 | 0.173 | 0.443 | 0.668 |

- **The null is weak, as expected for small groups:** every boundary's stable count beats all
  200 permuted chains in every column (p = 1/201, the floor); c3's draws average 0.2–30 stable
  links against 6–620 observed. It rules out chance overlap and nothing more.
- **Few of c3's births and deaths are new groups.** From 4000 on, 14–49 per boundary have no c2a
  link; of the rest, 51–70 % are the same group unchanged in c2a passing or failing a filter, and
  the others ride a split or merge in c2a (at 54000 → 143000, 332 against 313; at 1000 → 2000 the
  restructured are the majority, 414 against 284). At 32–1000 new / gone is a larger share
  (44–166 per boundary), as c2a forms. On c2a itself, groups survive at 0.55–0.69 per boundary
  from 2000.
- **Chains last longer than independent breaks give** (lineage table, brackets): on c3, 11.5 %
  reach back to 2000 against 3.9 % expected, 35 % to 16000 against 25 %; on c2a 14.0 % against
  5.3 %. A group that survived one boundary is more likely to survive the next. "No lineage past
  256" stands as an absolute; "young" does not, without the baseline.
- **c0's long lineages are off the definition's positions** (finding 2). c1 is c0's call
  (`HDBSCAN(min_cluster_size=2)`) on float64 over the kept positions only, and none of its 1,596
  groups at 143000 traces back to step 0, against c0's 1,204 of 7,161. Precision alone moves c0
  little (c0 → c0f identical in 2,924 of 3,024 records, §1.14), so the difference is the positions
  c0 adds: position 0, repeats and the first delimiter. *The reviewer's probe:* none of the 1,204
  lies wholly inside the kept set, about 164 would by chance, and they sit in early layers.
- **Survival means changed members.** A stable link at 4000–54000 keeps a median 75–83 % of its
  union; 22–30 % (c3) and 33–41 % (c2a) are identical sets. Over many steps this compounds: the lineage table.
- **c2a's merges peak at 512 → 2000** (0.30–0.34 of groups absorbed), the coarsening window of
  F1 (`status-10.md` §1.16: 64–512 strong difference, late tail).
- **16 → 32 is a break in every filtered column** (c2a 2020 → 865 groups, stable 0.21; c3 0.06):
  R0's group counts fall there too (§1.14 table). Not explained here.
- **Spread over prompts** (stable share, c3): 0.44–0.78 per prompt at 8000–54000, 0.00–0.71 below
  1000, where several prompts have under 10 c3 groups.
- **Does not:** follow a group across layers, read §1.9–§1.10's drift within lineages (the
  Parked question: from these numbers, adjacent steps keep most groups with changed members, and
  over the whole axis lineages are replaced; which of the two carries the drift is that row's),
  or say why a group changed. One seed, 7 passages, containment 0.5 placed. A lineage ends at
  any split, merge or filter flip, so the lineage table is a lower bound on how long content
  persists.

Re-run: `python tools/run/p10_r6_matcher.py --labels data/p10/reread_r0_2026-10-05/labels --out
<file> --workers 14` with `METS_DATA` set (conda `mets`); it refuses without the label source's
`summary.json`. Tests: `tests/test_p10_r6_matcher.py` (11).

### 1.21 R6w: §1.9–§1.10's drift within lineages — **the drifts measured in the embedding are not carried by replacement: on the definition (c3), from 512 to 143000, the groups entering and leaving at each boundary sit where the persisting ones do, and the persisting groups move, mostly at 512 → 2000. Class beyond a lexical cluster: −0.12 on R1's records, within −0.11. Own-embedding similarity: +0.18, within +0.17. Within-class embedding similarity: +0.15, within +0.12. The same holds on the rule's fixed records, on c2a and on c0. Where the drift happens, groups with identical members move at least as much as changed ones (17 and 11 links), so the drift is consistent with each step's own layer 0 moving under every group; a shift shared by all groups would read this way. Unique-only clusters (`no_copy`) read "within" on R1's records, "both" on the fixed set. `same_class` does not drift (the control). c3's single layers are too thin to read**

**What ran** (`design-10.md` "R6w", rule committed at `1a96524` before any output; `STATE.md`
Blocked 26 (b′), user 2026-10-06). `tools/run/p10_r6w_drift.py`: R1's per-token lifts, each focal
token weighted as R1 aggregates it, each tagged with its group's kind from R6's `link` at every
boundary it borders. Each boundary's change in the weighted mean is split exactly into **within**
(the persisting groups' mean change) and one term per kind of entry and exit, measured against the
persisting groups. On c3 those kinds are restructured, filter flip kept, filter flip restructured,
and new / gone. Per term, the boundaries are summed over the span. No forward pass.

**Inputs.** R0's labels (`data/p10/reread_r0_2026-10-05/labels/`, summary sha256 `28498b12`); R1's
records `data/p10/reread_r1_2026-10-05/{cm,lc}_{c3,c2a,c0}.json`; R6's `r6.json` (md5 `8a956856`).
Records: those readable **with ≥ 1 focal token at every step of the span**. The rule said
"readable"; a record with no focal token has no value, so this is what "the same population on
both boundaries" needs. c3 has 51 records over 512–143000 (L12 5, L24 2) and 39 over 64–512 (L12 3,
L24 0); c2a 132 / 168; c0 160 / 168. Output `data/p10/reread_r6w_2026-10-06/r6w.json` (md5
`e53a1a2f`), 1 min on 8 processes, at `1cbfecb`, runner clean. The first output (`215693d`,
kept as `r6w_v1_215693d.json`) recorded the rule commit `1a96524` as its git, but its runner was
uncommitted (`/challenge-pr` on #152, finding 4). Its fixed-set numbers are identical to the
re-run's.

**First checks, all passed:**
- (a) per-record values equal R1's stored records to 1.0e-15;
- (b) the terms sum to the total within 1e-9 at every boundary and level;
- (c) on identical links the four composition lifts' paired change is exactly 0 (381 links on c3);
- (d) stable components per boundary equal R6's, every column;
- (e) *added after `/challenge-pr` on #152:* on R1's own records (below), the span total equals
  R1's change within 1e-9 at every level and statistic.

**512 → 143000, layer mean** (span sums; "share" = within / total; prompts = those whose within
term has the sign of their own total, of those with |total| ≥ 0.05):

| statistic | column | total | within | restr. | flip kept | flip restr. | new / gone | label (share) | prompts | R1's change |
|---|---|---|---|---|---|---|---|---|---|---|
| CGE40 − kNN40 (class beyond a lexical cluster) | **c3** | −0.192 | −0.184 | +0.010 | +0.009 | −0.034 | +0.008 | **within** (0.96) | 4 of 5 | −0.121 |
| | c2a | −0.102 | −0.159 | +0.055 | | | +0.002 | within (1.57) | 4 of 4 | −0.093 |
| | c0 | −0.189 | −0.217 | +0.028 | | | −0.000 | within (1.15) | 6 of 6 | −0.182 |
| `emb_pct_own` | **c3** | +0.185 | +0.163 | +0.018 | −0.008 | +0.009 | +0.002 | **within** (0.88) | 6 of 6 | +0.184 |
| | c2a | +0.167 | +0.172 | +0.002 | | | −0.008 | within (1.03) | 7 of 7 | +0.166 |
| | c0 | +0.174 | +0.226 | −0.028 | | | −0.024 | within (1.30) | 7 of 7 | +0.177 |
| `emb_given_class` | **c3** | +0.110 | +0.086 | +0.012 | −0.001 | +0.009 | +0.004 | **within** (0.78) | 6 of 6 | +0.148 |
| | c2a | +0.144 | +0.141 | +0.008 | | | −0.004 | within (0.98) | 7 of 7 | +0.143 |
| | c0 | +0.146 | +0.189 | −0.025 | | | −0.019 | within (1.30) | 7 of 7 | +0.150 |
| `no_copy` | **c3** | +0.176 | +0.068 | +0.030 | +0.027 | +0.028 | +0.023 | **both** (0.38) | 3 of 5 | +0.144 |
| `copy_share` | **c3** | −0.063 | +0.018 | −0.017 | −0.034 | −0.018 | −0.012 | **replacement** (−0.29) | 2 of 4 | −0.025 |
| `same_class` | **c3** | −0.029 | −0.022 | +0.019 | −0.006 | −0.029 | +0.010 | no drift | | −0.027 |
| `adjacent` | **c3** | +0.042 | +0.164 | −0.055 | −0.021 | −0.034 | −0.012 | no drift | | +0.050 |

On c2a and c0, `no_copy` reads "replacement" (+0.092) and "no drift" (+0.019), and `copy_share`
"no drift" on both; `same_class` is "no drift" on c2a and "within" on c0 (−0.077).

**On R1's own records** (*added after `/challenge-pr` on #152, finding 2*). Each step reads every
record readable with ≥ 1 focal token there (c3: 111–140 per step, against the fixed set's 51). A
record readable at one end of a boundary only is its own kind, **records**, so the span total is
R1's change exactly (check (e)). c3, layer mean:

| statistic | total (= R1) | within | records | restr. | flip kept | flip restr. | new / gone | label (share) | prompts | fixed set's label |
|---|---|---|---|---|---|---|---|---|---|---|
| CGE40 − kNN40 | −0.121 | −0.112 | +0.021 | −0.011 | −0.005 | −0.015 | +0.002 | **within** (0.93) | 3 of 4 | within |
| `emb_pct_own` | +0.184 | +0.174 | +0.002 | +0.001 | +0.004 | +0.004 | −0.001 | **within** (0.95) | 7 of 7 | within |
| `emb_given_class` | +0.148 | +0.121 | +0.013 | +0.003 | +0.004 | +0.005 | +0.001 | **within** (0.82) | 7 of 7 | within |
| `no_copy` | +0.144 | +0.145 | −0.045 | +0.023 | +0.001 | +0.020 | +0.000 | **within** (1.01) | 4 of 5 | both |
| `copy_share` | −0.025 | −0.037 | +0.034 | −0.012 | −0.003 | −0.002 | −0.006 | no drift | | replacement |
| `same_class` | −0.027 | +0.017 | +0.004 | −0.016 | −0.017 | −0.019 | +0.004 | no drift | | no drift |
| `adjacent` | +0.050 | +0.143 | −0.045 | −0.023 | −0.014 | −0.009 | −0.003 | no drift, **opposing** | | no drift |

c2a and c0 on their own records give the same labels as on their fixed sets at the layer mean,
for all seven statistics. Records entering and leaving barely move the embedding statistics
(≤ 0.021). R1's records also give c3 readings at L12 and L24, but there within and the
replacement kinds have opposite signs in several rows (`r6w.json`, `levels_r1_set`); not read.

**Opposing terms** (*added after `/challenge-pr` on #152, finding 5*: within and the rest both
≥ 0.05 in size with opposite signs; flagged `opposing` in `r6w.json`). At c3's layer mean only
`adjacent`: within +0.164 against −0.122, net "no drift" on both record sets. The labels stay as
the rule fixed them; such a row is a cancellation, not an absence.

**Where on the axis** (c3, layer mean, total / within per boundary): CGE40 − kNN40 −0.106 / −0.097
at 1000 → 2000 and −0.049 / −0.045 at 2000 → 4000, ≤ 0.02 at every other boundary;
`emb_pct_own` +0.074 / +0.074 at 512 → 1000 and +0.073 / +0.069 at 1000 → 2000, then ≤ 0.03 in size.

**Identical against changed links** (c3, fixed set, the mean paired change per stable link,
identical / changed; per boundary *after `/challenge-pr` on #152, finding 3*, because the drift
sits at 512 → 2000):

| boundary | links (ident. / changed) | `emb_pct_own` | `emb_given_class` | CGE40 − kNN40 |
|---|---|---|---|---|
| 512 → 1000 | 17 / 120 | +0.108 / +0.052 | +0.030 / +0.044 | −0.126 / −0.015 |
| 1000 → 2000 | 11 / 167 | +0.092 / +0.056 | +0.067 / +0.051 | −0.142 / −0.123 |
| 2000 → 4000 | 35 / 183 | +0.025 / +0.017 | +0.008 / +0.004 | −0.069 / −0.039 |
| 4000 → 143000 (each of 5) | 51–77 / 164–195 | −0.001 to +0.013 / −0.022 to +0.018 | −0.002 to +0.013 / −0.011 to +0.016 | −0.019 to +0.031 / −0.020 to +0.015 |
| pooled, 8 boundaries | 381 / 1,369 | +0.013 / +0.015 | +0.007 / +0.013 | −0.014 / −0.025 |

c2a and c0, pooled: `emb_pct_own` +0.018 / +0.021 and +0.018 / +0.037; CGE40 − kNN40 −0.016 /
−0.017 and −0.001 / −0.030 (per boundary in `r6w.json`).

- **Replacement does not carry the drift §1.10 read as "trained, mostly what the embedding
  groups"** (wording *changed after `/challenge-pr` on #152, finding 1*; the first version said
  "is a within-lineage change"). At each boundary the entering and leaving groups sit where the
  persisting ones do, so every entry and exit term is ≤ 0.04 and within carries 0.82–0.96 on c3,
  on both record sets and all three columns. What this does **not** show is that lineage matters.
  These statistics are measured in each step's own layer 0. If that frame shifted every group
  alike, the shift would cancel out of the entry and exit terms (they compare groups at the same
  step) and all of it would land in within. So "within" here means the population moved as a
  whole, and the persisting groups with it. It can read "replacement" only if entrants differ
  from the persisting groups at their own step.
- **Consistent with the frame moving under fixed groups.** On a link whose members are identical,
  any change is that layer 0 moving (the rule's construction). At 512 → 1000 and 1000 → 2000, where
  the drift is, identical links move at least as much as changed ones in `emb_pct_own` and CGE40 −
  kNN40, but they are few (17 and 11). The reading this suggests, untested: the embedding comes to
  group what the depth groups already held. The per-link means are not decomposition terms and
  give no share; (b″) would (`handoff-10.md` Parked (R6w)).
- **Unique-only clusters (`no_copy`)** rise "within" on R1's records (+0.145 of +0.144) and "both"
  on the fixed set (0.38 of +0.18). The two record sets disagree, so neither is read. On c2a it is
  replacement (restructured +0.066). Per prompt the within term swings in sign (−0.57 to +0.30,
  fixed set).
- **The control holds:** `same_class` has no span drift on c3 (−0.03), matching R1 (−0.03).
- **The fixed record set changes c3's single layers.** With L12 at 5 records and L24 at 2, four
  c3 labels at L24 differ from R1's (e.g. `no_copy` +0.03 against R1's +0.29), so only the layer
  mean is read on c3; c2a and c0 have 6–7 records per layer. At the mean one label differs:
  `copy_share`'s −0.063 crosses the floor where R1's −0.025 does not, so its "replacement" is the
  fixed set's.
- **64 → 512 (secondary) is not readable on c3.** Its fixed set (39 records) does not reproduce
  R1's change: `same_class` +0.05 against +0.12, CGE40 − kNN40 +0.04 against +0.09. On c0, the
  rise of `same_class` (+0.16) reads "within" (0.67, at the bar), and `copy_share` and `no_copy`
  read "replacement" by new / gone groups (−0.14 / +0.14). In the network's first 512 steps, the
  old partition's copy-group drift is groups replaced.
- **Does not:** test anything (no null; 0.05, 2/3 placed); separate member turnover from the
  frame beyond the per-link split; follow groups across layers. "Within" includes changed members
  (R6: median Jaccard 0.75–0.83). The reference (persisting groups) is one choice (`design-10.md`
  "R6w"). One seed, 7 passages.

Re-run: `data/p10/reread_r6w_2026-10-06/run_r6w.sh` from the worktree root (default BLAS threads,
as R1). It refuses on any first check. Tests: `tests/test_p10_r6w_drift.py` (10).

### 1.22 R6f: R6w's within split into members against frame — **frame on the two embedding-similarity statistics, pooled and per prompt; mixed per prompt on class beyond a lexical cluster. Scored in one fixed layer 0 (step 512's and step 143000's), the pooled members part of the definition's (c3) within is ≤ 0.03 on all three statistics, and the rest is layer 0 moving under the groups, mostly at 512 → 2000. Per prompt the members part is not that small (−0.12 to +0.07 on the two frames' mean), so the pooled 0.03 is partly prompts cancelling. Still, `emb_pct_own` and `emb_given_class` read frame in 5–7 of 7 prompts on both record sets. CGE40 − kNN40 splits (fixed set: 3 frame, 1 both, 1 members, 2 below the floor). So §1.10's "trained, mostly what the embedding groups" reads, for embedding similarity, as the embedding coming to group what the groups held; for class beyond a lexical cluster this does not decide it. c2a reads frame per prompt on all three; c0's class-beyond-lexical is frame-dependent (members about a third)**

**What ran** (`design-10.md` "R6f", rule committed at `6f73b39` before any output; `STATE.md`
Blocked 26 (b″), user 2026-10-06). `tools/run/p10_r6f_frame.py`: every step's focal tokens
re-scored with **frame F's layer-0 Gram** (F = 512, 143000; same prompt, tokens checked) and R6w's
members, pools, weights and kinds unchanged; each R6w term T splits exactly into **members** = T in
frame F and **frame** = T − that. Layer 0 here is the token embedding (GPT-NeoX's rotary positions
add nothing there), so "frame" is the embedding matrix training under fixed groups. No forward pass.

**Inputs.** R0's labels (summary sha256 `28498b12`), R1's records, R6's `r6.json` (md5
`8a956856`), R6w's `r6w.json` (md5 `e53a1a2f`). Span 512 → 143000; c3 51 fixed records (R6w's
set), R1's own records beside. Output `data/p10/reread_r6f_2026-10-06/r6f.json` (md5 `bae452e6`),
3 min on 8 processes, at `269e88b`, runner clean. The first output (`6d068d3`, kept as
`r6f_v1_6d068d3.json`) stored per-prompt labels only; its span terms and shares are identical to
the re-run's, which adds per-prompt values (`/challenge-pr` on #153, finding 1).

**First checks, all passed:** (a) own-frame per-record values equal R1's to 1.0e-15; (a′) in frame
143000, each record's `emb_pct_own` equals R1's frozen-frame `emb_pct` to 4.4e-16; (b) at step F,
frame F's values equal the own frame's exactly; (c) on identical stable links the three
statistics' paired change in a fixed frame is exactly 0 (381 links on c3); (d) R6's stable counts;
(e) the own-frame span terms equal `r6w.json`'s within 1e-9, both record sets, every column.

**c3, layer mean, 512 → 143000, fixed set** (span sums of within; share = members / within; prompts
= per-prompt labels members / both / frame among those with |within| ≥ 0.05):

| statistic | within (R6w) | F = 512: members / frame (share) | prompts | F = 143000: members / frame (share) | prompts | label | Shapley |
|---|---|---|---|---|---|---|---|
| `emb_pct_own` | +0.163 | −0.009 / +0.173 (−0.06) | 0 / 0 / 7 | +0.010 / +0.154 (+0.06) | 2 / 2 / 3 | **frame** | 0.00 |
| `emb_given_class` | +0.086 | −0.013 / +0.099 (−0.15) | 0 / 0 / 7 | −0.004 / +0.090 (−0.04) | 2 / 3 / 2 | **frame** | −0.09 |
| CGE40 − kNN40 | −0.184 | −0.012 / −0.172 (+0.07) | 2 / 2 / 1 | −0.030 / −0.154 (+0.16) | 1 / 1 / 3 | **frame** | +0.12 |

**Per prompt, on the two frames' mean** (*added after `/challenge-pr` on #153, findings 1–2*: each
fixed frame favours its own step's groups, members mostly negative in frame 512 and positive in
143000, so the per-frame prompt columns above are not support; label = members part of the
two-frame mean against the prompt's own within; opposing = members and frame both ≥ 0.05 with
opposite signs):

| c3, statistic | record set | prompts' within | prompts' members (mean of frames) | members / both / frame / no drift | opposing |
|---|---|---|---|---|---|
| `emb_pct_own` | fixed | +0.11 to +0.30 | −0.12 to +0.07 | 0 / 1 / 6 / 0 | 2 |
| | R1's | +0.06 to +0.25 | −0.06 to +0.03 | 0 / 0 / 7 / 0 | 2 |
| `emb_given_class` | fixed | +0.06 to +0.29 | −0.11 to +0.07 | 0 / 2 / 5 / 0 | 1 |
| | R1's | +0.06 to +0.24 | −0.06 to +0.04 | 0 / 0 / 7 / 0 | 1 |
| CGE40 − kNN40 | fixed | −0.27 to +0.08 | −0.11 to +0.13 | 1 / 1 / 3 / 2 | 2 |
| | R1's | −0.26 to +0.11 | −0.07 to +0.14 | 2 / 1 / 3 / 1 | 0 |

c2a per prompt: frame in 6 of 6 drifting prompts on `emb_pct_own` and `emb_given_class`, both sets;
CGE40 − kNN40 6 of 6 (fixed), 4 frame / 1 both of 5 (R1's). c0: frame in 7 of 7 on the first two;
CGE40 − kNN40 1 / 2 / 3 / 1 on both sets.

On R1's own records the c3 labels are the same (shares −0.20 to +0.03; members ≤ 0.023 in size).
**c2a**: frame on all three, both sets (shares −0.19 to +0.24). **c0**: frame on `emb_pct_own` and
`emb_given_class` (shares −0.32 to +0.18), but its members parts are larger (−0.06 at F = 512,
+0.03 at 143000); CGE40 − kNN40 is **frame-dependent** on the fixed set (0.34 both / 0.26 frame) and
frame on R1's (0.32 / 0.26). The total splits the same way (c3 members part of the total ≤ 0.035).

**Where** (c3, fixed set, within per boundary, members / frame): `emb_pct_own` in frame 512,
+0.002 / +0.072 at 512 → 1000 and −0.012 / +0.081 at 1000 → 2000; CGE40 − kNN40 −0.016 / −0.081
at 1000 → 2000. From 4000 on, both parts ≤ 0.03 at every boundary in both frames. Changed stable
links, pooled: members part −0.013 to −0.002 per link in either frame (1,369 links on c3).

- **For embedding similarity, the embedding came to hold the groups.** Summed over boundaries,
  the groups persisting across each boundary change little in a frame that does not move, while in
  each step's own layer 0 they drift by 0.09–0.18; per prompt this holds in 5–7 of 7. It is a sum
  over persisting links, not one lineage followed from 512 (89 % of 143000's lineages start after
  2000, §1.20; wording *corrected after `/challenge-pr` on #153, finding 3*). R6w's identical
  links (whose whole change is frame by construction) were the visible edge of this.
- **For class beyond a lexical cluster, undecided.** Pooled it reads frame, but per prompt the
  members part runs −0.11 to +0.13 against withins of −0.27 to +0.08, and prompts split. This is
  the statistic §1.10's "lexical or not" turns on, so §1.22 does not say the groups did or did not
  become lexical.
- **The two frames differ by the interaction** (share at 512 minus share at 143000: −0.10 to
  −0.12 on c3), never enough to change a pooled label on c3 or c2a. Each frame favours its own
  step's groups, so per-prompt labels are read on the two frames' mean (table above).
- **On the old partition (c0) a third of the class-beyond-lexical drift is membership**: its
  groups did change toward what a fixed embedding calls "class beyond lexical" (−0.07 / −0.06
  members). The definition's filters remove that part.
- **Does not:** test anything (no null; 0.05, 2/3, 1/3 placed); say which frame is right; read
  before 512 (c3's 64 → 512 is not readable, R6w), L12 / L24, or the composition lifts (no frame);
  say why the embedding moved (gradient from the depth groups, or from unigram statistics, `design-10.md`
  Parked n-gram control). One seed, 7 passages.

Re-run: `data/p10/reread_r6f_2026-10-06/run_r6f.sh` from the worktree root (default BLAS threads,
as R1). It refuses on any first check. Tests: `tests/test_p10_r6f_frame.py` (13).

### 1.23 R7: the context-shuffle test — **the label depends on the bar, and most of the definition's groups that clear chance break under a token shuffle. From 512, on each group's own floor (the rule's yardstick) the step label is mixed: 39 % of c3's group-layer records survive with their token alone at 512, 48–61 % after; 31–39 % break under a full token shuffle. On the fixed bar 0.5 it reads context at every step (token-alone 0.21–0.31). Among groups whose own floor clears its chance level (54–68 % of records), breaking under a shuffle is the largest share (0.46–0.59) and token-alone 0.26–0.45; the floors below chance come out token-alone 68–91 %, and they lift the own-floor share. Deeper groups survive alone less (from 2000: L1–8 0.62–0.74, L17–24 0.34–0.46, own floor). Before 512 no shuffle moves any group (survival 0.94–0.99 at every block size): the model starts using order between 256 and 1000. Two limits on the labels: the 2-token `alone` input moves states even at init (cosine 0.74 at step 0, where a full shuffle leaves 0.99), so failing alone is not by itself "needs its context"; and breaking under a shuffle includes scrambling damage (11–24 % of token-alone groups also break). At 512, groups that break under a shuffle are as same-class as token-alone ones (0.83 against 0.86, own floor), so §1.10's class grouping there is not only a per-token feature**
*Title and bullets rewritten after `/challenge-pr` on #154 (findings 1–3): the first headline gave the own-floor label alone; the split by floor is new in `r7.json`, the rule's fields unchanged.*

**What ran** (`design-10.md` "R7", rule committed at `9949ed9` before any shuffled pass; `STATE.md`
Blocked 26 (c), user 2026-10-06). `tools/run/p10_r7_shuffle.py`: per (step, passage), the passage
as read (`orig`), its offsets 1 … n−1 block-shuffled (b = 64, 16, 4, 1; 5 permutations each, the
same at every step; offset 0 fixed), and each kept token `alone` as [offset 0, token]; in each, the
same kept tokens clustered (centred, level-set size 2, all groups), and each c2 group of R0 (c3 a
subset) scored by best-match Jaccard against its own unit 1 floor `J0` (median over the 5
permutations). **Token-borne** = survives `alone`; **bag-borne** = fails `alone`, survives b = 1;
**order-borne** = fails both. 22 forward passes per (step, passage), CPU.

**Inputs.** R0's labels and unit 1 records (`data/p10/reread_r0_2026-10-05/`; per-step label sha
in each record's `meta`); Stage 0 index sha `b013ab4e371936ed`; 7 v1 passages × 18 steps = 126
records, `data/p10/reread_r7_2026-10-06/records/`; reading `r7.json` (md5 `2bfedf3e`; the first
reading, `r7_v1_3a1de2a.json`, md5 `572cea82`, has every field but the split by floor, identical).
Runner at `233d67e`; ~17 s per (step, passage), 40 min in all.

**First checks, all passed:** (a) `orig` against Stage 0, max 2.9e-7 (tolerance 1e-5); (b) `orig`'s
groups are R0's c2a member sets at every layer (0 refused of 3,024) and R0's members are unit 1's;
(c) every shuffle a permutation with offset 0 fixed, tokens at their mapped positions; (d) `alone`'s
offset 1 against `orig`'s position 1, max 1.1e-5. *Departure at the gate:* (d)'s tolerance was
borrowed from (a) at 1e-5 and refused `latex_monograph` at step 143000 (1.06e-5); an unbatched
2-token pass is 1.5e-5 from the passage's pass there, so the gap is float32 sequence-length noise.
(d) now uses 1e-4 (`design-10.md` "R7"). Steps 0–512 are at ≤ 1.3e-7. T2 drops under shuffles: 0
before 1000, up to 240 token-conditions per passage at 143000 (`camus_letranger`).

**c3 (c2 before 64, where c3 is not readable), pooled over prompts and L1–24, own floor:**

| step | col | n | token / bag / order | label | survival b64 / b16 / b4 / b1 / alone | token share, fixed bar 0.5 | J0 < chance |
|---|---|---|---|---|---|---|---|
| 0 | c2 | 520 | 107 / 173 / 240 | context | 0.51 / 0.49 / 0.49 / 0.51 / 0.21 | 0.00 (c3) | 52 / 62 (c3) |
| 2–16 | c2 | 505–527 | 103–117 / 144–181 / 214–248 | context | 0.47–0.58 at every b / 0.20–0.23 | 0.00–0.02 | |
| 32 | c2 | 349 | 60 / 92 / 197 | context | 0.39 / 0.40 / 0.32 / 0.41 / 0.17 | 0.09 | |
| 64 | c3 | 248 | 140 / 102 / 6 | mixed | 0.97 / 0.99 / 0.98 / 0.98 / 0.56 | 0.38 | 100 |
| 128 | c3 | 307 | 133 / 157 / 17 | mixed | 0.94 / 0.95 / 0.96 / 0.94 / 0.43 | 0.19 | 110 |
| 256 | c3 | 326 | 94 / 213 / 19 | context | 0.94 / 0.93 / 0.96 / 0.94 / 0.29 | 0.09 | 100 |
| 512 | c3 | 598 | 235 / 157 / 206 | mixed | 0.94 / 0.84 / 0.70 / 0.61 / 0.39 | 0.23 | 190 |
| 1000 | c3 | 670 | 343 / 98 / 229 | mixed | 0.91 / 0.82 / 0.69 / 0.55 / 0.51 | 0.21 | 307 |
| 2000 | c3 | 817 | 390 / 125 / 302 | mixed | 0.91 / 0.77 / 0.62 / 0.53 / 0.48 | 0.24 | 307 |
| 4000 | c3 | 849 | 491 / 59 / 299 | mixed | 0.92 / 0.78 / 0.66 / 0.56 / 0.58 | 0.29 | 331 |
| 8000 | c3 | 872 | 463 / 71 / 338 | mixed | 0.92 / 0.80 / 0.63 / 0.54 / 0.53 | 0.25 | 328 |
| 16000 | c3 | 932 | 532 / 73 / 327 | mixed | 0.93 / 0.84 / 0.67 / 0.55 / 0.57 | 0.28 | 372 |
| 32000 | c3 | 967 | 516 / 100 / 351 | mixed | 0.94 / 0.85 / 0.68 / 0.54 / 0.53 | 0.23 | 368 |
| 54000 | c3 | 934 | 484 / 98 / 352 | mixed | 0.95 / 0.80 / 0.63 / 0.52 / 0.52 | 0.24 | 360 |
| 143000 | c3 | 810 | 498 / 58 / 254 | mixed | 0.93 / 0.82 / 0.69 / 0.54 / 0.61 | 0.31 | 309 |

c2 beside, from 512: token share 0.33 (512), 0.45–0.59 (1000–143000), label context at 512, mixed
after. Step 0's c2 baseline: 0.21 token-borne. Step 0's c3 floor (62 records) has 52 with `J0` below
chance: its groups are near-chance to begin with, as unit 1 found.

**Beside** (c3, from 512): per band, token share L1–8 / L9–16 / L17–24: 0.42 / 0.37 / 0.40 at 512,
0.62–0.74 / 0.49–0.59 / 0.34–0.46 from 2000. Per prompt (≥ 5 records): mixed in 3–6 of 7, token in
0–3, context in 0–2 at every step. Token-borne groups that break under b = 1: 25 at 512, 63–118
from 1000 (11–24 % of token-borne groups: a scrambled context breaks what no context keeps). Split
by floor (`by_floor`), from 512: `J0` at or above chance, n 363–599, token / bag / order
0.26–0.45 / 0.07–0.28 / 0.46–0.59; `J0` below chance, n 190–372, token-borne 0.68–0.91. Same-class share of
member pairs, token / bag / order: 0.86 / 0.88 / 0.83 at 512; from 2000, 0.79–0.86 / 0.82–0.86 /
0.67–0.73. Self-similarity (centred cosine to `orig`, median over records, members / rest): b = 1
0.97–0.99 to 256, 0.82 / 0.80 at 512, 0.47–0.59 from 1000; `alone` 0.49–0.81, members ≈ rest
throughout.

- **The model starts using its context's order between 256 and 1000.** Before 512 every group
  survives every shuffle and a full shuffle leaves each token's state at cosine ≥ 0.97 to its
  original; at 512 the dose–response appears (0.94 → 0.61 from b = 64 to 1) and by 1000 a full shuffle
  moves every token (0.58). From 1000 the curve barely changes. This fits Pythia's unigram-first stage
  (`lit-10.md` §16 row 3) and puts the change in the window where R6f found the embedding moving
  (512 → 2000, §1.22).
- **A token-only account is ruled out for a large part of the groups, and how large depends on the
  bar.** From 512, 31–39 % break under a full token shuffle on their own floor, 0.46–0.59 among
  floors that clear chance, 0.54–0.69 on the fixed bar. "Mixed" is the own-floor reading; the
  stricter readings lean to context. The floor check (`handoff-10.md` Parked (R7)) decides which
  bar the definition should use; R7's shares are not to be quoted in a later row before it.
- **Breaking under a shuffle is not only using order.** 11–24 % of token-alone groups also break
  under b = 1, so a scrambled context breaks some groups that need none; "order-borne" is read as
  "breaks under a token shuffle", which includes that damage.
- **Failing `alone` is not only needing context.** At step 0 a full shuffle leaves states at 0.99
  and `alone` moves them to 0.74; at 64–256, groups survive every shuffle yet 44–71 % fail `alone`.
  The 2-token input changes the geometry by itself, so "bag-borne" (fails `alone`, survives b = 1)
  mixes needing the other tokens present with that. Separating them needs an arm with a growing
  number of the passage's own tokens as context (not run).
- **Token-borne is front-loaded in depth.** L1–8 groups are mostly token-borne from 2000, L17–24
  mostly not. This agrees with early layers building tokens into words (`lit-10.md` §17 row 3).
- **For §1.10's class question at 512 (the Parked question):** order-borne and token-borne groups are
  equally same-class there (0.83, 0.86), so the class grouping at 512 is not only a per-token feature.
  From 2000, order-borne groups are less same-class (0.67–0.73 against 0.79–0.86). Class is
  orthographic: neither reading makes it semantic.
- **The own floor is lenient.** 32–46 % of c3's groups from 512 have `J0` below the chance level of a
  random same-size set; on the fixed bar the token share halves. The labels use the yardstick "moves"
  used; the fixed-bar row is the stricter reading.
- **Does not:** say what a group carries (token-borne ≠ lexical, order-borne ≠ semantic); control
  position in `alone` (every token at position 1 beside the sink; a token-borne miss can be position
  1, not context); keep words whole at b = 1 (Parked in `handoff-10.md`); test anything (no null; the
  2/3 and 1/3 thresholds placed). One seed, 7 passages.

Re-run: `data/p10/reread_r7_2026-10-06/run_r7.sh <steps>` from the worktree root (resumable; gate
512 and 143000 first). It refuses a (step, passage) on any first check. Tests:
`tests/test_p10_r7_shuffle.py` (12).

### 1.24 R8: the own-floor check on "moves" — **at the bar, not resolved by it: under a chance-aware bar (every EOD condition's best Jaccard ≥ max(`J0`, the 95 % chance level of a random same-size set, a P = 0 proxy)) c3 keeps 0.87–0.91 of its records at 64–1000, prompt-bootstrap intervals 0.77–0.97 straddling the placed 0.90, and one passage (`camus_letranger`) carries 64–256 below it; from 2000 it keeps 0.93–0.97 (intervals 0.87–0.99). What holds: step 0's floor halves (62 → 31; at init a random set clears the median group's `J0` in one condition 66–74 % of the time), and the drop is about twice as large at 64–1000 as after. Most groups whose `J0` is below chance (35–52 % of c3's records from 32) still pass, intact. Which set the rows read is the user's (Blocked 27)**

**What.** `design-10.md` "R8" (rule fixed before any chance level was computed; Blocked 26 (f),
user 2026-10-06). `tools/run/p10_r8_floor.py`: per (step, passage, layer), centred, size 2, a
chance level `Jc` per group size from 2000 random same-size sets of the kept offsets, scored by
best-match Jaccard against the P = 0 partition; c3c = c2 groups whose unit 1 class is still
`moves` when every EOD condition's J must reach max(`J0`, `Jc`). No forward pass, 8 min CPU.

**Inputs.** R0's labels (sha over the 18 step files in `r8.json`'s `meta`) and unit 1 records
(`data/p10/reread_r0_2026-10-05/`); output `data/p10/reread_r8_2026-10-06/r8.json` (md5
`95d915ec`), run on `fc1ab92` plus this PR's tool. **First checks, all passed:** the stored P = 0
groups are R0's c2a at every layer; the recomputed c2 and c3 are R0's; c3's totals are R0's (step
0: 62, 143000: 810). Beside: R7's 20-draw flag agrees with `J0` < `Jc` on 8,224 of 8,734 records.

**c3's group-layer records, pooled over prompts and L1–24:**

| step | c3 | c3c | keep | `J0` < `Jc` (share) | of those dropped | median share of random sets ≥ `J0` | `Jc` (median) |
|---|---|---|---|---|---|---|---|
| 0 | 62 | 31 | 0.50 | 55 (0.89) | 31 | 0.73 | 0.20 |
| 2 / 4 / 8 / 16 | 61 / 63 / 55 / 96 | 30 / 31 / 29 / 58 | 0.49–0.60 | 0.83–0.90 | 26–38 | 0.66–0.74 | 0.20 |
| 32 | 67 | 56 | 0.84 | 30 (0.45) | 11 | 0.005 | 0.18 |
| **64** | 248 | 223 | **0.90** (0.899) | 108 (0.44) | 25 | 0.000 | 0.17 |
| **128** | 307 | 268 | **0.87** | 135 (0.44) | 39 | 0.006 | 0.18 |
| **256** | 326 | 288 | **0.88** | 125 (0.38) | 38 | 0.002 | 0.19 |
| 512 | 598 | 545 | 0.91 | 211 (0.35) | 53 | 0.000 | 0.19 |
| **1000** | 670 | 595 | **0.89** | 349 (0.52) | 75 | 0.047 | 0.20 |
| 2000 | 817 | 757 | 0.93 | 351 (0.43) | 60 | 0.003 | 0.20 |
| 4000–54000 | 849–967 | 812–931 | 0.95–0.96 | 0.42–0.47 | 36–43 | 0.005–0.016 | 0.20–0.21 |
| 143000 | 810 | 789 | 0.97 | 364 (0.45) | 21 | 0.010 | 0.21 |

**Reading.**
- **By the letter of the placed rule c3 fails** (four primary steps below 0.90, lowest 0.87 at
  128; 64 misses by one record, 223 of 248), **but 7 prompts cannot resolve the bar** (*after
  `/challenge-pr` on #155, finding 1*). Bootstrapping prompts (5,000 draws), the 95 % interval of
  keep is 0.79–0.96 (64), 0.78–0.93 (128), 0.77–0.95 (256), 0.80–0.97 (512), 0.79–0.95 (1000),
  0.87–0.96 (2000), 0.91–0.99 (4000–54000), 0.95–0.99 (143000). Per prompt keep runs 0.29–1.0.
  Without `camus_letranger` (keep 0.29–0.65 at 64–256) those three steps keep 0.906–0.918; 1000
  stays 0.888. A rule needing 0.90 at all 12 steps would likely fail at a true share near 0.93
  too. So the reading is: the drop is ~10 % at 64–1000 and 3–7 % from 2000, where F1's and F12's
  windows are.
- **At init, "moves" is mostly chance.** Steps 0–16 keep about half: for the median c3 group a
  random set clears `J0` in one condition 66–74 % of the time. Unit 1's "trained groups move, step
  0's do not" stands, and c3c widens it (step 0 31 against 789 at 143000).
- **A floor below chance is not a chance pass.** Of the 35–52 % of records whose `J0` is below
  chance from 32, 6–25 % drop: most of those groups come through every preamble at J well above
  `Jc`. R7's "lenient floor" matters for R7's labels, much less for "moves". (*A check, not a
  finding (finding 4):* every dropped record has `J0` < `Jc` by construction, since only those
  groups get a higher bar. The dropped are not a random sample, so a re-read on c3c can shift
  small effects at any step, not only at 64–1000 (finding 3).)
- c3's groups are almost all larger than 2 (size-2 groups are ≤ 3 records at any step): the
  definition's "size 2" is `min_cluster_size`, not the groups' size.
- Band and prompt splits are in `r8.json`; from 64 no band keeps less than 0.76.

**Does not.** Use the real P > 0 partitions: unit 1 stored their group count `k`, not labels, so
P = 0's partition stands in. They agree in the median (`k` ratio 1.0) but not everywhere (p10 0.29,
p90 1.4, over 23,328 condition-cells), so `Jc` is a proxy **of unmeasured error**: `Jc` rises as a
partition gets finer (≈ 0.19 → 0.40 in the reviewer's toy, finding 2) and 64 hangs on one record,
so the exact check (unit 1's P > 0 passes re-run with labels kept) can flip the rule's letter. Ask whether `J0` (a placed 10th percentile) is the right
yardstick. Test anything. One seed, 7 passages.

Re-run: `data/p10/reread_r8_2026-10-06/run_r8.sh [--steps …]` from the worktree root. Tests:
`tests/test_p10_r8_floor.py` (13).

*The exact check has run (§1.25): the proxy was accurate, and the drop holds at 128 and 1000.*

### 1.25 R8x: the exact check — **the drop at 64–1000 holds by the rule's letter: with each moved passage's own partition in place of R8's proxy, the chance-aware set (c3x) keeps 0.876 of c3 at step 128 and 0.893 at 1000, below the placed 0.90; 64, 256 and 512 clear it (0.927, 0.911, 0.921), and from 2000 it keeps 0.93–0.98. The proxy was close: its chance level is exact in the median, within ±0.03–0.05 (p10–p90), and c3c and c3x differ on ≤ 11 records per step. So R8's picture stands: a drop at 64–1000 that is there but whose size 7 prompts do not pin (point 7–12 % at 128 and 1000, intervals 5–21 %; pooled over 64–1000 c3x keeps 0.905, clearing the bar), 2–7 % after, and at init "moves" is mostly chance**

**What.** `design-10.md` "R8x" (rule `ced45f5`, before any P > 0 label was written; Blocked 27
(c), user 2026-10-08). `tools/run/p10_r8x_exact.py` (`a0af469`): unit 1's EOD-join P > 0 passes re-run in
R0's environment (CPU, float32, 14 threads), each condition's partition of R0's kept offsets
(centred, size 2) recomputed and written; per condition a chance level `Jc` from 2000 random
same-size sets against **that** partition; c3x = c2 groups whose class is still `moves` when each
EOD condition's J ≥ max(`J0`, its `Jc`). R8's proxy recomputed beside (c3c). 972 forward passes (6 EOD conditions for
the three passages that are also preamble sources, 9 for the other four; × 18 steps), ~50 min
CPU. *Corrected after `/challenge-pr` on #163 (finding 5): this line first said 1,080.*

**Inputs.** R0's labels and unit 1 records (`data/p10/reread_r0_2026-10-05/`); output
`data/p10/reread_r8x_2026-10-08/` (`labels/`: each condition's partition per (step, passage,
layer); `rows/`; `r8x.json`, md5 `8c8bdb91`, whose `meta` names the input paths, R0's labels hash
`0d6da9cb` (R8's) and the run's git `a0af469` and environment; `run.log`). **First checks, all passed:** R8's three
(P = 0 groups are R0's c2a, recomputed c2 and c3 are R0's); every condition's ids and start are
unit 1's; at all 126 (step, passage) × 24 layers × 6–9 conditions the recomputed partition
reproduces unit 1's stored group count and every stored best Jaccard exactly (none refused);
step 64 opened and checked populated before the batch. The recomputed c3c equals R8's at every
step.

**c3's group-layer records, pooled over prompts and L1–24** (bootstrap: 7 prompts, 5,000 draws):

| step | c3 | c3c (R8) | c3x | keep c3c | **keep c3x** | c3x 95 % interval | c3c only / c3x only | `Jc` error p10 / p90 | \|error\| > 0.05 |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 62 | 31 | 29 | 0.50 | 0.47 | 0.34–0.64 | 2 / 0 | −0.05 / +0.06 | 0.23 |
| 2 / 4 / 8 / 16 | 61 / 63 / 55 / 96 | 30 / 31 / 29 / 58 | 28 / 33 / 29 / 58 | 0.49–0.60 | 0.46–0.60 | 0.27–0.74 | ≤ 2 / ≤ 3 | | |
| 32 | 67 | 56 | 56 | 0.84 | 0.84 | 0.73–0.94 | 1 / 1 | | |
| 64 | 248 | 223 | 230 | 0.90 | **0.93** | 0.86–0.97 | 2 / 9 | −0.03 / +0.05 | 0.16 |
| **128** | 307 | 268 | 269 | 0.87 | **0.876** | 0.79–0.93 | 2 / 3 | −0.05 / +0.03 | 0.14 |
| 256 | 326 | 288 | 297 | 0.88 | **0.91** | 0.83–0.96 | 1 / 10 | −0.03 / +0.03 | 0.09 |
| 512 | 598 | 545 | 551 | 0.91 | **0.92** | 0.81–0.98 | 2 / 8 | −0.03 / +0.03 | 0.07 |
| **1000** | 670 | 595 | 598 | 0.89 | **0.893** | 0.80–0.95 | 2 / 5 | −0.03 / +0.03 | 0.05 |
| 2000 | 817 | 757 | 757 | 0.93 | 0.93 | 0.87–0.96 | 1 / 1 | −0.02 / +0.02 | 0.04 |
| 4000–54000 | 849–967 | 812–931 | 810–934 | 0.95–0.96 | 0.95–0.97 | 0.90–0.99 | ≤ 2 / ≤ 3 | ±0.02 | 0.03–0.04 |
| 143000 | 810 | 789 | 792 | 0.97 | 0.98 | 0.96–0.99 | 0 / 3 | −0.03 / +0.02 | 0.04 |

`Jc` error = exact − proxy per (c3 record, condition); median 0.000 at every step. The
condition's group count over P = 0's, per (c2 record, condition): median 1.0, p10 0.47, p90 1.25
(103,224; R8's 0.29 / 1.4 counted condition cells, not records).

**Reading.**
- **By the rule, the drop holds** (128 and 1000 below 0.90), so Blocked 27's recommendation applies:
  **(a), c3x as the definition's column, every re-read row run again on it.** The intervals still
  straddle 0.90 at every step 64–1000, so this is the rule's letter, not a resolved share. What is
  resolved is that a drop exists there (every upper bound below 1); its size is not (128: 7–21 %,
  1000: 5–20 %). *Corrected after `/challenge-pr` on #163 (finding 1): the first version called
  the size resolved.*
- **The rule is fragile, and it chooses the headline, not the work** (*after `/challenge-pr` on
  #163, finding 2*). It fires if any one of five steps falls below 0.90. Pooled over 64–1000 c3x
  keeps 1945 / 2149 = 0.905, which clears it. Resampling prompts, the rule fires in 87 % of draws
  on these data, and by the reviewer's simulation about half the time at a true 0.93 everywhere.
  (a) and (b) both put c3x on every re-read row; the verdict decides only which column leads.
- **Step 128's miss is one passage; step 1000's is not** (*corrected after `/challenge-pr` on #163,
  finding 3*; the first version read "not one passage"). Without `camus_letranger`, 128 keeps
  251 / 277 = 0.906 and clears the bar; 1000 keeps 584 / 654 = 0.893, five records short, so
  without that passage the verdict rests on 1000 alone. 1000's drop is L17–24 (0.83), 128's L1–16
  (0.85).
- **The proxy was not the problem.** Exact and proxy chance levels agree in the median at every
  step, and the records they classify differently are ≤ 11 per step, mostly c3x keeping what the
  proxy dropped (64, 256, 512). R8's "proxy of unmeasured error" is now measured: small.
- At init, "moves" is mostly chance: step 0's 62 records keep 29.

**Does not.** Re-examine `J0` (a placed 10th percentile); read the `\n\n` join; re-read any row on
c3x (that is (a)); test anything. Pin the whole P > 0 partition: the reproduction check fixes each
condition's group count and every best Jaccard of a P = 0 group, so a group touching no P = 0
group could in principle differ, and the chance draws use it (*`/challenge-pr` on #163, finding
7*; at the same code, inputs and environment as R0, not expected). One seed, 7 passages.

Re-run: `data/p10/reread_r8x_2026-10-08/run_r8x.sh [--steps …]` from the worktree root (CPU;
resumes; `summary` at the end). Tests: `tests/test_p10_r8x_exact.py` (9).

### 1.26 R9 / R1 on c3x — **R1's reading is unchanged with c3x leading (it held on neither column by `design-10.md`'s "holds"): 15 of 432 labels change from c3, each a value crossing the ±0.05 floor from within 0.04 of it, though single-layer values move by up to 0.07; the quoted claims keep their values to 0.01; on the rules' own cells one label changes (§1.7's trash-collection verdict, "against" at 1000 as well as 2000)**

**What.** `design-10.md` "R9" (rule `85c3e5e`, before any c3x reading; Blocked 27 (a), confirmed by
the user 2026-10-08). `tools/run/p10_label_source.py extend` writes a new source,
`data/p10/reread_r9_2026-10-08/labels/`: R0's step files plus **c3x** per layer (c3 with the groups
R8x does not mark `c3x` moved to the rest) and the learned split at 143000. R1's three readers
(`p10_token_composition`, `p10_comembership`, `p10_lexical_carry`) on all 15 columns of it
(`r1/run_r1.sh`, CPU, BLAS threads at their default as R1, ~45 min under load);
`tools/run/p10_r1_ladder.py --lead c3x --reproduce <R1 dir>` reads them.

**Input.** R0's labels (`data/p10/reread_r0_2026-10-05/labels`), R8x's rows
(`data/p10/reread_r8x_2026-10-08/rows`, `r8x.json` hash in each step file's `meta.extended`); 7 v1
passages, 18 steps, L1–24. *Source regenerated after `/challenge-pr` on #166, finding 3, by
`58939b6`, so its step files name the commit that wrote them (`meta.git`; R0's `ce37e1b` as
`extended.from_git`) and the R8x row files read (`r8x_rows_sha256` `57df438185d0810b`); its labels
equal the first build's in 33,432 of 33,432 (step, passage, layer, column) cells, and R1 was read
again on it, its ladder identical to the first build's in every row (the first build and its
records: `superseded_85c3e5e/`).* **First checks, all passed:** `extend` found R8x marking exactly c3's
groups at every (step, passage, layer), every c3x group a c3 group of R8x's size; the new source's
other columns equal R0's in all 30,408 (step, passage, layer, column) cells (checked by hand on
the first build; `extend` now checks what it writes against the source); c3x's counts are
R8x's (step 0 29, 128 269 / 307 = 0.876, 1000 598 / 670 = 0.893); every c0–c3 record (and c3's arms
and split) read on the new source has R1's summary exactly; the first c3x records were opened
populated (readable 109 / 100 at 64 / 128, the source's) before the rest ran (by hand, not a
committed check).

**Primary.** c2 at steps 0–32 (as R1: c3x is readable on 8–34 of 168 records there), c3x from 64.
Floor: 29 c3x records at step 0 (8 of 168 readable; c3: 62, 15).

| row | primary = c0, all cells (R1 on c3) | rule's own cells (R1) | c3 → c3x labels changed (rule cells) |
|---|---|---|---|
| §1.7 | 39 / 54 (41) | 15 / 18 (16) | 2 of 36 (1) |
| §1.9 | 169 / 255 (170) | 169 / 255 (170); literal 145 (144) | 7 of 180 (7) |
| §1.10 | 230 / 306 (232) | 16 / 18 (16); literal 17 (17) | 6 of 216 (0) |

**The 15 cells that change** (c3 → c3x, value; floor ±0.05, §1.10's levels ±0.05):

| row | quantity, layer, step | c3 | c3x |
|---|---|---|---|
| §1.7 | class contrast, 1000 | 0 (−0.031) | − (−0.067) |
| §1.7 | **verdict, 1000** (rule cell) | unclear | **against** |
| §1.9 | copy_share L12 128 / L24 64 | above (+0.064) / as (+0.030) | as (+0.038) / above (+0.059) |
| §1.9 | no_copy L12 16000 / 54000 | below (−0.072 / −0.056) | as (−0.016 / +0.003) |
| §1.9 | adjacent L12 16000 / 54000 | above (+0.083) / as (+0.042) | as (+0.018) / above (+0.069) |
| §1.9 | emb_pct_own L12 128 | below (−0.051) | as (−0.044) |
| §1.10 | emb_given_class L12 128 | below (−0.051) | as (−0.045) |
| §1.10 | emb_cross L24 128 / 1000 | above (+0.062) / as (+0.023) | as (+0.040) / above (+0.051) |
| §1.10 | CGE40 − kNN40 L12 54000, L24 32000, mean 32000 | 0 (+0.040, +0.042, +0.047) | + (+0.058, +0.056, +0.051) |

**The quoted claims (§1.15), on c3x:** class co-membership (same_class, mean over L1–24) +0.25 /
+0.27 / +0.22 at 512 / 2000 / 143000 (c3 +0.24 / +0.26 / +0.21); step 512's class effect beyond a
matched lexical cluster +0.153 at L12, +0.170 mean (c3 +0.152, +0.164), ~0 trained at L12 (+0.035
at 143000, both); rank does nothing trained (`freq` contrast within ±0.04 from 4000, both). The
class contrast against trash collection is negative from 512 on both columns; the verdict reads
"against" at 1000–2000 on c3x and at 2000 alone on c3.

*Wording corrected after `/challenge-pr` on #166, finding 1: the first text said "R1 holds on
c3x". By `design-10.md`'s "holds" (primary = c0 at every rule cell) R1 held on neither column
(§1.15); what is unchanged is its reading.*

**Size, beside the labels** (*after `/challenge-pr` on #166, finding 2*): |c3x − c3| over the
cells both read on their own column, median / p90 / max: §1.7 0.002 / 0.008 / 0.036 (class at
1000), §1.9 0.003 / 0.027 / 0.067 (same_class L24 at 1000, +0.128 → +0.195), §1.10 0.002 / 0.013 /
0.059 (class_given_emb L24 at 1000). The largest moves are L24 at 1000, where R8x's 1000 drop was
(L17–24); late (16000–54000), where R8x drops only 2–7 %, single values still move up to 0.066
(adjacent L12 at 16000). The three §1.10 label changes all go 0 → + (CGE40 − kNN40 at 32000–54000,
class beyond a lexical cluster), against §1.10's "trained, mostly what the embedding groups"; none
is on that row's rule cells. No null for the c3 → c3x difference was run (the dropped groups are
not random), so these sizes are not tested against what dropping as many random groups would do.

**Reading.** The chance-aware filter drops 2–12 % of c3's records at 64–1000 (R8x), and R1's
labels barely notice: what changes is cells already near a placed floor, in both directions (8 cross
outward, the verdict among them, 7 inward), and no quoted number moves by more than 0.01. So for R1's reading the c3 / c3x
choice is immaterial, though single-layer values are not stable to the floor's width; Blocked 27's question ("which column leads") does not change §1.15's reading.
The one rule-cell change fills 1000 into the "against" window at 2000; it is a −0.031 → −0.067
contrast, two placed floors apart only by being near one.

**Does not.** Re-read R2–R7 on c3x (each its own PR, `design-10.md` "R9"; *`/challenge-pr` on
#166, finding 4: R7, and likely R6w / R6f, could read c3x by filtering their stored per-group c3
records instead of re-running; the user's call on scope*); add a null for the
c3 → c3x difference (the dropped groups are not random: R8x); read the arms on c3x (none built).
7 passages, one seed.

Re-run: `data/p10/reread_r9_2026-10-08/r1/run_r1.sh` from the worktree root (resumes), after
`python tools/run/p10_label_source.py extend --labels <R0 labels> --r8x <R8x dir> --out <dir>/labels`
and `summary --src <dir>/labels`; then `python tools/run/p10_r1_ladder.py --dir <dir>/r1 --labels
<dir>/labels --lead c3x --reproduce <R1 dir> --reproduce-labels <R0 labels>`. Tests:
`tests/test_p10_label_source.py` (c3x extend and refusals), `tests/test_p10_r1_ladder.py` (lead).

### 1.27 R9 / R2 on c3x — **R2's reading is unchanged with c3x leading: no F1, F12-gap or §1.5 label changes from c3 to c3x at any of the 12 steps both read on their own column (64–143000). Only F1's is a measured null: F12's label could not have moved (its Δ is −0.96 to −2.09 against c2's step 0), and with F12 below baseline at every step §1.5 is F1's label renamed. At 64–143000 F1's per-step means move ≤ 0.029 and F12's raw values ≤ 0.073 (both largest at 128–1000, where R8x's drop is). The windows are R2's: F1 negative and §1.5 parked at 64–512 on the primary, F12 below baseline at 8–143000**

**What.** `design-10.md` "R9" (rule `85c3e5e`), row R2. `transport.py` (F1) and
`p10_partition_function.py` (F12) on all 15 columns of the R9 source
(`data/p10/reread_r9_2026-10-08/labels`; `r2/run_r2.sh`, CPU, one BLAS thread per process as
R2, 14 processes, ~15 min); `tools/run/p10_r2_ladder.py --lead c3x --reproduce <R2 dir>` reads
them (`--lead` and `--reproduce` added here, as R1's ladder got in #166).

**Input.** The R9 source (`summary.json` sha256 `5b758a2cd72abef5`); 7 v1 passages, 18 steps,
L1–23 (F1) / L1–24 × β 1, 2, 4 (F12). Output `data/p10/reread_r9_2026-10-08/r2/` (30 records,
`ladder.json` md5 `1d5d75b0`, `ladder.txt` the printed table, 16 MB).

**Defect fixed first** (`9c387d4`, before any run): F1's, F12's and A0's readers checked the steps
of a learned-split column against `LEARNED_SPLIT` (c3's two), so `c3x_learned` / `c3x_unlearned`
would have been asked for all 18 steps and refused. They now take `SPLITS` (all four); a test
fails on the old code for both c3x splits. R1's readers were not affected.

**First checks, all passed:** every c0–c3 record (and c3's arms and split) read on the new source
equals R2's (`data/p10/reread_r2_2026-10-05/`) in its per-step summary, its per-unit rows and its
readable counts (`--reproduce`); c0 against the published records 2,891 of 2,891 F1 and 9,045 of
9,045 F12 units identical, as R2; the first c3x records (F1, F12) were opened before the rest ran:
every unit populated (1,444 / 4,524), step-0 readable 8 of 168, the source's. The edited ladder
with `--lead c3` reproduces R2's own `ladder.json` exactly (md5 `220c972d`, apart from the two new keys).

**Primary.** c2 at steps 0–32 (c3x readable on 8–34 of 168 there), c3x from 64. Floor: 29 c3x
records at step 0 (8 readable; c3: 62, 15).

| row | primary = c0 (R2 on c3) | c3 → c3x labels changed | windows on the primary (R2) |
|---|---|---|---|
| F1 | 9 / 18 (9) | 0 of 12 | negative 64–512 (64–512) |
| F12's gap | 10 / 17 (10) | 0 of 12 | below baseline 8–143000 (8–143000) |
| §1.5 | 13 / 17 (13) | 0 of 12 | parked 64–512 (64–512) |

**Size, beside the labels** (c3 → c3x at 64–143000; at 0–8, read on c2, F1's mean moves up to 0.077 and F12's raw about 0.24, on 8–9 readable records): F1 mean |Δ| median 0.005, max 0.029 (128:
−0.507 → −0.535); median p moves ≤ 0.02, none across 0.05 (512: 0.035 → 0.028; 1000: 0.065 → 0.084).
F12 raw (members − rest, β-pooled) |Δ| median 0.018, max 0.073 (1000: −0.025 → −0.099; 2000:
+0.062 → +0.013; 128: −0.383 → −0.432); from 4000 within 0.03. So dropping R8x's 2–12 % at 64–1000
makes members a little less dense there, and the late "above the rest" is the same. **Learned at
143000:** c3x_learned is c3_learned (F1 −0.079, F12 raw +0.434, identical), not learned F1 −0.059
(c3 −0.064), F12 +0.086 (+0.094). Arms quoted against c3, unchanged from R2.

**Reading.** R2's reading does not depend on the c3 / c3x choice, but only F1's 12 cells test
that: median p near 0.05 at 512 and 1000, and neither crosses. §1.5 adds nothing on these
columns (F12 is below baseline at every step on both, so parked = F1 negative; *after
`/challenge-pr` on #169, finding 2*). For F12's gap it is forced: Δ against c2's step 0 (+1.32) is −0.96 to −2.09 on both columns, so no change of ≤ 0.07
could cross ±0.05. The c3x reading for F12 that could move is R2m's matched control (§1.18), the next row.

**Does not.** Re-read R2m–R7 on c3x (each its own PR); add a null for the c3 → c3x difference
(the dropped groups are not random: R8x); read the arms on c3x. 7 passages, one seed; tier 1.

Re-run: `data/p10/reread_r9_2026-10-08/r2/run_r2.sh` from the worktree root (resumes; every
`data/` path here is the main tree's, `METS_DATA`, so prefix it from a worktree: `/challenge-pr` on #171), then
`python tools/run/p10_r2_ladder.py --dir <dir>/r2 --labels <dir>/labels --lead c3x --published
data/analysis --reproduce data/p10/reread_r2_2026-10-05 --reproduce-labels
data/p10/reread_r0_2026-10-05/labels`. Tests: `tests/test_p10_r2_ladder.py` (lead, reproduce),
`tests/test_p10_partition_function.py` (every learned split at 143000).

### 1.28 R9 / R2m on c3x — **R2m's below windows and its late "above" are unchanged with c3x leading (F12m below control 8–256 on the primary, 32–256 on c3x itself; §1.5 parked 64–256; above control at every step from 2000, +0.12 to +0.28, 6–7 of 7 prompts). One F12m label of 12 changes: 512, as → above control (+0.045 → +0.060, 5 of 7 prompts above, sign p 0.45), so on c3x the above window is 512 and 2000–143000, with 1000 as. §1.5: none. The raw sign beside changes at 1000 (as → below the rest) and 2000 (above → as), R9 / R2's raw moves; the control moves with it (1000: trained −0.074, control −0.054), so the matched Δ moves ≤ 0.02 (median 0.007), against margins of 0.07–0.79 at the steps that set the windows**

**What.** `design-10.md` "R9" (rule `85c3e5e`), row R2m. `p10_partition_function.py
--activations-step 0` on all 15 columns of the R9 source (`data/p10/reread_r9_2026-10-08/r2m/run_r2m.sh`,
CPU, one BLAS thread per process as R2m, 14 processes, ~20 min; c3x first, alone, 4 min);
`tools/run/p10_r2m_ladder.py --lead c3x --reproduce` pairs it with R9 / R2's trained and F1
records (`--lead`, `--reproduce`, `--reproduce-r2` added here, as R1's and R2's ladders got).

**Input.** The R9 source (`summary.json` sha256 `5b758a2cd72abef5`); R9 / R2's records
(`data/p10/reread_r9_2026-10-08/r2/`, unchanged); 7 v1 passages, 18 steps, L1–24 × β 1, 2, 4.
Output `data/p10/reread_r9_2026-10-08/r2m/` (15 records, `ladder.json` md5 `cc25d788`,
`ladder.txt` the printed table, 13 MB).

**First checks, all passed:** every c0–c3 record (control, trained and F1, and c3's arms and
split) read on the new source equals R2m's (`data/p10/reread_r2m_2026-10-05/`, with R2's records
and R0's source) in its per-unit rows, per-step summary and readable counts; the first c3x control was
opened before the rest ran: 4,524 units, as many as the trained record, none empty, the same
readable records, every step-0 Δ exactly 0 (24 units). The edited ladder with `--lead c3`
reproduces R2m's own `ladder.json` exactly (md5 `9300a087`, apart from the three new keys and
the new "F12m above" window).

**Primary.** c2 at steps 0–32, c3x from 64 (R9 / R2's). Floor: 29 c3x records at step 0 (8 readable).

| row | primary = c0 (R2m on c3) | c3 → c3x labels changed | windows on the primary (R2m) |
|---|---|---|---|
| F12m | 14 / 17 (14) | 1 of 12: 512 as → above control | below control 8–256 (8–256); above 512, 2000–143000 (2000–143000) |
| F12 raw (beside) | 14 / 17 (15) | 2 of 12: 1000 as → below rest; 2000 above → as | below the rest 32–256, 1000 (32–256) |
| §1.5 | 15 / 17 (15) | 0 of 12 | parked 64–256 (64–256) |

**Per step, c3 → c3x at 64–143000** (Δ = trained − control; prompts with Δ < 0, of 7): 64 −0.84 →
−0.85 (7, 7); 128 −0.44 → −0.44 (7 → 6); 256 −0.19 → −0.18 (6, 6); 512 +0.04 → +0.06 (1 → 2);
1000 +0.01 → −0.01 (4 → 5); 2000–143000 within 0.01, 0–1 of 7 throughout (sign p 0.016 at
4000–32000 on c3x; c3: 4000–16000 and 54000). Δ |c3x − c3| median 0.007, max 0.020 (1000);
trained median 0.018, max 0.074; control median 0.019, max 0.054 (both at 1000). c3x's control
from 256: −0.11 to +0.11 (c3: −0.08 to +0.13), so c3x's members were not denser at init either.
**Learned at 143000:** c3x_learned is c3_learned (Δ +0.37, identical); not learned +0.06 (c3 +0.07).
Arms quoted against c3, unchanged from R2m.

**Reading.** R2m's below windows and its late "above" do not depend on the c3 / c3x choice. By
the rule, 512 reads above control on c3x, so §1.18's "as dense at 512–1000" becomes **above at
512, as at 1000** on c3x; the change is a value crossing +0.05 from within 0.005 with 2 of 7
prompts below (sign p 0.45), and the design has no tolerance that would let it read "as".
*Margins (after `/challenge-pr` on #170, finding 4):* the c3 Δ's distance to the nearest ±0.05
was 0.005 at 512, 0.04 at 1000, 0.07 at 2000, 0.14 at 256, 0.39–0.79 at 64–128 and 0.13–0.22
from 4000; the largest c3 → c3x shift was 0.02. So only 512 and 1000 could have moved by a shift
of this size, and the cells that set the windows needed 0.07 or more; unlike R9 / R2's F12 gap
(forced), this row tested something only at 512–1000. The raw-sign changes at 1000 and 2000
come from two parts that both move the control with the trained value (1000: −0.054 against
−0.074; 2000: −0.05 against −0.05), so the change is in the tokens, not in what training did to
them (*split after `/challenge-pr` on #170, finding 3*): **units dropped**, 27 at 1000 and 30
at 2000 that have no readable c3x record and were dense both trained and at init (trained +0.35
/ +0.19, control +0.28 / +0.15), taking −0.033 / −0.011 from the trained mean and −0.028 /
−0.017 from the control; and **within the units kept**, the dropped groups' tokens join the
rest (trained −0.040 / −0.038, control −0.026 / −0.036).

**Does not.** Re-read R3–R7 on c3x (each its own PR); add a null for the c3 → c3x difference;
read the arms on c3x. 7 passages, one seed; tier 1; the sign test over 7 prompts is the only
per-step test (minimum p 0.016).

Re-run: `data/p10/reread_r9_2026-10-08/r2m/run_r2m.sh` from the worktree root (resumes; under
`data/`, so not committed: per column it runs `tools/run/p10_partition_function.py --labels
<dir>/labels --column <c> --activations-step 0 --jobs 1 --out <dir>/r2m/f12m_<c>.json` with
`OMP_NUM_THREADS=1` and the env in `STATE.md` "Machine and environments", as §1.18), then
`python tools/run/p10_r2m_ladder.py --dir <dir>/r2m --r2 <dir>/r2 --labels <dir>/labels --lead
c3x --reproduce data/p10/reread_r2m_2026-10-05 --reproduce-r2 data/p10/reread_r2_2026-10-05
--reproduce-labels data/p10/reread_r0_2026-10-05/labels`. Tests: `tests/test_p10_r2m_ladder.py`
(lead, reproduce, the three reproduce flags together).

### 1.29 R9 / R3 on c3x — **A0 does not hold on either column, and by the rule no label changes with c3x leading (sweep share "no flip", residual appears 1000–2000 and persists, on the primary with c3 or c3x leading; 0 of 12 per-step residual labels change at 64–143000). Where the residual starts is not resolved by 7 prompts on either column: at 2000 the pooled gap reads residual in 0.60 of prompt resamples on c3 and 0.52 on c3x, where it clears the 0.05 floor by 0.001 and leaving out any one of 4 prompts flips it; from 4000 on c3x it is 0.81–0.92 (c3 0.70 at 4000). The binned residual beside is still a window, +0.06 to +0.12 at 2000–16000 on c3x (c3 +0.05 to +0.09), ≤ 0.012 from 32000**

**What.** `design-10.md` "R9" (rule `85c3e5e`), row R3. `p10_attention_baseline.py --labels <R9
source>` on all 15 reader columns in one load of each run's attention (`data/p10/reread_r9_2026-10-08/r3/run_r3.sh`,
CPU, one BLAS thread per process, 14 processes, 290 s), then `p10_r3_position_bins.py` with c3x
and its split added (`--columns`, new; ~1 min). `tools/run/p10_r3_ladder.py --lead c3x --reproduce`
reads it. **The shared helper** (`tools/run/p10_r9_lead.py`, `/challenge-pr` on #170, finding 6):
`--lead`, `--reproduce [extra inputs] --reproduce-labels` with the "go together" refusal, the
refusal on a mismatch, and the output header with the lead's floor; R1's, R2's and R2m's ladders
now use it and re-run byte-identical to their stored R9 `ladder.json`s (same commands, §1.26–§1.28).

**Input.** The R9 source (`summary.json` sha256 `5b758a2cd72abef5`), 7 v1 passages × 18 steps,
L1–23. Output `data/p10/reread_r9_2026-10-08/r3/` (`a0.json` md5 `63392d76`, `ladder.json`
`7b7a295d`, `position_bins.json` `ae9f5e6f`, `ladder_log.txt` the printed table; 13 MB).

**First checks, all passed:** every c0–c3 column (and c3's arms and split) equals R3's
(`data/p10/reread_r3_2026-10-05/a0.json`, on R0's source) in readable counts, per-step summary
and per-unit rows; c0 against the published A0 record, 2,891 of 2,891 units identical; the
ladder with c3 leading on the new record equals R3's `ladder.json` in every reading field (only
the provenance keys and the new `lead` / `floor` differ); R3's six position-bin columns reproduce
exactly. c3x opened before reading: 1,444 units over 18 steps (c3 1,525), its learned split 79 / 105.

**Primary.** c2 at 0–32, c3x from 64. Floor: 29 c3x records at step 0 (8 of 168 readable).

| label (rule, against c1) | c1 | primary, c3 leading | primary, c3x leading | c3 / c3x as columns |
|---|---|---|---|---|
| sweep share | no flip | no flip (raw −0.48) | no flip (raw −0.48) | no flip / no flip |
| residual appears | 256–512 | 1000–2000 | 1000–2000 | 1000–2000 / 1000–2000 |
| persists | no | yes | yes | yes / yes |
| per-step residual = c1 | | 13 of 18 | 13 of 18 (first changed at c1c, c2a, c2, c3) | |

**Per step, corrected gap c3 → c3x at 64–143000:** 64 −0.042 → −0.043; 128 −0.042 → −0.044;
256 −0.084 → −0.085; 512 −0.082 → −0.074; 1000 +0.022 → +0.026; **2000 +0.073 → +0.051**;
**4000 +0.080 → +0.111**; 8000 +0.121 → +0.117; 16000 +0.096 → +0.096; 32000 +0.120 → +0.127;
54000 +0.099 → +0.101; 143000 +0.109 → +0.113. Largest moves 2000 and 4000, and they go opposite
ways. At 2000 the 10 units with no readable c3x record sit at +0.004, so dropping them lifts the
gap (+0.006); within the 113 kept units the dropped groups' tokens join the rest, −0.028. At
4000 the 8 dropped units sit at −0.32, and dropping them gives +0.025 of the +0.031.
c3 margins to the 0.05 floor were 0.028 at 1000, 0.023 at 2000, 0.030 at 4000, ≥ 0.046
elsewhere, so 1000, 2000 and 4000 could have moved by a shift of this size, and 2000 nearly did.
**Learned at 143000:** c3x_learned is c3_learned (79 units, pooled +0.18, binned −0.05);
not learned +0.034 (c3 +0.037). Arms quoted against c3, unchanged from R3.

**Binned (position) beside, pooled / binned:** c3x 1000 +0.03 / +0.01; 2000 +0.05 / +0.07; 4000
+0.11 / +0.12; 8000 +0.12 / +0.06; 16000 +0.10 / +0.06; 32000 +0.13 / +0.01; 54000 +0.10 / +0.00;
143000 +0.11 / +0.01. So §1.17's reading stands on c3x: from 32000 the pooled residual is position.
At 2000–16000 there is a window, larger at 4000 than on c3, and on binned values at floor 0.05 it
appears 1000–2000 and does not persist.

**Prompt resamples** (`p10_r3_ladder.prompt_resample`, 2000 seeded draws; leave-one-prompt-out
flips of 7 / P(residual); *added after `/challenge-pr` on #171, finding 1*): c3x 1000 1 / 0.31,
**2000 4 / 0.52**, 4000 0 / 0.89, 8000–143000 0 / 0.81–0.92; c3 1000 1 / 0.30, **2000 1 / 0.60**,
4000 1 / 0.70, 8000–143000 0 / 0.81–0.89; 64–512 0 / 0.00 on both.

**Reading.** By the rule R3's verdict does not depend on the c3 / c3x choice: the flip is gone
under T4 on both columns, and the residual's interval and its persistence are the same labels.
What 7 prompts settle is narrower. No residual at 64–512, and a residual from 8000 (and from 4000
on c3x), are stable under resampling. Whether it starts at 2000 is not settled on either column:
c3 put it there in 0.60 of resamples, and c3x does so in 0.52, clearing the floor by 0.001. So
"appears 1000–2000" is the point reading, and resampling gives it no more support than "2000–4000".
That is the same reading §1.17 gave from the floor, now from the prompts. The binned window clears
the floor at 2000 by 0.017 on c3x.

**Does not.** Re-read the sink split (`p10_r3_sink_split.py`: c0's own labels, not a ladder column)
or R6–R7 (each its own PR); add a null for the c3 → c3x difference. 7 passages, one seed; tier 1;
significance beside only (primary median p 0.28–0.46 from 1000).

Re-run: `data/p10/reread_r9_2026-10-08/r3/run_r3.sh` from the worktree root (under `data/`, so
not committed; the env in `STATE.md` "Machine and environments"). Every `data/` path here is the
**main tree's** (`METS_DATA`; a worktree has no `data/`), so from a worktree prefix them with it
(*after `/challenge-pr` on #171, finding 2*). Then `python
tools/run/p10_r3_ladder.py --record <dir>/r3/a0.json --labels <dir>/labels --lead c3x --published
data/analysis/p10_row_a0.json --reproduce data/p10/reread_r3_2026-10-05/a0.json
--reproduce-labels data/p10/reread_r0_2026-10-05/labels`. Tests: `tests/test_p10_r3_ladder.py`
(lead, c3 → c3x, reproduce, the flags together), `tests/test_p10_r9_lead.py` (the helper).

### 1.30 R9 / R6 on c3x — **the matcher's reading is unchanged with c3x leading: none of §1.20's five headline clauses changes by the rule. From 4000 c3x's stable share is within 0.009 of c3's at every boundary (0.56–0.67 at 4000–54000, 0.52 over the last step), stable links keep a median 75–83 % of their union (identical 22–31 %), new births and deaths are ≤ 7 % of all of them, no 143000 lineage starts before 256 (89 % after 2000), and chains still outlast independent breaks (10.9 % reach 2000 against 3.7 %). Stable shares differ by more than 0.05 only at 2 → 16, where c3x keeps the more stable groups (c3x's step-0 floor is 29 of c3's 62). Of the five clauses only the two on lineage had room to change (after `/challenge-pr` on #172)**

**What ran** (`design-10.md` "R9 / R6", fixed before any c3x matcher output, `a42a477`).
`tools/run/p10_r6_matcher.py --lead c3x`: R6 unchanged, with c3x added as a column (flips and
lineage by id against c2a, as c3) and `clauses` reading the rule's five change conditions on
c3x beside c3. **Re-run, not filtered** (the handoff's *Open* item does not arise for this row):
a kind depends on every group at both steps, so c3's stored links cannot be filtered into
c3x's. No forward pass, 1.5 min on 14 processes.

**Inputs.** R9's label source `data/p10/reread_r9_2026-10-08/labels/` (summary sha256
`5b758a2c`); 7 v1 passages × L1–24 × 18 steps; every record read. Output
`data/p10/reread_r9_2026-10-08/r6/r6.json` (md5 `a9bf59eb`; `git` `a2b18cc`, `runner_dirty`
false), log beside. *After `/challenge-pr` on #172, finding 1:* the first run's record named the
rule commit, which has no `--lead`; the matcher now records `runner_dirty`, and the re-run on a
clean tree equals the first outside `meta` and the split added below. **First checks pass:** c2a at 0 → 2 stable 0.9995 (bar 0.9); c0, c1, c1c, c2a,
c2 and c3 pooled on R9's source equal R6's `r6.json` exactly (every boundary row, both lineage
histograms, the baselines; that record names R0's source by its summary); c3x holds 792
group-layer records at 143000.

**Per boundary** (pooled over 168 chains; columns as §1.20's table: groups, stable, death, the
stable links' Jaccard (median; identical), births + deaths kept / restructured / new):

| from → to | c3 groups | c3 stable | c3 death | c3 J | c3 flips | c3x groups | c3x stable | c3x death | c3x J | c3x flips |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 → 2 | 62 → 61 | 0.97 | 0.03 | 1.00; 1.00 | 3 / 0 / 0 | 29 → 28 | 0.97 | 0.03 | 1.00; 1.00 | 1 / 0 / 0 |
| 2 → 4 | 61 → 63 | 0.64 | 0.36 | 1.00; 0.92 | 39 / 6 / 1 | 28 → 33 | 0.75 | 0.25 | 1.00; 0.95 | 16 / 3 / 0 |
| 4 → 8 | 63 → 55 | 0.29 | 0.71 | 1.00; 0.72 | 55 / 25 / 2 | 33 → 29 | 0.36 | 0.64 | 1.00; 0.67 | 26 / 12 / 0 |
| 8 → 16 | 55 → 96 | 0.22 | 0.78 | 0.88; 0.33 | 74 / 39 / 14 | 29 → 58 | 0.28 | 0.72 | 0.88; 0.25 | 38 / 24 / 9 |
| 16 → 32 | 96 → 67 | 0.06 | 0.94 | 0.30; 0.00 | 56 / 37 / 58 | 58 → 56 | 0.09 | 0.91 | 0.33; 0.00 | 39 / 31 / 34 |
| 32 → 64 | 67 → 248 | 0.36 | 0.63 | 0.40; 0.08 | 115 / 64 / 85 | 56 → 230 | 0.38 | 0.61 | 0.41; 0.05 | 108 / 60 / 73 |
| 64 → 128 | 248 → 307 | 0.35 | 0.62 | 0.65; 0.06 | 136 / 121 / 102 | 230 → 269 | 0.34 | 0.63 | 0.67; 0.05 | 127 / 117 / 82 |
| 128 → 256 | 307 → 326 | 0.33 | 0.66 | 0.67; 0.10 | 257 / 124 / 44 | 269 → 297 | 0.34 | 0.65 | 0.67; 0.09 | 237 / 113 / 29 |
| 256 → 512 | 326 → 598 | 0.40 | 0.55 | 0.62; 0.28 | 252 / 236 / 142 | 297 → 551 | 0.41 | 0.55 | 0.61; 0.28 | 244 / 212 / 122 |
| 512 → 1000 | 598 → 670 | 0.39 | 0.54 | 0.52; 0.08 | 267 / 273 / 166 | 551 → 598 | 0.39 | 0.55 | 0.53; 0.08 | 246 / 250 / 143 |
| 1000 → 2000 | 670 → 817 | 0.44 | 0.48 | 0.57; 0.08 | 284 / 414 / 79 | 598 → 757 | 0.45 | 0.47 | 0.57; 0.08 | 273 / 375 / 63 |
| 2000 → 4000 | 817 → 849 | 0.50 | 0.43 | 0.67; 0.15 | 388 / 285 / 72 | 757 → 810 | 0.52 | 0.42 | 0.67; 0.14 | 386 / 253 / 62 |
| 4000 → 8000 | 849 → 872 | 0.56 | 0.36 | 0.75; 0.22 | 344 / 268 / 19 | 810 → 835 | 0.56 | 0.36 | 0.75; 0.22 | 343 / 252 / 17 |
| 8000 → 16000 | 872 → 932 | 0.62 | 0.33 | 0.78; 0.24 | 367 / 217 / 31 | 835 → 896 | 0.63 | 0.33 | 0.78; 0.23 | 360 / 208 / 30 |
| 16000 → 32000 | 932 → 967 | 0.67 | 0.30 | 0.80; 0.26 | 388 / 169 / 32 | 896 → 934 | 0.67 | 0.30 | 0.80; 0.26 | 389 / 161 / 28 |
| 32000 → 54000 | 967 → 934 | 0.64 | 0.32 | 0.83; 0.30 | 384 / 197 / 14 | 934 → 894 | 0.63 | 0.33 | 0.83; 0.31 | 374 / 197 / 12 |
| 54000 → 143000 | 934 → 810 | 0.51 | 0.44 | 0.80; 0.28 | 332 / 313 / 49 | 894 → 792 | 0.52 | 0.43 | 0.80; 0.27 | 334 / 292 / 46 |

**The five clauses** (the rule's change conditions; `r6.json` `clauses`):

| clause | condition for "changed" | c3 | c3x | changed |
|---|---|---|---|---|
| (i) survival, 4000 → 143000 | \|c3x − c3\| stable > 0.05 at a boundary | — | max 0.009 | no |
| (ii) changed members | median J < 0.5 or identical > 0.5 | J ≥ 0.75, ident ≤ 0.30 | J ≥ 0.75, ident ≤ 0.31 | no |
| (iii) few new, from 4000 | new ≥ ¼ of births + deaths | ≤ 0.071 | ≤ 0.068 | no |
| (iv) none past 256; after 2000 | a lineage before 256; after-2000 share moves > 0.05 | 0; 0.885 | 0; 0.891 | no |
| (v) outlast independence | reach ≤ 2000 not above its baseline | 0.115 vs 0.039 | 0.109 vs 0.037 | no |

Lineage at 143000, cumulative (c3x, 792 groups; independence baseline in brackets): ≤ 256
0.006 (0.001), ≤ 1000 0.053 (0.013), ≤ 2000 0.109 (0.037), ≤ 16000 0.350 (0.245), ≤ 54000
0.585; by id on c2a 0.021 / 0.077 / 0.177 / 0.448 / 0.674 (c3's: §1.20). Per prompt, stable
share at 8000–54000 is 0.44–0.78 on both columns.

**How weak clause (i) was** (*after `/challenge-pr` on #172, finding 2*). From 4000 c3x drops
only 3–5 % of c3's groups, so unless the drops changed the kinds of the groups that stay, (i)
could move by about 0.03 at most, under its 0.05 bar. (ii) and (iii) were as weak (bars far from
the values). Only (iv) and (v) had room to move. **Beside (not a clause):** c3's own stable
share split by whether c3x keeps the earlier group (`c3_by_c3x`, exact, on c3's links):

| from → to | 2 → 4 | 4 → 8 | 8 → 16 | 128 → 256 | 512 → 1000 | 2000 → 4000 | 4000 → 8000 | 16000 → 32000 | 32000 → 54000 | 54000 → 143000 |
|---|---|---|---|---|---|---|---|---|---|---|
| dropped (n; stable) | 33; 0.55 | 30; 0.20 | 26; 0.12 | 38; 0.11 | 47; 0.17 | 60; 0.28 | 39; 0.33 | 36; 0.33 | 33; 0.48 | 40; 0.33 |
| kept (n; stable) | 28; 0.75 | 33; 0.36 | 29; 0.31 | 269; 0.36 | 551; 0.41 | 757; 0.52 | 810; 0.57 | 896; 0.68 | 934; 0.64 | 894; 0.52 |

The groups c3x drops are less stable than the ones it keeps at every boundary from 2 → 4 except
64 → 128 (18 dropped, 0.39 against 0.35), including from 4000 (0.33–0.48 against 0.52–0.68),
where they are too few to move the pooled share. Whether that is because they are chance passes
is not tested here (no null for the difference).

**Reading.** §1.20 reads the same on the definition with c3x leading. From 16 on the two
columns' stable shares differ by ≤ 0.024 at every boundary (≤ 0.013 from 64); at 64–1000, where
R8x's drop is, c3x holds 7–12 % fewer groups and they churn as c3's do. The only differences above 0.05 are at 2 → 4
(0.64 → 0.75), 4 → 8 and 8 → 16, where c3x keeps the more stable of c3's groups (the split
above); §1.24 reads "moves" at init as mostly chance, and c3x halves the step-0 floor (62 → 29),
but that the dropped groups are chance passes is not tested here. Below 32 is the filter's
churn on both columns, as §1.20 said of c3.

**Does not.** Add a null for the c3 → c3x difference; read R6w / R6f / R7 (each its own PR,
and for those the user's call stands: re-run, or filter the stored per-group c3 records,
`handoff-10.md` "R9"). 7 passages, one seed; containment 0.5 and the clause conditions placed;
tier 1.

Re-run: `data/p10/reread_r9_2026-10-08/r6/run_r6.sh` from the worktree root (under `data/`, so
not committed; `data/` paths are the main tree's, `METS_DATA`). It runs `python
tools/run/p10_r6_matcher.py --labels data/p10/reread_r9_2026-10-08/labels --out <file> --lead
c3x --reproduce data/p10/reread_r6_2026-10-05/r6.json --reproduce-labels
data/p10/reread_r0_2026-10-05/labels`. Tests: `tests/test_p10_r6_matcher.py` (22: c3x's
column, each clause firing, the kept / dropped split, reproduce, a record on another source and
a half-given `--reproduce` refuse).

### 1.31 R9 / R6w on c3x — **by the rule §1.21's headline changes in 1 of its 14 cells, at the floor: adjacency on R1's records goes from no drift to within (+0.0495 → +0.0595), where on both columns the persisting groups' rise (+0.14 / +0.16) is opposed by replacement and record turnover. What §1.21 quoted holds: the drifts measured in the embedding are carried by the persisting groups on c3x as on c3 (on R1's records, 512 → 143000, layer mean: class beyond a lexical cluster −0.123, within −0.123; own-embedding similarity +0.185, within +0.165; within-class embedding similarity +0.150, within +0.115; each within 0.012 of c3's), and `same_class` does not drift. 12 of 77 labels change in all: 9 on single layers, which §1.21 did not read (1 on the fixed set, 4 records; 8 on R1's records, 2–7 per step, where within and replacement have opposite signs in several rows), and 2 at 64 → 512 crossing the floor from within 0.004**

**What ran** (`design-10.md` "R9 / R6w", fixed before any c3x R6w output, `67738b6`).
`tools/run/p10_r6w_drift.py --lead c3x`: R6w unchanged, with c3x added as a column (births and
deaths split by c2a's fate, as c3's) and `c3x_vs_c3` listing every cell whose label differs from
c3's. **Re-run, not filtered** (the user, 2026-10-09: "re-running"; settles the handoff's *Open*
item for this row). No forward pass, 1.4 min on 12 processes.

**Inputs.** R9's label source `data/p10/reread_r9_2026-10-08/labels/` (summary sha256
`5b758a2c`), R9's R1 records (`.../r1/`), R9's `r6.json` (md5 `a9bf59eb`); 7 v1 passages × L1–24.
Output `data/p10/reread_r9_2026-10-08/r6w/r6w.json` (md5 `3cf731de`; `git` `793a123`,
`runner_dirty` false), log beside. *After `/challenge-pr` on #173, finding 3:* the first run
(`2b26e0c`, md5 `f12c5975`) skipped a level missing on *either* column; a level missing on one
column only is now a change ("no records"), and the clean re-run gives the same 12 of 77 (the
one skipped level has no records on both). **First checks pass:** (a) every per-record mean on all four
columns equals R9's R1 records (max 1.0e-15); (b) terms sum to the total; (c) identical links
leave the composition lifts unchanged; (d) stable counts equal R9's `r6.json` on all four
columns; (e) R1's own set sums to R1's change; c3, c2a and c0 on R9's source equal R6w's
`r6w.json` exactly (every span's levels on both record sets, paired links, record counts; that
record names R0's source by its summary); c3x has 48 records with a focal token at every step of
512 → 143000 (c3 51) before any span is read.

**The headline's 14 cells** (512 → 143000, layer mean; total, within; label c3 → c3x):

| statistic | fixed records: c3 | c3x | label | R1's records: c3 | c3x | label |
|---|---|---|---|---|---|---|
| `same_class` | −0.029, −0.022 | −0.030, −0.016 | no drift | −0.027, +0.017 | −0.031, +0.005 | no drift |
| `copy_share` | −0.063, +0.018 | −0.060, +0.021 | replacement | −0.025, −0.037 | −0.021, −0.023 | no drift |
| `no_copy` | +0.176, +0.068 | +0.162, +0.062 | both | +0.144, +0.145 | +0.148, +0.121 | within |
| `adjacent` | +0.042, +0.164 | +0.046, +0.183 | no drift | +0.0495, +0.143 | +0.0595, +0.161 | **no drift → within** |
| `emb_pct_own` | +0.185, +0.163 | +0.185, +0.166 | within | +0.184, +0.174 | +0.185, +0.165 | within |
| `emb_given_class` | +0.110, +0.086 | +0.107, +0.084 | within | +0.148, +0.121 | +0.150, +0.115 | within |
| CGE40 − kNN40 | −0.192, −0.184 | −0.199, −0.189 | within | −0.121, −0.112 | −0.123, −0.123 | within |

Layer-mean totals move ≤ 0.014 between the columns at any cell. `adjacent` is `opposing` on both
columns and both record sets (within and the rest each past the floor with opposite signs); on
c3x's R1 records the rest is restructured −0.025, records −0.055, flips −0.021. Per prompt,
within has its total's sign in 5 of 7 (c3: 5 of 6).

**The other 11 changes** (`r6w.json` `c3x_vs_c3.changed`): at 64 → 512, fixed records, layer
mean, `same_class` no drift → within (+0.047 → +0.054) and `emb_pct_own` within → no drift
(+0.051 → +0.047); the other 9 are L12 / L24 cells, totals moving up to 0.084. One is on the
fixed set (L12 `adjacent`, 512 → 143000, within → both; fixed records over 512 → 143000 / 64 →
512: c3 L12 5 / 3, L24 2 / 0; c3x 4 / 3, 2 / 0). Eight are on R1's records, 2–7 per step at
L12 / L24 (*corrected after `/challenge-pr` on #173, finding 2*: not "2–5 records"), cells §1.21
did not read because within and replacement have opposite signs in several rows, not for
thinness. Not compared: L24 at 64 → 512 on the fixed set (no records on both columns).

**Beside.** The identical links where §1.21 saw the drift are the same links on c3x (17 at 512 →
1000, 11 at 1000 → 2000, the same means: `emb_pct_own` +0.108 / +0.092, CGE40 − kNN40 −0.126 /
−0.142), so "identical members move at least as much as changed ones" stands. Over the span c3x
has 368 identical and 1,313 changed stable links (c3 381, 1,369). Within by boundary is c3's to
≤ 0.005 (`emb_pct_own` +0.065 / +0.077 at 512 → 1000 / 1000 → 2000; CGE40 − kNN40 −0.057 /
−0.041 at 1000 → 2000 / 2000 → 4000). R1's own record set on c3x is 102–136 records per step
(c3 111–140).

**Reading.** By the rule §1.21's headline changes (one cell); what it quoted reads the same with
c3x leading: c3x drops 2–8 % of c3's records per step, and the drops neither carry the
embedding drift nor move its split. The one headline change is a total that sat 0.0005 under
the floor on c3; there is no reference for how many of 77 labels a random drop of this size
would move (`/challenge-pr` on #173, finding 4; parked, the user's). Adjacency's within rise
was already there on c3 (+0.14) and offset by the groups entering and leaving; it now clears
the floor on R1's records only.

**Does not.** Add a null for the c3 → c3x difference; split within into members against frame
(R6f, next); change R6w's floor or bounds. 7 passages, one seed; tier 1.

Re-run: `data/p10/reread_r9_2026-10-08/r6w/run_r6w.sh` from the worktree root (under `data/`,
so not committed; `data/` paths are the main tree's, `METS_DATA`). It runs `python
tools/run/p10_r6w_drift.py --labels data/p10/reread_r9_2026-10-08/labels --r1
data/p10/reread_r9_2026-10-08/r1 --r6 data/p10/reread_r9_2026-10-08/r6/r6.json --out <file>
--lead c3x --reproduce data/p10/reread_r6w_2026-10-06/r6w.json --reproduce-labels
data/p10/reread_r0_2026-10-05/labels`. Tests: `tests/test_p10_r6w_drift.py` (16: c3x's column
and flips, every cell compared and the headline's named, a level without records skipped,
reproduce naming each differing key, numpy bools written as the stored record, a record on
another source refused).

### 1.32 R9 / R6f on c3x — **§1.22's headline is unchanged: all 6 row labels are frame on both columns (both record sets, all three statistics), and no random drop of c3x's size moves any of them (0 in 100 draws). 6 of the 60 cells change, all per-passage labels, within what random drops do (draws: median 7, 95th percentile 10; c3x 6, rank p 0.86). Three of the six are forced: every draw changes them because the reference matches c3x's count per record, and c3x empties 72 records (185 of its 382 dropped groups), which every draw must empty too. Without them c3x's 3 sit within the draws' (median 4, 95th percentile 7). Embedding similarity still reads frame in 5–7 of 7 passages; CGE40 − kNN40 stays mixed per passage, so "did the groups become lexical" stays open, as on c3**

**What ran** (`design-10.md` "R9 / R6f", fixed before any c3x R6f output, `131c8ab`).
`tools/run/p10_r6f_frame.py --lead c3x --draws 100`: R6f unchanged, with c3x added as a column
(births and deaths split by c2a's fate, as c3's), `c3x_vs_c3` over the row, per-frame and
per-passage cells, and the **random-drop reference** (the user's call on `/challenge-pr` #173,
finding 4): 100 draws, each dropping in every (step, passage, layer) of 512 → 143000 as many c3
groups as c3x drops there, uniformly at random, read through the same split. **Re-run, not
filtered.** No forward pass, 4.5 min on 14 processes (the 100 draws ~1 min of it).

**Inputs.** R9's label source `data/p10/reread_r9_2026-10-08/labels/` (summary sha256
`5b758a2c`), R9's R1 records (`.../r1/`), R9's `r6.json` (md5 `a9bf59eb`), R9's `r6w.json`
(md5 `3cf731de`); 7 v1 passages × L1–24; frames step 512's and step 143000's layer 0. Output
`data/p10/reread_r9_2026-10-08/r6f/r6f.json` (md5 `10f2c6d7`; `git` `56145e4`, `runner_dirty`
false; the first run, `e413e42`, md5 `d94f90c8`, gave the same cells and counts without check
(r4) and the forced split), log beside. **First checks pass:** (a) every per-record mean on all four columns equals
R9's R1 records (max 1.0e-15); (a′) frame 143000 reproduces R1's frozen `emb_pct` (4.4e-16); (b)
each frame's own step is unchanged; (c) identical links do not move in either fixed frame; (d)
stable counts equal R9's `r6.json` on all four columns; (e) own-frame span terms equal R9's
`r6w.json`; c3, c2a and c0 on R9's source equal R6f's `r6f.json` exactly (every column entry;
that record names R0's source by its summary); c3x has 48 span records (c3 51) before any split.
The reference's: (r1) c3's rows less c3x's dropped groups are c3x's own rows exactly, every
record and frame; (r2) a draw dropping nothing is c3 exactly; (r3) draw 0 has 48 records and 60
compared cells; (r4, after `/challenge-pr` on #174, finding 3) c3x's own drops through the draw
path give c3x's entry exactly.

**The headline's 6 cells** (512 → 143000, layer mean; own-frame within, members share in frame
512 / 143000):

| statistic | set | c3 | c3x | label (both) |
|---|---|---|---|---|
| `emb_pct_own` | fixed | +0.163; −0.06 / +0.06 | +0.166; −0.04 / +0.07 | frame |
| `emb_given_class` | fixed | +0.086; −0.15 / −0.04 | +0.084; −0.12 / −0.02 | frame |
| CGE40 − kNN40 | fixed | −0.184; +0.07 / +0.16 | −0.189; +0.05 / +0.16 | frame |
| `emb_pct_own` | R1's | +0.174; −0.12 / +0.03 | +0.165; −0.14 / +0.02 | frame |
| `emb_given_class` | R1's | +0.121; −0.19 / −0.04 | +0.115; −0.20 / −0.00 | frame |
| CGE40 − kNN40 | R1's | −0.112; −0.20 / −0.05 | −0.123; −0.09 / +0.01 | frame |

Shapley members shares on c3x −0.10 to +0.10 (c3 −0.13 to +0.12).

**The random-drop reference.** Changed cells per draw: 3 (1 draw), 4 (2), 5 (11), 6 (25), 7
(22), 8 (16), 9 (13), 10 (8), 11 (2); headline 0 in all 100. By the rule, c3x's 6 are **within
random drops** (≤ 10), and its headline 0 is within (≤ 0). The draws keep 46–48 span records
(c3x 48). Caveat the rule named: c3x drops smaller groups than chance (mean 6.0 members over 382
dropped group-records, against 7.2–7.7 in the draws, 5–95 %), so the draws match c3x's count,
not what it drops.

**The 6 changed cells** (all per passage, on the two frames' mean; c3 → c3x; share of draws
changing the same cell):

| set | statistic | passage | label | within → | share |
|---|---|---|---|---|---|
| fixed | CGE40 − kNN40 | `hdbscan_code` | both → members | −0.169 → −0.149 | 0.96 |
| fixed | CGE40 − kNN40 | `sullivan_ballou` | frame → no drift | −0.055 → +0.001 | 1.00 |
| fixed | `emb_given_class` | `hdbscan_code` | both → frame | +0.182 → +0.174 | 1.00 |
| fixed | `emb_given_class` | `latex_monograph` | frame → both | +0.062 → +0.063 | 0.70 |
| R1's | CGE40 − kNN40 | `homer_iliad` | members → no drift | +0.105 → −0.007 | 1.00 |
| R1's | CGE40 − kNN40 | `sullivan_ballou` | frame → both | −0.069 → −0.069 | 0.52 |

Per-passage counts on the two frames' mean (members / both / frame / no drift), c3 → c3x:
`emb_pct_own` fixed 0/1/6/0 → same, R1's 0/0/7/0 → same; `emb_given_class` fixed 0/2/5/0 →
same (two passages swap), R1's 0/0/7/0 → same; CGE40 − kNN40 fixed 1/1/3/2 → 2/0/2/3, R1's
2/1/3/1 → 1/2/2/2.

**Forced drops** (*after `/challenge-pr` on #174, finding 1*). The draws match c3x's count per
record, so where c3x drops every c3 group in a record, every draw drops the same groups: 72
records, **185 of the 382 dropped group-records** (48 %; 18 in `homer_iliad`, 15 each in
`camus_letranger` and `paper_excerpt`, 14 in `sullivan_ballou`, 9 in `hdbscan_code`). c3x's 3
lost fixed records (`hdbscan_code` L13 at 1000, `sullivan_ballou` L3 / L12 at 512 / 16000) are
emptied this way, so every draw loses them too (no draw keeps more than 48). The 3 cells every
draw changes (`sullivan_ballou` and `hdbscan_code` on the fixed set, `homer_iliad` on R1's) are
therefore c3x's own changes, which the reference cannot judge. Without them (beside, not the
rule): c3x 3 changed cells, draws median 4, 95th percentile 7, still within (rank p 0.86).
Across draws, dropped-group size and the count correlate at −0.11 (the reviewer's check, recomputed from `r6f.json`'s draws), so the
size caveat does not explain where c3x ranks.

**Reading.** §1.22 holds on c3x as written: for embedding similarity the embedding moved under
the groups (frame on both frames, both record sets, 5–7 of 7 passages); for class beyond a
lexical cluster it does not decide, and per passage it is as split on c3x as on c3. Of the six
per-passage changes, three come from records c3x empties (every draw empties them too), and the
other three are within what random drops do. *Corrected after `/challenge-pr` on #174, finding
1:* the first version read the cells every draw changes as labels unstable to the set's edges;
they are forced by the per-record match.

**Does not.** Test anything; compare c3x's drops by size or J (the reference matches the count
only); put the reference on R1–R6w's labels (a later beside reading if wanted); change R6f's
floor, bounds or frames. 7 passages, one seed; tier 1.

Re-run: `data/p10/reread_r9_2026-10-08/r6f/run_r6f.sh` from the worktree root (under `data/`,
so not committed; `data/` paths are the main tree's, `METS_DATA`). It runs `python
tools/run/p10_r6f_frame.py --labels data/p10/reread_r9_2026-10-08/labels --r1
data/p10/reread_r9_2026-10-08/r1 --r6 data/p10/reread_r9_2026-10-08/r6/r6.json --r6w
data/p10/reread_r9_2026-10-08/r6w/r6w.json --out <file> --lead c3x --draws 100 --reproduce
data/p10/reread_r6f_2026-10-06/r6f.json --reproduce-labels data/p10/reread_r0_2026-10-05/labels`.
Tests: `tests/test_p10_r6f_frame.py` (5 new: cells and the headline's 6, a cell on one side
only counted and on neither skipped, a draw dropping c3x's count of c3 groups per record and
fixed by its seed, the 95th-percentile reading, reproduce naming each differing key).

### 1.33 R9 / R7 on c3x — **§1.23's step labels are unchanged: 0 of the 24 headline cells change (on its own floor every step from 64 reads mixed but 256, context; the fixed bar reads the same on both columns). 7 of 144 cells change, all band or per-passage labels and all toward context on the own floor, within what random drops do but at the edge under the rule's match (draws per (step, passage): median 4, 95th percentile 7; c3x 7, rank p 0.08). c3x's drops are not random ones: 98.5 % have their own floor below chance (draws 53 %), 80 % are token-alone (draws 56 %), and they are smaller (5.9 members against 9.0). It drops almost only such groups, but only 14 % of them (460 of 3 182 at 64–143000), and those it drops carry the same labels as the ones it keeps (token-alone 80 % against 82 %). So on c3x the own floor's token-alone share is 0.006–0.035 lower and the fixed bar's higher at 11 of 12 steps: c3x narrows the gap between the bars without moving a step label. Among groups whose floor clears chance it keeps all but 0–2 records per step and c3's shares to 0.008** *(Corrected after `/challenge-pr` on #175, finding 1: the first title said c3x is c3 less the floor-below-chance groups; it drops 14 % of them. Finding 2 added the fixed bar.)*

**What ran** (`design-10.md` "R9 / R7", fixed before any c3x R7 reading, `a5be32d`).
`tools/run/p10_r7_shuffle.py reread --lead c3x --draws 100`: R7's reading with c3x added as a
column, by **filtering** R7's stored per-group records, not re-running (the user's call). The
filter is exact: a stored group's Jaccards, `J0` and chance levels read only its own members and
each condition's clustering of all kept offsets; the c3 set enters the run only through the
self-similarity's members / rest split, which is **not re-read** on c3x. The **random-drop
reference** was matched **per (step, passage)** (the user's call after `/challenge-pr` on #174,
finding 1), with R6f's per-record match beside. No forward pass, 21 s.

**Inputs.** R7's records `data/p10/reread_r7_2026-10-06/records/` (18 steps × 7 v1 passages ×
L1–24); R9's label source `data/p10/reread_r9_2026-10-08/labels/` (summary sha256 `5b758a2c`).
Output `data/p10/reread_r9_2026-10-08/r7/r7.json` (md5 `9dfe874a`; `git` `f344ac3`,
`runner_dirty` false). **First checks pass:** structure: at all 3 024 (step, passage, layer)
records the stored group ids are the source's c2, the stored `c3` flags its c3, and c3x ⊆ c3
with the same members; c3 and c2 read on R9's source equal R7's `r7.json` (md5 `2bfedf3e`)
exactly at every step; c3 through the new column reader equals `read_step`'s; c3x has 230
records at step 64; (r1) c3 less c3x's dropped groups is c3x's labels and reading exactly; (r2)
a draw dropping nothing is c3; (r3) draw 0 has 7 863 records and 144 compared cells.

**The headline: the step label per compared step** (own floor; token-alone share, c3 → c3x; the
fixed bar's token-alone share; label the same on both columns at every step):

| step | n (c3 → c3x) | token-alone | bag | order | fixed-bar token | label |
|---|---|---|---|---|---|---|
| 64 | 248 → 230 | 0.565 → 0.548 | 0.41 → 0.43 | 0.02 | 0.379 → 0.383 | mixed |
| 128 | 307 → 269 | 0.433 → 0.398 | 0.51 → 0.54 | 0.06 | 0.189 → 0.208 | mixed |
| 256 | 326 → 297 | 0.288 → 0.266 | 0.65 → 0.67 | 0.06 | 0.092 → 0.088 | context |
| 512 | 598 → 551 | 0.393 → 0.374 | 0.26 | 0.34 → 0.37 | 0.231 → 0.249 | mixed |
| 1000 | 670 → 598 | 0.512 → 0.483 | 0.15 | 0.34 → 0.37 | 0.210 → 0.227 | mixed |
| 2000 | 817 → 757 | 0.477 → 0.446 | 0.15 | 0.37 → 0.40 | 0.236 → 0.248 | mixed |
| 4000 | 849 → 810 | 0.578 → 0.564 | 0.07 | 0.35 → 0.37 | 0.290 → 0.296 | mixed |
| 8000 | 872 → 835 | 0.531 → 0.517 | 0.08 | 0.39 → 0.40 | 0.255 → 0.256 | mixed |
| 16000 | 932 → 896 | 0.571 → 0.556 | 0.08 | 0.35 → 0.37 | 0.276 → 0.285 | mixed |
| 32000 | 967 → 934 | 0.534 → 0.522 | 0.10 | 0.36 → 0.37 | 0.233 → 0.241 | mixed |
| 54000 | 934 → 894 | 0.518 → 0.498 | 0.11 | 0.38 → 0.39 | 0.240 → 0.246 | mixed |
| 143000 | 810 → 792 | 0.615 → 0.609 | 0.07 | 0.31 → 0.32 | 0.311 → 0.317 | mixed |

The fixed-bar label is context at every compared step but 64 (mixed, 0.379 / 0.383) on both
columns. Floors below chance: c3x keeps 71–336 such records per step (c3 100–372). Among the groups
whose floor clears chance c3x drops 0–2 records per step (none at 256, 1000, 2000 or from 16000),
and its token-alone share is c3's to 0.008 (+0.005 at 64, −0.007 at 128).

**The 7 changed cells** (c3 → c3x; records and token-alone share; share of draws changing the
same cell, per (step, passage) / per record):

| step | cell | label | n | token-alone | share |
|---|---|---|---|---|---|
| 128 | `camus_letranger` | token → mixed | 30 → 18 | 0.667 → 0.500 | 0.32 / 1.00 |
| 128 | `hdbscan_code` | mixed → context | 38 → 33 | 0.395 → 0.303 | 0.07 / 0.81 |
| 1000 | `hdbscan_code` | mixed → context | 74 → 58 | 0.419 → 0.276 | 0.00 / 1.00 |
| 1000 | `sullivan_ballou` | token → mixed | 142 → 123 | 0.676 → 0.650 | 0.21 / 0.99 |
| 2000 | band L17–24 | mixed → context | 323 → 292 | 0.337 → 0.277 | 0.79 / 1.00 |
| 8000 | `homer_iliad` | token → mixed | 120 → 113 | 0.667 → 0.655 | 0.62 / 1.00 |
| 54000 | `homer_iliad` | token → mixed | 155 → 136 | 0.677 → 0.632 | 0.16 / 1.00 |

Five sit within 0.011 of a placed bar (2/3 or 1/3) on c3 and move by 0.01–0.17; the two
`hdbscan_code` cells sit 0.06 and 0.09 above 1/3 and move by 0.09 and 0.14 (5 and 16 dropped
records).

**The random-drop reference.** Changed cells per draw, **per (step, passage)** (the rule's): 1
(5 draws), 2 (15), 3 (28), 4 (28), 5 (10), 6 (7), 7 (6), 10 (1); c3x's 7 is **within random
drops** (≤ 7), rank p 0.08; headline 0 in every draw, so c3x's 0 is within. No cell is changed
by every draw (none forced). **Per record** (beside): 7 (6), 8 (31), 9 (36), 10 (26), 11 (1);
c3x within (≤ 10, rank p 1.00), but 5 of its 7 cells are changed by every draw (c3x empties
197 records); without them c3x 2, draws median 4, 95th percentile 5. As in §1.32, the per-record
match forces most of c3x's changed cells. What the
draws do not match (the rule's caveat): c3x's 638 dropped group-layer records (467 at the
compared steps) are 98.5 % floor-below-chance, 80 % token-borne, 16 % bag-borne, 5 %
order-borne, mean size 5.9; the per-(step, passage) draws' are 53 % [49, 56], 56 % [53, 61],
22 %, 21 %, size 9.0 [8.5, 9.4] (5–95 %); the per-record draws' 81 %, 74 %, 17 %, 9 %, size 7.5.

**Reading.** §1.23 holds on c3x as written, at every step: mixed on the own floor from 512
(context at 256), context on the fixed bar. c3x's drops are almost all groups §1.23 flagged as
having a floor below chance (token-alone 68–91 % there), though it drops only 14 % of those
(460 of 3 182) and keeps 71–336 per step. Within them its choice does not follow the label
(token-alone 80 % of those dropped, 82 % of all; bag 15 % against 13 %, order 4 % against 5 %),
so the direction comes from the floor, not from which below-chance groups it picks: a draw
matched on the floor as well as the count would drop the same mix (read beside, from the
stored rows; not a reference run, and not part of the rule). On the own floor the token-alone
share is lower by 0.006–0.035 and every changed cell moves toward context. On the fixed bar it
is higher at 11 of 12 steps (+0.002 to +0.019; 256 −0.005), because the dropped groups are
9 % token-alone there against 25 % across c3. So c3x narrows §1.23's gap between the two bars
without moving a step label. The clause "among groups whose own floor clears chance" reads the
same on both columns. By the count, c3x's changes are within what random drops of its size do,
at the 95th percentile under the rule's match; by what it drops, it is not a random drop, and
that is the direction the changes take. *(Rewritten after `/challenge-pr` on #175, findings
1–3.)*

**Does not.** Re-run a pass; re-read the self-similarity on c3x (it needs the states); match the
draws on size, floor or label (count only); test anything. 7 passages, one seed; tier 1.

Re-run: `data/p10/reread_r9_2026-10-08/r7/run_r9_r7.sh` from the worktree root (under `data/`,
so not committed; `data/` paths are the main tree's, `METS_DATA`). It runs `python
tools/run/p10_r7_shuffle.py reread --src data/p10/reread_r7_2026-10-06/records --labels
data/p10/reread_r9_2026-10-08/labels --out <file> --lead c3x --reproduce
data/p10/reread_r7_2026-10-06/r7.json --reproduce-labels data/p10/reread_r0_2026-10-05/labels
--draws 100`. Tests: `tests/test_p10_r7_shuffle.py` (8 new: c3x's drops, each match's counts and
that the pooled match can move drops between layers, the seed, check (r1)'s labels, cells
counted one-sided and the headline, the 95th-percentile reading, `read_step` as `read_rows`).

### 1.34 E1, energy against c3x's groups — **from step 4000, attention's token-specific move pulls c3x's members towards each other in L9–23 (every passage, 4000–54000, and at 143000 in L9–16; β-robust), and at 256–512 in L9–16 (and 512 in L17–23) it pushes them apart, while the MLP's pulls them together. Init carries none of it (c2's step 0 mixed in every band). Whether the late pull is towards the group or only towards near tokens is not separated (members are nearer each other than any comparator E1 used). Small: the median group's `X` is 0.03–0.05 of a cosine** *(Corrected after `/challenge-pr` on #176, finding 1: the first title said the pull holds against the members' nearest non-members, so membership, not only nearness; a pull towards near tokens gives that too.)*

**What ran** (`design-10.md` "E1", rule `fb4dee1` before any pass; the draws' seeding `c64b7a8`
and the block-23 check `8094f44`, a departure at the gate, both before any reading).
`tools/run/p10_e1_energy.py run`: one hooked GPU pass per (step, passage) (`u2_attn.Hooked`,
float32 eager, TF32 off), 18 steps × 7 v1 passages, ~15 min. Per c2 group (c3x flagged) at
L1–23, read at block L (departure; block L−1 beside): each component's move in 1e U2's frame
(LN1, unit rows; `r1out` = less the passage's shared direction) against the field of the
group's own members (full, β 3.5), less the mean over 200 size-matched draws of kept
non-members (`X_g`). Label per (step, band): each passage's mean `X_g` (≥ 3 records), all
readable passages (≥ 6) > 0 → *pulls together*, all but one → *leans*, the same below 0.

**Inputs.** R9's label source `data/p10/reread_r9_2026-10-08/labels/` (summary sha256
`5b758a2c`); Stage 0's v1 runs (`stage0_run` per prompt); targets R0's kept offsets. Output
`data/p10/e1_energy_2026-10-09/` (`records/`, `report.json` md5 `b0b628e5`, `report.txt`,
`plan.json`, `run.sh`, `run.log`); producer blob `d5947d68` (the runner at `8094f44`; the
report fix `c0ccb6f` after it touches only `report`). 13 068 c2 group-layer records, 7 746 c3x.
**First checks pass:** the pass against Stage 0's activations ≤ 7.9e-5 (step 143000; 1.5e-7 at
512), the split sums to 1.4e-8, block 23 through `final_layer_norm` ≤ 2.3e-7; c3x ⊆ c2 with the
same members at every record; the first record (512, `wiki_paragraph`: 175 c3x groups) populated,
every member kept, `X_g` spread both ways. No refusal.

**The labels** (c3x, block L, `attn:r1out`, β 3.5; P / p = pulls together / leans, X / x =
pushes apart / leans, . mixed, – too few; every one β-robust at 1.6 and 5.6 but L1–8 at 4000):

| row | band | 64 | 128 | 256 | 512 | 1000 | 2000 | 4000 | 8000 | 16000 | 32000 | 54000 | 143000 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **attention** (primary) | L1–8 | . | P | – | . | X | x | . | . | . | . | . | x |
| | L9–16 | p | P | X | X | – | p | P | P | P | P | P | P |
| | L17–23 | . | p | . | X | – | p | P | P | P | P | P | . |
| nearest non-members (`X_knn`) | L9–16 | p | P | x | X | – | . | P | P | P | P | p | P |
| | L17–23 | . | p | . | . | – | P | P | P | P | P | P | . |
| MLP (`mlpx:r1out`) | L1–8 | p | P | – | P | P | P | P | P | P | P | P | p |
| | L9–16 | P | P | P | P | – | P | . | x | x | X | x | x |
| | L17–23 | P | P | P | P | – | P | P | P | P | P | P | x |
| block (`block:r1out`) | L1–8 | p | P | – | P | P | P | P | P | P | P | P | P |
| | L9–16 | P | P | P | P | – | P | P | P | P | . | . | x |
| | L17–23 | P | P | P | P | – | P | P | P | P | P | P | x |
| 1e's v1 `causal:attn:r1out` | L9–16 | mixed | descends | descends | descends | descends | leans des | mixed | mixed | leans asc | leans des | leans des | mixed |
| | L17–22 | mixed | mixed | mixed | leans des | descends | mixed | mixed | mixed | mixed | descends | descends | leans des |

| c3x, attention, β 3.5 | L9–16 at 4000–143000 | L17–23 at 4000–54000 | L9–16 at 256–512 |
|---|---|---|---|
| group records with `X_g` > 0 | 0.75–0.85 | 0.77–0.81 | 0.26–0.29 |
| … with rank ≤ 0.05 (5 % by chance) | 0.48–0.68 | 0.51–0.60 | 0.08–0.10 |
| median `|X_g|` | 0.029–0.047 | 0.035–0.044 | 0.041–0.042 |

Chance (no effect, passages independent): 0.75 full labels either way over the 33 primary cells
read; observed 17 (13 pulls, 4 pushes). *It assumes each passage's sign is a fair coin and the
cells independent; neither holds (a pull towards near tokens makes > 0 the expected sign, and
adjacent steps and bands share weights), so it bounds nothing (`/challenge-pr` on #176, finding
3).* `keys:r1out` (attention without the sink and biases)
gives the same labels but two cells, each by a lean (13 / 4); block L−1 (arrival) the same late
windows (13 / 3), but in L1–8 its push at 1000 is mixed. Steps 0–32: c3x is
too few in every band but L1–8 at 32 (leans pushes); **c2's step 0 is mixed in all three bands**
(band means within ±0.002), so every trained label is "learned" by the rule. **c2 beside: the same
shape** (L9–23 pulls together at 4000–54000; at 143000 L9–16 leans pulls, L17–23 mixed; pushes
apart at 256–1000 in L9–16 and at 1000–2000 in L1–8; c2 also pulls together at 32 in L9–23,
where c3x is too few).

**Readings, by the rule's fixed sentences:**
- **L17–23 at 32000–54000: attention holds the group against the rest.** It pulls the members
  together where 1e's attention descends the whole field. L9–16 at 32000–54000 is the same with
  1e at *leans* descends, which the rule's sentence does not name (said, not counted). **The two
  fields differ in kind** (`/challenge-pr` on #176, finding 2): E1's group field is full, 1e's
  label is causal and 1e has no full-field attention row; c3x groups sit closer together in the
  passage than random sets (0.57–0.76× their position spread, the reviewer's count), so the two
  can differ systematically. This reading carries that mismatch.
- **4000–16000 in L9–23 and L9–16 at 143000:** the rule fixed no reading where 1e is mixed or
  ascends weakly. What can be said: attention pulls members together more than towards as many
  random kept tokens, and more than towards the |g| non-members nearest the group's mean
  (`X_knn`, the same labels). **That does not separate membership from nearness**
  (`/challenge-pr` on #176, finding 1): members are nearer each other than those non-members in
  95–98 % of c3x groups (the reviewer's check at 512, 8000 and 32000), and on planted clusters a
  move that pulls towards near tokens and ignores groups gives `X_knn` > 0 in 94–100 % of groups.
  The rule's sentence reads only `X_knn` ≤ 0 (nearness); `X_knn` > 0 was never a test of
  membership. So the late result is: **attention's token-specific move pulls towards near
  tokens, the members among them.** A label-blind comparator is Parked (`handoff-10.md` "E1").
- **256–512 in L9–16, 512 in L17–23, 1000 in L1–8: attention's token-specific move does not
  hold the group.** It pushes members apart, where 1e's move descends the field (L17–23 at 512:
  1e *leans* descends). The MLP's
  move pulls them together in the same cells, and so does the block's. In this window **the MLP holds
  the groups, against attention**.
- **The hand-over.** The MLP pulls groups together (or leans) at 64–2000 wherever read. From 8000 in L9–16
  it leans pushes (one full push, at 32000) while attention pulls, and the block goes mixed there at
  32000–54000. In L1–8 attention never pulls after 128, and the MLP does throughout. This is the
  shape of 1e's Blocked 29 split (the MLP's shared ascent to 1000, attention's mean pull after
  2000; `status-1e.md` "U2's per-head arm"), here on the groups.
- **Coherence** (members' moves parallel) pulls together in 28 of 33 cells for attention and
  in 33 for the MLP and the block. Its draws are not matched for nearness, and tokens near each
  other get similar updates, so this does not separate a shared tag (`lit-10.md` §18 row 1) from
  proximity. Beside, not read.
- **The shared update** (`attn:frozen`) pushes apart in 12 cells (L1–8 from 2000, L17–23 at
  64–256 and 2000), pulls in 3. Beside, not read: the rule's question is the token-specific part.

**It does not say:** that attention *causes* the groups (a correlation of directions, no
intervention: the parked OV cut is the intervention); anything under V's own kernel (`V = I`);
anything on the long passages; how much of the group's tightness the pull buys (`X` is a cosine
difference, small, as 1e's `|X|` ≤ 0.06). One seed, 7 passages, tier 1.

Re-run: `data/p10/e1_energy_2026-10-09/run.sh` from the worktree root (under `data/`, not
committed): `python tools/run/p10_e1_energy.py run --labels data/p10/reread_r9_2026-10-08/labels
--out <dir>` (GPU; resumable), then `report --out <dir> --u2-attn data/p1e/u2_attn_2026-10-07`.
Tests: `tests/test_p10_e1_energy.py` (12: the closed-form cosine against the vector field at four
β, a member left out of its own field, a planted pull / push signs `X`, a position-free move ≈ 0,
the draws, coherence, a parallel move is coherent but not a pull, the sign rule).

### 1.35 E1m, E1 against equally near non-members — **the pairing is not a null for a group-blind pull towards neighbours or the cloud's mean (planted clouds: X +0.14 and +0.24), so its labels are not read as "membership beyond nearness". What they are: in the causal view attention's late move lines up with the members more than with the paired non-members in L9–16 at every step from 4000 (2 pulls together, 4 leans; 4 of 6 at EPS 0.05) and at 4000 in L17–23, and pushes away from them in L1–8 from 4000 (5 of 6 steps); single-token cosines (X1) and position distance agree on 13 of 14 such cells. Nowhere does this coincide with 1e descending the field, so E1's "holds the group against the rest" is not confirmed under the matched causal comparator (retained in the full view: 11 of E1's 13 "pulls together" cells). The cell means are 0.006–0.014 of a cosine, smaller than E1's, and only about half the fellow relations have an equally near non-member. Calibrating the pairing needs a pseudo-group placebo (Blocked 31, last line)** *(`design-10.md` "E1m" and its amendment after `/challenge-pr` on #177; rule `0a86400` before any move was scored)*

**What ran.** `tools/run/p10_e1m_match.py run`: E1's passes, frame, moves and labels
(`p10_e1_energy.block_frame`, `groups_at`; 18 steps × 7 v1 passages; 13 068 c2 group-layer
records, 7 746 c3x; ~9 min GPU). Per member i, each fellow (a member visible to i) is paired with
the unused **non-member of the nearest similarity to i, within 0.02** (greedy, nearest first);
`X_g` = the mean over members of `cos(d_i, field of the matched fellows) − cos(d_i, field of the
paired non-members)`, NaN under 3 members with a pair. Attention's weight on a token depends on
that similarity alone, so a pull towards near tokens gives both sets the same force. Two views:
`causal` (kept rows before i, 1e's field; primary) and `full` (E1's). Labels as E1's.
**Coverage probe** (geometry, before the rule): 40–68 % of fellow relations pair at 0.02.

**Inputs.** R9's label source (summary sha256 `5b758a2c`), Stage 0's v1 runs, R0's kept offsets.
Output `data/p10/e1m_match_2026-10-09/` (`records/`, `report.json`, `report.txt`, `plan.json`,
`run.sh`, `run.log`); producer blob = `tools/run/p10_e1m_match.py` at `0a86400`. **First checks
pass:** the pass against Stage 0 ≤ 7.9e-5, the split to 1.4e-8, block 23 through `final_layer_norm`
≤ 2.3e-7; the first record (512, `wiki_paragraph`) had an `X` for 49 % of its 175 c3x groups in
the causal view (L1–8 19 of 42, L9–16 29 of 70, L17–23 38 of 63) and 58 % in the full, not all equal. No refusal.

**The labels** (c3x, block L, `attn:r1out` unless named, β 3.5; P / p = pulls together / leans,
X / x = pushes apart / leans, . mixed, – too few; all β-robust at 1.6 and 5.6 but L17–23 at 64):

| row | band | 64 | 128 | 256 | 512 | 1000 | 2000 | 4000 | 8000 | 16000 | 32000 | 54000 | 143000 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **attention, causal** (primary) | L1–8 | – | . | – | . | . | . | x | . | x | x | x | x |
| | L9–16 | – | . | . | . | – | . | p | P | p | p | P | p |
| | L17–23 | p | . | . | . | – | . | P | . | p | . | . | . |
| attention, full | L1–8 | . | p | – | . | . | . | . | . | x | . | . | . |
| | L9–16 | . | . | x | X | – | p | p | P | . | p | p | p |
| | L17–23 | . | p | . | . | – | . | P | p | p | P | p | . |
| E1 (full, random draws) | L1–8 | . | P | – | . | X | x | . | . | . | . | . | x |
| | L9–16 | p | P | X | X | – | p | P | P | P | P | P | P |
| | L17–23 | . | p | . | X | – | p | P | P | P | P | P | . |
| MLP, causal | L1–8 | – | P | – | P | p | . | P | p | . | p | . | . |
| | L9–16 | – | P | P | P | – | P | x | x | X | X | X | . |
| | L17–23 | P | P | P | P | – | P | p | . | . | p | . | . |
| c2 attention, causal | L9–16 | p | . | X | . | . | . | P | P | . | p | p | p |
| 1e's v1 `causal:attn:r1out` | L9–16 | mixed | descends | descends | descends | descends | leans des | mixed | mixed | leans asc | leans des | leans des | mixed |
| | L17–22 | mixed | mixed | mixed | leans des | descends | mixed | mixed | mixed | mixed | descends | descends | leans des |

Primary cells, steps 64–143000: causal 3 *pulls together*, 6 *leans pulls*, 5 *leans pushes*,
17 *mixed*, 5 *too few* (31 read; chance with a fair coin per passage: 0.72 full, 4.6 leans —
which bounds nothing, as in §1.34); full 3, 10, 2 (+1 pushes apart), 17 mixed, 3 too few.
**Size** (c3x, causal, 4000–143000): groups with `X_g` > 0: L9–16 0.57–0.66, L17–23 0.48–0.66,
L1–8 0.31–0.44; median `|X_g|` 0.021–0.029 (L1–8 0.015–0.017). E1's random-draw median
`|X_g|` was 0.029–0.047. Paired fellow relations in these cells: 0.45–0.59. **c2's step 0
is mixed in all three bands** in both views (the baseline).

**Readings, by the rule's fixed sentences** (`report.txt`, "reading per primary cell"):
*(The first draft of these bullets read the labels as membership; the amendment below and the
planted nulls show the pairing does not support that. Wording corrected, labels unchanged.)*
- **Aligned with the members beyond the paired non-members** (not "membership": the pairing is
  not a null). *Pulls together or leans* (causal)
  at L9–16 4000–143000 (all 6 steps) and L17–23 at 4000 (P), 16000 (p), 64 (p, not β-robust).
  1e is mixed in all of them but *leans* descends at 32000–54000 and *leans* ascends at 16000 in
  L9–16 (the rule names neither), so no reading is added. **No cell has 1e descending and attention pulling members:** E1's
  "holds the group against the rest" at L17–23 32000–54000 is **not confirmed under the matched
  causal comparator** (causal *mixed*, a power-reduced view; the full view still reads P / p
  there, and 1e's label is causal, E1 finding 2) and is retained in the full view.
- **E1's pull was nearness** by the rule's letter (E1 *pulls together*, causal mixed) at 128 in
  L1–8 and L9–16, and L17–23 at 8000, 32000, 54000 (5 of E1's 13; the full view keeps 11 of 13).
  The causal view drops the rows after i, so it also loses most pairs; the two views differ by
  *where* the matching tokens are, and this run does not say which view attention "sees" for a
  membership effect.
- **L1–8 from 4000, attention pushes members apart beyond equally near non-members** (*leans
  pushes* at 4000, 16000, 32000, 54000, 143000; 4000 isolated; full view: only 16000). The MLP
  pulls them together in the same band at 4000 (P). E1 read 4 of these 5 cells mixed (143000: leans pushes; random draws are
  not matched).
- **The early push is EPS-dependent in the causal view.** E1's pushes at 256–512 in L9–16 remain
  in the full view (x at 256, X at 512) and c2's causal row (X at 256); c3x's causal row is
  *mixed* at EPS 0.02 but *leans pushes* at 256 at 0.01 and *pushes apart* at 256 (and leans at
  512) at 0.05.
- **The MLP, in the causal view, pulls members together beyond nearness at 128–2000 in L9–23
  (P in all 9 read cells at 64–2000) and pushes them apart from 4000 in L9–16 (x, x, X, X, X)**: the
  hand-over of §1.34 holds against the matched comparator, and the late L9–16 shape is attention
  pulls / MLP pushes the same members. Block-level (causal): P / p in 19 of 31 read cells.
- **Not separable** (*too few*, both views): 256 in L1–8, 1000 in L9–16 and L17–23: no equally
  near non-members there.

**What this does not say.** Unmatched fellows are not read (no non-member within 0.02 of their
similarity; probably the nearest, not checked here): where members are nearer than every
non-member, nothing is matched, so the membership claim is for the fellows that have a match. Idealised field (`V = I`); one seed, 7 passages; the sign rule over passages reads signs
only; the rule is silent on *leans* (read as the weaker form, marked) and on a 1e *leans*
window. The same groups define the draws and the null; the pairing is not randomised, so there
is no rank test. The coverage probe fixed EPS (0.02) from similarities at two cells before the
rule; 0.01 and 0.05 are the amendment's.

**Amendment after `/challenge-pr` on #177** (`design-10.md` "E1m amendment", fixed before these
rows were read; `data/p10/e1m_match_2026-10-09/eps0.02`, `eps0.01`, `eps0.05`, `run_amend.sh`;
producer `7e2840a`): the same passes at EPS 0.02 (**reproduces the original records' scored fields
exactly: 2 613 600 values, max |old − new| = 0**), 0.01 and 0.05, each with `X1` and the paired
tokens' position distance. Primary labels are unchanged.
- **The pairing is not a null (finding 2).** Planted clouds (`tests/test_p10_e1m_match.py`): a
  random move gives X ≈ 0 (|mean| < 0.05 over 40 clouds); a pull towards each token's nearest 8
  tokens gives X ≈ +0.14, towards the cloud's mean ≈ +0.24 (X1 +0.11 / +0.17), at the matched
  similarity to 0.005 and with no signed similarity gap (mean +0.0003): tokens at the same
  similarity to i are not in the same direction from i. The cell means here (0.006–0.014) are
  below those, but real `A_obs` is also ~0.03, so no planted pull calibrates them. **The labels
  say attention is more aligned with the members than with the paired non-members, not that it
  knows the group.** The old test allowed |X| < 0.15, ten times the cells' size, and so passed.
- **Dispersion (finding 3): not the cause.** `X1` (each paired token's own cosine, no sum) has the
  same class as `X` in 13 of the 14 causal pull / push cells at 4000+ (all L9–16 and L1–8
  cells); the exception is L17–23 at 16000 (`X1` mixed).
- **Position (finding 1): not the cause.** The paired fellows' mean `|Δposition|` over the
  non-members' is 0.84–1.27 in the 72 (view, band, step) cells at 64+, one outside 0.8–1.25 (a
  *too few* cell); in L9–16 at 4000+ the fellows are 0–11 % nearer in position. The head's own QK
  score is not matched (finding 1, first part): "beyond LN1-cosine nearness".
- **EPS (finding 5).** Of the 14 causal pull / push cells at EPS 0.02, 9 keep their class at 0.01
  and 0.05; the 5 that do not: L1–8 at 32000 and 54000 (mixed at 0.01), L9–16 at 16000 and 54000
  (mixed at 0.05), L17–23 at 16000 (mixed at 0.01). L9–16 from 4000: 6 of 6 at 0.01, 4 of 6 at 0.05;
  L1–8 pushes at 4000, 16000, 143000 hold at all three. 28 of 144 (view, band, step, EPS) cells
  change class. Adjacent steps share weights and passages, so "6 of 6" is one trajectory, not six
  confirmations.

**Re-run.** `data/p10/e1m_match_2026-10-09/run.sh` (resumable; `--steps 512 --first-only` for the
gate) then `python tools/run/p10_e1m_match.py report --out <dir> --e1 data/p10/e1_energy_2026-10-09
--u2-attn data/p1e/u2_attn_2026-10-07`; the amendment: `run_amend.sh` (3 × ~13 min GPU,
`reproduce`, `compare`). Tests `tests/test_p10_e1m_match.py` (10: the pairing, the cosines against
E1's, planted pulls / pushes, a random move ≈ 0, **the pairing is not a null for a neighbour or
cloud-mean pull**, an unpairable group is NaN, the causal view blind to later rows).

### 1.36 E1p, E1m on the moves less their group-blind part — **with the idealised field's group-blind pulls taken out of each move (β 0 / 1.6 / 3.5 / 5.6 and the nearest 8, only 1–2 % of the move's squared length), E1m's late alignment with c3x's members in L9–16 does not remain: 7 of its 9 alignment cells go mixed, 4000 keeps an isolated lean, 143000 leans the other way. That is "not separable from the group-blind pulls", not "was the group-blind part", and the lean push left in L1–8 from 4000 is not read: in a geometry like the real one (members each other's nearest) the projection is not a null either (planted group-blind pulls keep `X_p` up to +0.14). E1 closes at: no membership effect shown by any of E1, E1m, E1p** *(`design-10.md` "E1p" and its amendment after `/challenge-pr` on #178; rule `361a4b5` before any real move was scored, test note `3796e53`; the user changed Blocked 31 (b) from the pseudo-group placebo, which failed its planted null, to this)* *(Corrected after `/challenge-pr` on #178, findings 1–3: the first title read E1m's cells as "the group-blind part" and the L1–8 push as surviving, on a calibration whose clouds were looser than the real groups.)*

**What ran.** `tools/run/p10_e1p_project.py run`: E1m's passes, frame, groups, pairing (EPS 0.02)
and views, 18 steps × 7 v1 passages (126 records, ~25 min GPU). Per token and view, each move
`d_i` loses its projection on the tangent span of the idealised field over the rows it sees at
β 0, 1.6, 3.5, 5.6 and the mean of its 8 most similar visible rows (SVD, relative tolerance
1e-8); E1m's score on what is left is `X_p`. E1m's unprojected `X` is recomputed in the same pass.
**Why not the placebo:** the parked pseudo-group placebo (`X_g` less that of 8 nearest-neighbour
balls matched on within-similarity) scored group-blind pulls +0.15 to +0.51 on E1m's planted cloud
and +0.02 to +0.09 on a six-blob cloud (`design-10.md` "E1p"; `LESSONS.md` 6).

**Inputs.** R9's label source (summary sha256 `5b758a2c`), Stage 0's v1 runs, R0's kept offsets,
E1m's records (`data/p10/e1m_match_2026-10-09`). Output `data/p10/e1p_project_2026-10-09/`
(`records/`, `report.json`, `report.txt`, `plan.json`, `run.sh`, `run.log`); producer blob =
`tools/run/p10_e1p_project.py` at `3796e53` (`929034de13`). **First checks pass:** the pass
against Stage 0 ≤ 7.9e-5, block 23 ≤ 1.5e-7; **E1m's unprojected `X` reproduced exactly (max
difference 0.0) in all 126 records** (the report refuses otherwise); the first record has `X_p`
for 49 % (causal) / 58 % (full) of its 175 c3x groups, all distinct.

**Calibration (planted, before any real move; 20 seeds; `X_p` mean ± s.e.).** Group-blind pulls
outside the basis (field β 8 / nearest 4), each view's own: one cloud full −0.009 ± 0.014 /
−0.013 ± 0.018, causal −0.004 ± 0.017 / +0.022 ± 0.021; blobs full +0.042 ± 0.016 / −0.018 ±
0.035, causal +0.015 ± 0.021 / −0.029 ± 0.026 (E1m's unprojected X on the same: +0.08 to +0.18 on
one cloud, −0.07 to +0.01 on blobs). A pull towards the members +0.62 to +0.92; random ≤ 0.006;
a move in the basis leaves nothing. **Not the real geometry** (`/challenge-pr` on #178, finding 1):
in these clouds 2–5 % of fellow similarities beat every non-member; real c3x members are nearer
each other than the nearest non-members in 95–98 % of groups. In a planted group of 6 whose fellows
beat every non-member in 69–85 % of relations (30 seeds), the same pulls keep `X_p` +0.02 to +0.14
(full) and −0.05 to +0.09 (causal), unprojected +0.15 to +0.31: the projection removes most of the
bias, not all. The first note here scaled that bias down by the moves' alignment with the members
(~0.03); their alignment with group-blind directions is ~0.10–0.14 and outside the basis unknown
(finding 2), so no scaling is claimed.

**The labels** (c3x, causal, `attn:r1out`, β 3.5 unless named; P / p pulls together / leans, X / x
pushes apart / leans, . mixed, – too few; every primary cell β-robust but 8000 L9–16):

| row | band | 64 | 128 | 256 | 512 | 1000 | 2000 | 4000 | 8000 | 16000 | 32000 | 54000 | 143000 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **attention, E1p** (primary) | L1–8 | – | x | – | . | . | . | x | . | x | x | x | x |
| | L9–16 | – | . | . | x | – | . | p | . | . | . | . | x |
| | L17–23 | . | . | . | x | – | x | . | . | . | . | . | . |
| attention, E1m | L1–8 | – | . | – | . | . | . | x | . | x | x | x | x |
| | L9–16 | – | . | . | . | – | . | p | P | p | p | P | p |
| | L17–23 | p | . | . | . | – | . | P | . | p | . | . | . |
| attention, E1p full | L1–8 | . | . | – | x | . | . | . | . | x | . | . | . |
| | L9–16 | . | . | . | . | – | p | . | . | . | . | . | x |
| | L17–23 | . | . | . | . | – | . | X | x | . | . | . | . |
| MLP, E1p | L1–8 | – | P | – | p | . | . | p | . | P | P | P | p |
| | L9–16 | – | . | . | . | – | p | . | . | x | . | x | . |
| | L17–23 | . | . | . | . | – | p | . | . | . | . | . | . |
| MLP, E1m | L9–16 | – | P | P | P | – | P | x | x | X | X | X | . |

Primary cells, 64–143000: 1 *leans pulls*, 10 *leans pushes*, 20 *mixed*, 5 *too few* (31 read;
chance with a fair coin per passage 0.72 full, 4.6 leans, which bounds nothing: adjacent steps share
weights and passages). **12 of 36 primary cells differ from E1m.** c2's step 0 is mixed in every
band. **Removed share** (median over c3x records): attention 0.01–0.02 at most cells, 0.03–0.04 at
512, 0.06–0.07 at 143000 L17–23; MLP 0.01–0.04, 0.07–0.09 at 143000 L17–23. **Size** (causal,
4000–143000): share of groups with `X_p` > 0 in L9–16 0.46–0.62, L1–8 0.34–0.50; median
`|X_p|` 0.012–0.025 (E1m's 0.015–0.029). Cell means: L9–16 −0.003 to +0.007; L1–8 −0.007 to −0.001.

**Readings** (the rule's sentences as reworded by its amendment after `/challenge-pr` on #178;
`report.txt` prints the first wording):
- **Not separable from the group-blind pulls** (E1m *pulls* or *leans pulls*, E1p mixed): L9–16 at
  8000, 16000, 32000, 54000; L17–23 at 64, 4000, 16000. The projection lowers every L9–16 passage
  by ~0.005–0.012, and a real-size membership pull can lose about half its mean under it, so
  *mixed* here does not say the alignment was group-blind, only that it is not shown beyond those
  pulls. E1m's late L9–16 alignment is left at 4000 (*leans pulls*, isolated, 1e mixed).
- **A lean the instrument's leak can produce; not read** (*leans pushes*): L1–8 at 4000, 16000,
  32000, 54000, 143000 (E1m had the same five) and 128; L9–16 at 512 and 143000; L17–23 at 512
  and 2000. Cell means −0.007 to +0.001, inside the tight-group leak (either sign, up to 0.14 at
  full alignment). The full view keeps L1–8 only at 512 and 16000.
- **No membership effect shown**: the other 20 mixed cells.
- **Not separable** (*too few*): 256 in L1–8, 64 and 1000 in L9–16, 1000 in L17–23, 64 in L1–8.
- **The MLP**: E1m's causal L9–16 pull at 128–2000 (P at all four read) becomes mixed except 2000 (p); its late
  L9–16 push (x x X X X) keeps 16000 and 54000 (x); its L1–8 pull from 16000 is P P P p, stronger
  than E1m's (. p . .). Not part of the rule's reading; quoted beside.

**What this does not say.** Only the idealised kernels (unit LN1 rows, `V = I`) are removed, not a
real head's own QK, position or V: "beyond the group-blind pulls" means those five. Unmatched
fellows (about half) are not read. Signs only, no null distribution for `X_p`. One seed, 7 v1
passages, tier 1. Group-blind pulls were not planted on the real frames (amendment (iv); parked).

**Re-run.** `data/p10/e1p_project_2026-10-09/run.sh` (resumable; `--first-only` for the gate) then
`python tools/run/p10_e1p_project.py report --out <dir> --e1m data/p10/e1m_match_2026-10-09
--u2-attn data/p1e/u2_attn_2026-10-07`. Tests `tests/test_p10_e1p_project.py` (frame equals E1's,
residual orthogonal and in-span moves vanish, empty basis leaves E1m's score, the causal basis
blind to later rows, **planted group-blind pulls outside the basis ≈ 0 in both views and both
geometries**, members survive, the removed share).

### 1.37 OV1, the OV cut — **with every head's OV cut to its attractive part (`S₊`, in LN1's folded frame), the residual stream collapses into a few groups at step 16000 in L9–24 (2.5–3.4 per layer against base's ~15), and c3x's groups merge in every passage there, against random cuts of the same rank and size; the repulsive-only cut merges fewer than its controls (16000 L9–16). By the rule, at 16000 the OV's repulsive part keeps the stream from collapsing, c3x's groups among the rest; that it is c3x's groups in particular is not shown. 4000 L17–24 and 8000 L9–16 lean the same way (not a reading). Mixed at 64–2000, where `S₋` carries the most energy. From 32000 random cuts dissolve the groups too: no reading. Beside the rule: `att` moves the stream 2–3× as far as its controls, so "the sign" is not separated from "moved further"** *(`design-10.md` "OV1" and its amendment after `/challenge-pr` on #179; rule `773c6f1` before any cut-model pass, producer `d23325b`; Blocked 31 (f), the user's pick 2026-10-10, which closes E1)* *(Corrected after `/challenge-pr` on #179, findings 1–3: the first title read 8000–16000 in L9–24, counted leans as readings, said the repulsive-only cut "separates" the groups (it merges fewer than its controls, still 0.26), and said "keeps c3x's groups apart" where the whole stream collapses.)*

**What ran.** `tools/run/p10_ov1_cut.py run`: per (step, passage) 23 GPU passes (float32, TF32
off): `base`, `att` (each head's `K = W_O W_V diag(γ)` replaced by `S₊`, the positive part of
`S = sym(Π K Π)`), `rep` (`−S₋`), and 10 + 10 controls (`n₊` / `n₋` of `S`'s eigenpairs drawn at
random, signs kept, scaled to `‖S₊‖` / `‖S₋‖`); every head of every block at once, QK, MLPs, LNs
and each head's constant unchanged. c2a (level-set, centred, size 2) on each arm's `hs[L]` at R0's
kept offsets, R9's stored c2a linked to it by R6's `link_layer_pair` (containment ≥ 0.5): each c3x
group record kept (stable), merged (merge / tangle), split or dead. 18 steps × 7 v1 passages =
126 records, ~35 min. Math: `tools/math_checks/ov_cut_ov1.py` (5/5: the folded map, the plane, the
inertia bound by draws, the write-back, the split).

**Inputs.** R9's label source (summary sha256 `5b758a2c`), Stage 0's v1 runs, R0's kept offsets.
Output `data/p10/ov1_cut_2026-10-10/` (`records/`, `heads/`, `report.json`, `report.txt`,
`plan.json`, `run.sh`, `run.log`); producer blob `tools/run/p10_ov1_cut.py` at `d23325b`
(`b52f7b58aa`); every record carries `d23325b`. **First checks pass:** every base pass matches
Stage 0 (E1's checks); base's c2a equals the stored c2a at all 24 layers of all 126 records (none
refused); the worst written-map read-back is 7.0e-8 of `‖S'‖` (bound 1e-4); the first record
(512, `wiki_paragraph`) was opened before the rest: 182 c3x records, every arm off base, none
all-stable. *Departure, operational:* one process ran out of GPU memory loading step 64 after
seven steps (earlier models not freed: they sit in reference cycles, and the loop called
`empty_cache()` without `gc.collect()`); the remaining 11 steps ran one process per step (resume
skips written records; `run.sh`). Fixed after the run (`gc.collect()` in the loop; the records'
code is unchanged otherwise). Re-run: `run.sh`, then `report --out <dir>`.

**The heads (median over 384, `heads/`).** Every head has `n₊ = n₋ = 64` at every step (full
inertia both ways), so `ctl+` and `ctl−` both draw 64 of 128 pairs and differ only in norm.
`‖K − S‖` ≈ 0.66–0.71 `‖K‖`: the antisymmetric and off-plane part, which every arm drops, carries
about half of each head's energy. `‖S₊‖ / ‖K‖` 0.50 to 256, 0.45 at 512, **0.33–0.35 at
1000–2000**, back to 0.49 by 143000 (`‖S₋‖` the mirror): §3.12 A's repulsive phase, much milder in
`S` than in the eigenvalues (there the median head is 0.000 attractive at 1000–2000).

**Labels** (primary 64–143000; `D` = the arm's merged share less its controls' mean, per passage;
chance per arm over the 33 readable cells: 0.7 full labels and 4.7 leans expected, observed 4 and
7 (`att`), 4 and 8 (`rep`); the chance line assumes independent passages, but all 7 at a step
share the same 21 cut models, so it overstates the surprise (#179 finding 5)):

| window | `att` vs `ctl+` | `rep` vs `ctl−` | reading (rule) | merged `att` / `ctl+` | kept `att` / `ctl+` |
|---|---|---|---|---|---|
| 64–2000, every band | mixed (2000 L1–8 an isolated lean *separates*) | mixed (256 L9–16, 2000 L17–24 isolated leans) | not OV repulsion | 0.10–0.44 / 0.02–0.49 | |
| 4000 L17–24 | leans merges (isolated) | mixed | a lean only (not a reading) | 0.62 / 0.28 | 0.11 / 0.39 |
| 8000 L9–16 | leans merges (`homer_iliad` D −0.78) | mixed | a lean only (not a reading) | 0.68 / 0.38 | 0.10 / 0.34 |
| 8000 L17–24 | mixed (loses) | mixed (loses) | not OV repulsion | 0.64 / 0.35 | 0.12 / 0.34 |
| **16000 L9–16** | **merges** (D +0.54 to +0.77) | separates: merges fewer than `ctl−` (0.26 / 0.39, D −0.05 to −0.20) | **repulsion keeps them apart** | 0.89 / 0.25 | 0.01 / 0.41 |
| **16000 L17–24** | **merges** | mixed | **repulsion keeps them apart** | 0.74 / 0.23 | 0.08 / 0.35 |
| 32000–143000 L9–24 | separates / leans separates | separates / leans separates | not OV repulsion, **‡ the random cut dissolves the groups too** | 0.29–0.46 / 0.57–0.76 | |
| L1–8 from 4000 | mixed | mixed (32000 *separates*, 4000 and 54000 leans) | not OV repulsion | | |

0–32 are too few (c3x has < 6 readable passages in most bands), beside only; so are 256 L1–8
and 1000 L9–24.

**Beside, not labels.** (i) *What "merges" is at 16000:* the `att` model has 2.5 (L9–16) and 3.4
(L17–24) groups per layer against base's 14.5 and 15.9, the largest holding 0.55 / 0.47 of the
kept tokens, noise 0.10 / 0.19 against 0.41 / 0.48: a collapse to a few groups, the theory's
attractive end (`lit-10.md` §19 row 3). It starts earlier than the labels: at 4000 L17–24 `att`
has 5.0 groups against 14.2. (ii) **The controls match the cut's weights, not its effect.**
`‖hs_arm − hs_base‖ / ‖hs_base‖` (layer mean): `att` 1.3–1.4 at 2000, 1.8–1.9 at 4000, 2.2–3.2 at
8000–16000, against the controls' 0.83–1.15. So where `att` merges, its stream is also 2–3× as far
from base as the random cuts'; "the sign does it" is not separated from "the cut moved the stream
further" (both are what an attractive-only OV does, but a control matched in effect would be
needed to say which). From 32000 every cut blows the stream up (`att` 10–17, controls 3–7, `rep`
~1.1): the model there is far off its input distribution under the cuts, which is why the controls
dissolve the groups. (iii) The theory's stated direction (most merging at 512–4000, where `S₋`
carries the most) does not hold: 512–2000 are mixed.

**What it says.** At 16000, in the middle and late layers, the OV's repulsive part is what keeps
the stream from collapsing into a few groups: cut to `S₊`, c3x's groups merge with the rest; cut
to `−S₋`, fewer merge than under random cuts; random cuts of the same rank and size sit between.
That is the parked item's "repulsion keeps them apart" at one step (4000–8000 lean the same way),
with caveat (ii), and for the stream as a whole: whether c3x's groups go more than other groups
is not measured (only c3x's kinds are stored; #179 finding 3). Elsewhere the cut does not read:
early (≤ 2000) the sign makes no consistent difference against random cuts, and late (≥ 32000)
the cuts wreck the stream. **It does not:** say what holds the groups where the cut is mixed;
follow the cut model's own groups (stored groups are linked, not re-defined); read the loss; test
anything. One seed, 7 passages, tier 1.

### 1.38 OV1s, the sign at a fixed subspace — **against its exact sign flip (`−S₊`: the same eigenvectors, the same size), the attractive-only cut merges c3x's groups more at 4000 L17–24 and 8000–16000 in L9–24, in every readable passage: there the sign does it at fixed size, though `−S₊` mostly dissolves c3x's groups rather than keeping them (42–50 % die at 16000). With the rest of the OV kept, removing only the repulsive part (`K + S₋`) merges more than removing only the attractive part (`K − S₊`) at 8000–32000 in L9–24 (and at 64 and 2000 L9–16, 54000 L9–16, 143000 L1–16); `S₋` is the larger part there (0.57–0.62 of `‖K‖` against 0.39–0.44), so that comparison does not separate the sign from the size. c3x's groups are not singled out: where groups merge they merge no more than the other stored groups, by the rule (one exception, 143000 L9–16, not read as a finding). Beside the rule: `S₊` moves the stream 2–3× as far as `−S₊` (and `K + S₋` ~2× `K − S₊`), so "the sign" is still not separated from "moved further"** *(`design-10.md` "OV1s" and its amendment after `/challenge-pr` on #183; rule `6278c39` before any pass, producer `508573b`; STATE.md Blocked 32 (a′), the user's pick 2026-10-10)* *(Corrected after `/challenge-pr` on #183, findings 1–3 and 5: the first title read S2 as support for the sign without its size tilt, called S3's* mixed *"the stream, not c3x", left out `−S₊`'s deaths, and said "every passage" where two windows read 6 of 7.)*

**What ran.** `tools/run/p10_ov1s_sign.py run`: per (step, passage) 5 GPU passes (float32, TF32
off): `base`; `att` (`S₊`) and `neg` (`−S₊`), written in the weights as OV1 writes them; `norep`
(`K + S₋`) and `noatt` (`K − S₊`), which have rank up to 128 and do not fit a 64-wide head, so
they keep the base weights and a hook adds `Σ_h Σ_j P^h_ij Δ_h x̂_j` to each block's attention
output (each head's own attention weights in that pass; `x̂` off LN1's input). Every stored c2a
group's kind is kept, not only c3x's. 18 steps × 7 v1 passages = 126 records, 709 s wall
(`runner` agent, no edits). Math: `tools/math_checks/ov_sign_ov1s.py` (3/3: the arms' forms on the
plane, `S₊` / `−S₋` / `−S₊`; the rank > k that forces the hook; the hook's term linear in `Δ`).

**Inputs.** R9's label source (summary sha256 `5b758a2c`), Stage 0's v1 runs, R0's kept offsets,
OV1's records for the reproduction check. Output `data/p10/ov1s_sign_2026-10-10/` (`records/`,
`report.json`, `report.txt`, `plan.json`, `run.sh`, `run.log`, `run.log.exit`); producer blob
`tools/run/p10_ov1s_sign.py` at `508573b` (`de75d7294f`). **First checks pass:** every base pass
matches Stage 0 and base's c2a equals the stored c2a at all 24 layers of all 126 records; on the
first record (16000, `wiki_paragraph`), `att` written through the hook (base weights,
`Δ = S₊ − K`) matches `att` in the weights to 7.9e-7 of `‖hs‖` with the same kind for all 465
stored records, and `att`'s c3x kinds equal OV1's stored record for all 213. Re-run: `run.sh`.

**Labels** (primary 64–143000; values per passage; full labels only; the 7 passages share the
step's cut models, so the chance line, 1/64 full label per cell at n = 7, overstates the
surprise):

| window | S1 `att` − `neg` | S2 `norep` − `noatt` | S3a / S3b, c3x − rest | merged `att` / `neg` | merged `norep` / `noatt` | rest merged `att` / `norep` | `‖Δhs‖/‖hs‖` `att` / `neg` / `norep` / `noatt` |
|---|---|---|---|---|---|---|---|
| 64–2000 | mixed | **merges** at 64 and 2000 L9–16, else mixed | mixed | 0.10–0.44 / 0.09–0.36 | | | `att` 0.4–1.4 |
| 4000 L9–16 | leans merges (not read) | mixed | mixed / leans c3x less | 0.53 / 0.26 | 0.46 / 0.23 | 0.52 / 0.52 | 2.0 / 1.0 / 3.0 / 0.7 |
| 4000 L17–24 | **merges** (+0.15 to +0.79) | mixed | mixed / mixed | 0.62 / 0.18 | 0.36 / 0.28 | 0.60 / 0.39 | 1.8 / 1.1 / 2.3 / 0.8 |
| 8000 L9–16 | **merges** (+0.08 to +0.80) | **merges** (+0.31 to +0.76) | mixed / leans c3x more | 0.68 / 0.25 | 0.72 / 0.17 | 0.74 / 0.72 | 2.6 / 1.1 / 2.2 / 0.8 |
| 8000 L17–24 | **merges** | **merges** | leans c3x less / mixed | 0.64 / 0.26 | 0.63 / 0.23 | 0.72 / 0.71 | 2.2 / 1.1 / 1.9 / 0.9 |
| **16000 L9–16** | **merges** (+0.35 to +0.82) | **merges** (+0.16 to +0.81) | mixed / mixed | 0.89 / 0.27 | 0.65 / 0.22 | 0.91 / 0.68 | 3.1 / 1.4 / 2.1 / 1.1 |
| **16000 L17–24** | **merges** (+0.17 to +0.70) | **merges** (+0.48 to +0.91) | mixed / mixed | 0.74 / 0.21 | 0.91 / 0.23 | 0.84 / 0.89 | 2.9 / 1.2 / 2.2 / 1.1 |
| 32000 L9–24 | mixed (S3a *c3x less* at L9–16, not read: S1 mixed) | **merges**, ‡ at L17–24 | mixed | 0.39–0.46 / 0.32–0.39 | 0.70–0.76 / 0.28–0.29 | | 10–13 / 1.2–1.3 / 2.8 / 1.3–1.6 |
| 54000–143000 | **separates** at 54000 L9–16 and 143000 L17–24 (`att` wrecks the stream) | **merges** at 54000 L9–16 ‡, 143000 L1–8 and L9–16 | 143000 L9–16 S3b **c3x more** (+0.05 to +0.24) | 0.29–0.34 / 0.41–0.59 | 0.42–0.80 / 0.20–0.45 | | 5–17 / 1.0–2.1 / 2.3–9.5 / 1.3–2.0 |
| L1–8 | mixed (16000, 143000 leans) | mixed, but **merges** at 143000 | mixed | | | | |

‡ the flipped arm (`neg` / `noatt`) keeps < 0.2 of c3x's records. 0–32 are too few in most bands
(beside); so are 256 L1–8 and 1000 L9–24.

**Beside, not labels.** (i) *`neg` merges about as much as OV1's random controls, and mostly
dissolves the groups:* at 16000 it merges 0.27 / 0.21 of c3x's records (L9–16 / L17–24), OV1's
`ctl+` 0.25 / 0.23, and it moves the stream a little further than they did (1.2–1.4 against
0.83–1.15). It keeps only 0.26 / 0.24 (just above the 0.2 flag) and **42 % / 50 % die** (8000:
28 % / 39 %); `noatt` the same (42 % / 43 % at 16000). So S1 is "`S₊` merges where `−S₊` mostly
dissolves", not "`S₊` merges where `−S₊` keeps". (ii) **"Moved further" stands.** The
rule's beside condition (`neg` moving the stream as far as `att` where S1 merges) holds in no
window: `att` 1.8–3.1, `neg` 1.1–1.4. At the same weights the positive sign moves the stream 2–3×
as far: that is what an attractive-only OV does, and it is now a fact about the sign, not about
the controls, but whether the merging goes beyond what moving that far does still needs an
effect-matched control (Blocked 33 (a)). c2a clusters centred rows, so an exactly common shift
of every token (e.g. through attention to position 0, most of attention from 4000) moves
`‖Δhs‖` but cannot merge groups: part of the 2–3× may be such a shift, and a centred `‖Δhs‖` is
the fairer effect measure (not stored; #183's open question). S2 has the same shape (`norep` ~2×
`noatt`) and **is tilted towards merging**: `S₋` is the larger part from 2000 (OV1's median head,
`‖S₋‖` 0.57–0.62 of `‖K‖` at 4000–16000 against `‖S₊‖` 0.39–0.44), so `K + S₋` removes more of
the OV than `K − S₊`, which alone could make it merge more. S2 says "removing the repulsive part,
the larger one, merges", not "the sign". (iii) *c3x's groups are not singled out:* S3's *mixed* means
the every-passage rule was not met, not that c3x and the rest behave the same, and the rest is a
different population (bulk, unstable, unmoving groups among them). What the values show: at 16000 the rest of the stored
groups merge 0.91 / 0.84 under `att` (c3x 0.89 / 0.74) and 0.68 / 0.89 under `norep` (c3x 0.65 /
0.91); the single differences c3x − rest are −0.10 to +0.02 there. Under `att` at 16000 the rest
is near 1, so S3a has little room; under `norep` it does not, and S3b is mixed too. (iv) *Late:*
from 32000 `att` blows the stream up (10–17) as in OV1, so S1's late *separates* is `att`
dissolving the groups, not a sign effect; `norep` moves it 2.8–9.5 there, so S2's late *merges*
carry the same off-distribution caveat. (v) *143000 L9–16, S3b c3x more:* one of 2 full labels in the 66 S3
cells read (the other, 32000 L9–16 S3a, sits where S1 is mixed), where `norep` moves the stream
9.5×; about one is expected by chance across them. Named by the rule ("specific to c3x's groups there"), not taken as a finding.

**What it says.** OV1's 16000 reading is the sign: at the same eigenvectors and size, `S₊`
collapses the stream and `−S₊` mostly dissolves the groups instead, and that now holds at 4000
L17–24 and 8000 too, where OV1 had only leans. Removing only the repulsive part, with the
antisymmetric half kept, merges the groups at 8000–16000 (and on into 32000, off distribution),
but it removes the larger part, so it adds no sign evidence of its own. In none of those windows do
c3x's groups merge more than the other stored groups by the rule: c3x's groups are not singled
out. **It does not:** match the effect (the positive sign moves the stream 2–3× further at the
same weights, part of it possibly a common shift), hold the size in S2, re-define groups on the
cut model, or test anything. One seed, 7 passages, tier 1.

### 1.39 OV1d, a dose curve at matched centred distance — **at matched centred `‖Δhs‖`, `S₊` merges c3x's groups more than `−S₊` at 8000 L17–24 (7 of 7 passages), and still does with position 0's attention channel left at base: there the sign is not the distance moved and not one shift through the sink. 4000 L17–24 also labels *merges*, but a merged share of distance alone gives the same label on its distances, so it is not read. At 16000, where OV1 read "repulsion keeps the stream from collapsing", it is not shown: L17–24 is mixed (`−2·S₊` and `−3·S₊` move the stream as far and merge 0.38–0.57), L9–16 and 8000 L9–16 lean. Every arm of the curve, the OV removed included, sits about one stream-size from base, so the match is made among far-moved arms, mostly by interpolating between t = 0.5 and 1** *(`design-10.md` "OV1d"; rule `204806a` before any pass, producer `dbbd8ec`; STATE.md Blocked 33 (a), the user's pick 2026-10-10)* *(Corrected after `/challenge-pr` on #184, findings 1–2: the first title read 4000 L17–24 too, a label a distance-only convex curve also reaches, and read M0 at 16000 L9–16 where M only leans.)*

**What ran.** `tools/run/p10_ov1d_dose.py run`: per (step, passage) 15 GPU passes (float32, TF32
off): `base`; family `w`, each head's map `t·S₊` in the weights, t ∈ {−3, −2, −1, −0.5, 0, 0.25,
0.5, 1}; family `z`, OV1s's hook with `Δ = t·S₊ − K` and column 0 of each head's `P` zeroed in
`Δ`'s term, t ∈ {−2, −1, 0, 0.25, 0.5, 1}. Steps 4000, 8000, 16000 × 7 v1 passages = 21 records,
~6.5 min wall (`runner` agent, no edits). Math: `tools/math_checks/ov_dose_ov1d.py` (4/4: `t·S₊`'s
form; `z` sends key 0 through `K` and leaves token 0 at base; centring removes a common shift; c2a's
frame does not, so `dz` is beside).

**Inputs.** R9's label source (summary sha256 `5b758a2c`), Stage 0's v1 runs, R0's kept offsets,
OV1s's records for the reproduction check. Output `data/p10/ov1d_dose_2026-10-10/` (`records/`,
`report.json`, `report.txt`, `plan.json`, `run.sh`, `run.log`, `run.log.exit`). **First checks
pass:** every base pass matches Stage 0 and base's c2a equals the stored c2a at all 24 layers of all
21 records; on the first record (16000, `wiki_paragraph`) the hook with column 0 kept matches `w+1`
in the weights to 7.9e-7 of `‖hs‖` (465 / 465 kinds), `w+1` and `w-1` reproduce OV1s's `att` and
`neg` for 465 / 465 records each, and every `z` arm is off its `w` partner (0.35 for `z+1`,
0.74–1.20 for the rest). Re-run: `run.sh`.

**Labels** (S1's five windows read; `D` per passage = c3x's merged share, positive side less
negative, at matched `dc`; "distance-only" = the label with `m` replaced by `d²` or `exp(3d)` on the
same distances, the amendment after `/challenge-pr` on #184; direct = `w+0.5` − `w-0.5`, no
interpolation, positive passages):

| window | M (`w`) | `D` per passage | distance-only M | direct | M0 (`z`) | `D` per passage |
|---|---|---|---|---|---|---|
| 4000 L17–24 | merges, **not read** | +0.09 to +0.49 (7) | `d²`, `exp(3d)` merge | 4 / 7 | merges (beside) | +0.13 to +0.62 (7) |
| 8000 L9–16 | leans merges (not read) | −0.14, else +0.03 to +0.46 | mixed | 5 / 6 | leans merges | −0.12, else +0.06 to +0.60 |
| **8000 L17–24** | **merges** | +0.06 to +0.55 (7) | mixed | 7 / 7 | **merges** | +0.10 to +0.47 (7) |
| 16000 L9–16 | leans merges (not read) | −0.03, else +0.09 to +0.42 | `d²` merges | 4 / 6 | merges (beside) | +0.22 to +0.61 (6) |
| 16000 L17–24 | mixed | 4 of 7 positive (−0.08 to +0.53) | `d²` merges | — | mixed | 5 of 7 positive |

Matched points per passage: M 3–6, M0 1–3. Outside S1's windows (printed, not read): 4000 L9–16
leans merges on both; L1–8 too few or mixed. Chance at n = 7: 1/64 full label per cell
(passages share the step's cut models, so it overstates the surprise).

**The curves** (passage means, `w` family; `m` merged / `dc` centred distance):

| window | `w-3` | `w-2` | `w-1` | `w-0.5` | `w+0` | `w+0.25` | `w+0.5` | `w+1` |
|---|---|---|---|---|---|---|---|---|
| 4000 L17–24 | 0.19 / 1.10 | 0.13 / 1.11 | 0.18 / 1.06 | 0.27 / 1.03 | 0.30 / 1.00 | 0.35 / 0.98 | 0.37 / 0.98 | 0.62 / 1.25 |
| 8000 L17–24 | 0.23 / 1.25 | 0.24 / 1.46 | 0.26 / 1.13 | 0.27 / 1.05 | 0.28 / 1.02 | 0.35 / 1.00 | 0.50 / 1.02 | 0.64 / 1.72 |
| 16000 L9–16 | 0.41 / 1.92 | 0.61 / 3.73 | 0.27 / 1.85 | 0.25 / 0.96 | 0.26 / 0.93 | 0.31 / 0.97 | 0.42 / 1.07 | 0.89 / 3.74 |
| 16000 L17–24 | 0.57 / 1.30 | 0.38 / 2.07 | 0.21 / 1.42 | 0.23 / 1.10 | 0.20 / 1.03 | 0.21 / 1.01 | 0.28 / 1.07 | 0.74 / 2.48 |

The full table, `z` and kept / death / `rel` / `dz` included: `report.txt`.

**Beside, not labels.** (i) ***`dc` barely spreads.*** Removing the OV (`w+0`) already moves the
centred stream 0.9–1.0 of its own size, and every arm from `w-1` to `w+0.5` stays within 0.9–1.45
(except `w-1` at 16000 L9–16, 1.85). So the curve does not pass near base, and most matches set a
negative arm against the positive branch's segment from `w+0.5` to `w+1`, linear across a gap where
`m` rises by 0.14–0.47. If `m` is convex in `dc`, that line sits above the true curve and every
passage leans positive with no sign effect at all: the distance-only column. At 4000 L17–24 it
reaches *merges*, and the direct pair at nearly equal `dc` (`w+0.5` against `w-0.5`, no
interpolation) is positive in only 4 of 7 passages (means 0.37 / 0.27); at 8000 L17–24 no
distance-only curve merges and the direct pair is 7 of 7 (0.50 / 0.27). The 4000 values (+0.09 to
+0.49) are larger than the null's (median ≤ +0.05, `/challenge-pr` on #184), so an effect there is
possible, but its 7/7 count is not evidence of one. (ii) ***At 16000 a large negative
dose merges too.*** `w-2` reaches `w+1`'s distance at 16000 L9–16 (`dc` 3.73 against 3.74) and merges
0.61 against 0.89; at L17–24 `w-3` merges 0.57. Moving the stream far, in either sign, merges c3x's
groups there, and that is what makes OV1's flagship window mixed. (iii) ***The rule's "dissolves"
flag misfires on `w+1` / `z+1`:*** their kept share is < 0.2 because they *merge* (death 0.09–0.26).
It was OV1's flag for a flipped or control arm. The arms that do dissolve are `w-2` / `w-3` at 8000
L17–24 (death 0.55–0.58) and `w-1` / `z-1` at 16000 L17–24 (0.54 / 0.57). (iv) ***Position 0's
channel.*** `z+1` is 0.35 off `w+1`, and `z+t` for t ≤ 0.5 is 0.74–1.20 off its partner: with the
rest of the OV cut, position 0's base channel moves the stream a lot. Where M is read (8000
L17–24) the sign effect survives with it at base. M0 also merges at 4000 L17–24 (no distance-only
curve reaches it there) and 16000 L9–16, but M is not read in either, so by the amendment those are
beside. (v) M0 rests on 1–3 matched points per passage.

**What it says.** At 8000 in L17–24 the attractive-only OV merges c3x's groups more than its sign
flip at the same centred distance, and not through position 0: there, OV1s's "the sign" survives
the effect match. At 4000 L17–24 it may, but the label is reachable by distance alone. At 16000, OV1's own window, it does not: scaled up, `−S₊` moves the stream
as far and merges the groups too, so "the OV's repulsive part keeps the stream from collapsing" is
not shown beyond the distance moved at 16000. **It does not:** match near base (every arm is far);
check the interpolation between t = 0.5 and 1 (no point inside it); hold the death share; read steps
other than 4000–16000; test anything. One seed, 7 passages, tier 1.

### 1.40 The OV thread, closed — **at tier 1: the sign of the OV's attractive part matters beyond the distance it moves the stream at 8000 L17–24 (7 v1 passages); not shown at 16000; c3x's groups not singled out** *(`STATE.md` Blocked 34 (b), the user's pick 2026-10-10; writing only, no pass)*

| claim | stands? | where |
|---|---|---|
| cut to `S₊`, the stream collapses at 16000 L9–24 | measured; not separated from the distance moved | §1.37, §1.39 |
| `S₊` merges more than `−S₊` at the same size | yes (4000 L17–24, 8000–16000 L9–24), but `S₊` moves the stream 2–3× as far | §1.38 |
| the sign beyond distance (matched centred `‖Δhs‖`) | 8000 L17–24, also with position 0 at base; 4000 L17–24 not read; 16000 not shown | §1.39 |
| what 8000 L17–24 rests on | one measured dose pair at nearly equal distance, `w+0.5` against `w-0.5` (`dc` 1.02 / 1.05, merged 0.50 / 0.27), positive in 7 of 7 passages, and no distance-only curve merges there; the interpolated matches agree. All 7 passages share one cut model per step | §1.39 "Labels", "Beside" (i) |
| c3x's groups in particular | not shown in any of the three | §1.37–§1.39 |

**Closes unanswered:** what removing the repulsive part does at 16000 beyond the distance moved
(the full-cut question). **Dropped with the thread:** the finer dose, the matched death share,
`--first-only`, effect-matched controls, one block at a time (`handoff-10.md` "OV thread closed").
**Never run:** `V = ±I` put into Pythia's heads (only the idealised synthetic controls have it);
the Rényi-centre scan (F13) on the cut models (the user asked 2026-10-10; F13 starts on the stored
base activations). Limits: one seed, 7 passages, 410m (an exploration rung), every arm ~1
stream-size from base.

### 1.41 F13, the centre scan, with the cross (A9) and coverage (F15) — **no cell reads anchor and ballast: ballast is testable in 5 cells and none reads it. With position divided out and the sink left out, the strong Rényi centres (tokens farther than δ from every predecessor) receive more attention than other kept tokens at 64–128 in L1–16 and at 1000–8000 in L17–23, and less late (L1–8 from 8000, L9–16 from 32000, L17–23 from 54000); the arc holds with a fixed 10 % centre share (post hoc), the late "less" is a lean in a threshold-free rank correlation, and across frames and c 1.5–2 it is shared only by L1–8 from 16000. Late the centres are attended less than c3x's non-centre members too, the handoff's falsifier. At a fixed δ in 1024 dimensions the centre count is close to all-or-nothing, so F13's count and F15 read in few cells** *(rule `design-10.md` "F13", `9f1c525`, before any centre was computed; amended three times before any statistic was read, once after `/challenge-pr` on #187)*

**Input.** Stage 0's stored activations and attentions (`stage0_index.json`), the 7 v1 passages at
the 18 steps, R0's kept offsets and the R9 source's c3x / c2 labels
(`data/p10/reread_r9_2026-10-08/labels`, its summary sha in `meta.json`), LN1 weights per step. No
forward pass. Primary frame unit LN1 rows, δ = 2·3.5^−½ = 1.07 rad; the γ-free centred sphere and
c = 1, 1.5 beside. 200 random arrival orders (position 0 first) per (step, passage); their mean
strong count matches the exact `Σ 1/(a_x+1)` (`tools/math_checks/renyi_f13.py`, 8/8) within 3 SE in
all but 4 of 55,566 records. Output `data/p10/f13_centres_2026-10-10/` (126 records, code
`f0ce454c465c`, `report.txt`, `summary.json`); ~4 min on 14 CPU workers.

**The scale sets what can be read.** The kept tokens are unique tokens, near-orthogonal in 1024
dimensions, so at a fixed δ nearly all of them are strong centres or nearly none. At c = 2 the
median share is 1.00 at L0–1 at every step, ~0 from L6 at steps 0–32, 0.4–0.8 at 1000–8000 and
0.03–0.3 from 32000; c = 1 gives ~1.0 almost everywhere, c = 2.5 ~0 beyond L0. F13 reads a record
only at 3 ≤ `N_s` ≤ kept/2; A9 reads ≥ 3 centres and ≥ 10 others, so at 2000–8000 "centre" is most
kept tokens (at 8000 L1–8, 56 of 56 layer-records have more than half), and late a 3–30 % tail
(`/challenge-pr` on #187, finding 3). Steps 0–32 have no cell at c = 2 beyond L1–8 (A9 *mixed*).

| row (c = 2, unit LN1) | label | cells (band medians over passages) |
|---|---|---|
| A9 `S_c`: strong centres against other kept tokens, matched position bins | **attended more** | 64 L1–16; 128, 2000 L9–16; 1000–8000 L17–23 (+0.03 to +0.43 log units) |
| | **attended less** | 8000–143000 L1–8; 32000–143000 L9–16; 54000–143000 L17–23 (−0.15 to −0.95) |
| A9 `S_b`: c3x members that are not centres against non-members | **attended more** at 64 L9–16 and 512 L1–8; *mixed* or too few elsewhere; one *isolated lean less* (2000 L17–23) | 64–143000 |
| A9 `S_cm`: centres against c3x members | attended more 2000–4000 L17–23; **attended less** 16000–143000 L1–8, 32000 and 143000 L9–16, 54000 L17–23 | |
| A9 reading (the rule's, amended) | "centres attended, members not ballast" (ballast tested): 64 and 128 L9–16, 2000–8000 L17–23. "Centres attended, ballast not read" (`S_b` too few): 64 L1–8, 1000 L17–23, 2000 L9–16. "Centres not sinks" elsewhere; with the falsifier (H-ANCHOR/BALLAST does not hold) at 16000–143000 L1–8, 32000 and 143000 L9–16, 54000 L17–23 | |
| F13 `D_N`, strong, against a random order | more centres at 64 L9–16, 256–512 L1–8, 16000 L1–8, 143000 L17–23; leans fewer at 32000–54000 L9–16; mixed or too few elsewhere | |
| F13 `D_N`, ordinary | **more centres in every readable cell, step 0 included** (so "at init" from step 2) | the causal stream is not exchangeable before training |
| F13 `D_I`, strong | later than a random order at 32000–143000 L9–16 (+0.05 to +0.10 of the passage); earlier at 143000 L17–23; mixed before 16000 | |
| F15, strong centres of each record's first in-range layer, followed through depth | captures more at 64–128 L9–16 and 512 L17–23; less at 0–2 L9–16 (at init); *mixed* or count-dependent (the order null and the count-matched draws disagree) in most cells | |
| F15, L8's centres | strong: captures more at 128 and 2000–8000, L9–23; ordinary: captures more in L9–16 at 4 and 64–143000, at init | |

**Beside.** The γ-free sphere agrees on `S_c` (more at 64–128 L1–16 and 1000–8000 L17–23; less in
L1–8 from 8000 and L9–16 from 32000) and on `S_b` (the same isolated lean only). At c = 1.5 `S_c` is
more at 64 L9–23 and 1000–4000 L17–23, less in L1–8 from 16000 and at 143000 L17–23. On c2 `S_b`
is attended more or leans more at 32–64, mixed after. **The T2 tokens** (each prose passage's first
`.`, and the `\n` massive tokens) are strong centres in 50–86 % of L9–16 at 64–1000 and in none at
2000–4000, where they become sinks (log ρ +3.1 to +3.3; position 0 +2.3 to +3.7 from 2000). At L12
they then sit 0.20–0.57 rad from position 0, their nearest predecessor: the sink's direction
(checked at 512, 2000, 4000, 143000; at 143000 only the two `\n` do). c3x's members are strong
centres in 97 of 2,963 member-layers at 512 (L9–16), 983 of 2,026 at 4000, 263 of 2,488 at 143000.

**What it says.** The theory's "strong centres serve as primary attractors" (`lit-10.md` §11.2)
would have them attended. In the trained model, with the sink out and position divided out, a token
far from every predecessor is attended more only early (64–128) and in a middle window in the deep
layers (1000–8000), and less late, the reverse of the attractor reading. H-ANCHOR/BALLAST ("one
attended anchor plus ignored members", `questions-10.md` §1.1) has no cell: c3x's non-centre
members are not attended less. **What it does not say.** A strong centre at a fixed δ here is "a
token unlike everything before it", not a cluster nucleus: c3x's members are rarely centres outside
1000–8000. The order null keeps the cloud and moves the order, so `D_N`'s "more" is
non-exchangeability (position, causal averaging), not content, and the ordinary rule's "more" is
already at init. No test; one seed; 7 passages; tier 1. Not run: `⟨Qx, Ky⟩` (`design-10.md` "F13":
it is not `core/ln_frame.py`'s Gram), F14, Lemma 5.1's stationarity, F20.

**After `/challenge-pr` on #187 (accept with changes; post-hoc checks beside, not labels;
`tools/run/p10_f13_review.py`, `review.txt`).** All at c = 2, unit LN1, by the same sign rule.

| check (finding) | result |
|---|---|
| a fixed 10 % centre share, not a fixed δ (3) | the same arc: more at 32–128 L1–16 and 64–128 / 1000–8000 L17–23; less in L1–8 from 8000, L9–16 from 16000, L17–23 from 54000. The arc is not the fixed δ |
| rank correlation of log ρ with the nearest-predecessor distance, position partialled out (3) | positive at 32–128 L1–23, 1000–4000 L9–23 and 8000 L17–23; late only *leans negative* (L1–8 from 8000, L9–16 at 32000–143000), L17–23 mixed: the late "less" sits in the far tail, not across the range |
| predecessors restricted to kept tokens (4) | ≤ 2 % of non-centres have position 0 or a T-token as nearest predecessor at any step; `S_c` and the rank correlation keep their labels. Not the sinks' direction |
| 16 position bins; 8 with the first dropped (5) | the same labels (drop-first: 32000 L17–23 mixed, 143000 L17–23 too few). A unit test bounds the leak under a smooth trend by the widest bin's spread |
| robustness of the late "less" (2) | in ln1 c = 2, the γ-free sphere c = 2 and ln1 c = 1.5 together only L1–8 from 16000; L9–16 is mixed at c = 1.5 and L17–23 too few in the sphere frame |

Stage 3 ran on Stage 0's v1 dirs only; the pilot sweep (its "both sweeps") is not run.

**Re-run:** `OMP_NUM_THREADS=1 python tools/run/p10_f13_centres.py run --out <dir> --workers 14`, then
`report --out <dir>`, then `python tools/run/p10_f13_review.py --out <dir>`; tests
`tests/test_p10_f13_centres.py` (12).

### 1.42 F13r, what the late "attended less" centres are — **not rare tokens. Late, the strong centres are rarer in the Pile than position-matched kept tokens, but `S_c`'s "less" keeps its sign under frequency strata and a linear frequency adjustment in every late cell, in both frames. In L9–23 it keeps its size too, because there rare non-centres are attended more and frequency pushes the other way. In L1–8 frequency alone takes 14–24 % of the gap (against a covariate-free linear reference) and frequency, class and place in the sentence together 24–51 %, leaving a lean** *(rule `design-10.md` "F13r", `c370a1b`, before any feature was joined to a centre; amended once at the tests, before any record was read)*

**Input.** F13's records (`data/p10/f13_centres_2026-10-10`, code `f0ce454c465c`), their stored
strong centres at c = 2 (unit LN1 primary, the γ-free sphere beside), log ρ recomputed from the
same attentions (position 0 matches the record at every layer). Frequency: unigram counts under
Pythia's tokenizer over the first 10^8 tokens (71,796 documents) of `monology/pile-uncopyrighted`
`train/00.jsonl.zst` (`data/p10/pile_unigram_2026-10-10/`, counts sha `a306bfe95109`; 342 of
50,277 ids never seen, none of them among the 25,236 kept tokens). Output
`data/p10/f13_rare_2026-10-10/` (code `e4d95bf89a57`, `report.txt`, `summary.json`); ~20 s on 14
CPU workers, the count ~1 min.

| row (c = 2, unit LN1; band medians over passages) | late cells (`S_c4` *less*: 8000–143000 L1–8, 32000–143000 L9–16, 54000–143000 L17–23) |
|---|---|
| `C_f`, log10 frequency, centres − others | **centres rarer**: L1–8 and L9–16 at every late step (−0.29 to −0.59, i.e. 2–4× rarer); L17–23 leans rarer to 54000, mixed at 143000 |
| `R_f`, log ρ against lf, non-centres only | L1–8 *leans commoner attended more* (+0.12 to +0.16); **L9–16 and L17–23 commoner attended less** (−0.15 to −0.27): there a rare token is attended more |
| `S_c4` → `S_c\|f` / `S_c~f` | L1–8 −0.13…−0.34 → −0.18…−0.34 / −0.11…−0.25; L9–16 −0.35…−0.48 → −0.40…−0.54 / −0.37…−0.52; L17–23 −0.67, −1.05 → −0.66, −1.04 / −0.61, −0.95. **Survives f in every late cell** (the sign); in L1–8 `S_c~f` is a lean in 4 of 5 late cells |
| linear shrink against `S_c~0` (centre and cubic log position only; added after `/challenge-pr` on #188) | L1–8, 8000–143000: f 10–24 %, sp 0–13 %, cls 9–28 %, all three 24–51 % (sphere 22–72 %). L9–16: f *widens* the gap 9–33 %. L17–23 at 54000–143000: −3 to +6 % |
| place in the sentence | centres later in it at 8000–16000 L1–8 (+1.1 tokens), and later tokens are attended less in L1–8 from 256; **survives sp** in every late cell |
| class | late L1–8 centres are more often continuations (+0.20 to +0.31) and from 32000 fewer word starts; **survives cls** except 8000 L1–8 (unclear) |
| `S_c\|all` (lf, class, sp, cubic log position, jointly) | L1–8 *leans less* at 16000–143000 (−0.13 to −0.22), mixed at 8000; L9–16 and L17–23 *less*, the same size as `S_c~0` |
| `C_id`, merge rank (the old proxy) | agrees with the count: late centres have higher ids (rarer) in L1–8 and L9–16 |

**Beside.** The early "more" cells (64 L1–16, 128 L9–16, 1000–8000 L17–23) survive all three
covariates too, except **cls "carries" at 512 L1–8** (an early "more" cell) **and at 2000 L1–8**
(where `S_c4` only leans less; f and sp *unclear* there, as at 4000 L1–8 for all three), in both
frames. These two are the run's only "carries"; the rule's cls condition asks only for some
composition label, with no direction and no class pull on attention, so they are not read. The sphere frame
gives the same readings, except sp and cls *unclear* at 54000 L9–16 (and sp at 16000 L9–16); its
late L17–23 has too few centres, as in F13. `S_c4`'s late cells are §1.41's `S_c` cells, plus
16000 L9–16 as an isolated lean.

**What it says.** The reading that a late strong centre is just a rare token does not hold. The
centres *are* rarer, so the hunch was right about who they are. In L9–23 a rare non-centre at
the same position is attended *more*, and adjusting for frequency leaves the centre's gap as
large or larger. In L1–8 rare non-centres lean attended less, and the covariates take a part:
frequency a fifth, all three a quarter to a half, a lean left. That is also the one part of the
late "less" F13 found shared across frames and c (§1.41), so its robust core is partly token
properties. **What it does not say.** Why a token far
from every predecessor is attended less late; anything frequency carries that the covariates
miss (length, content words); c = 1.5 (its centre lists are not stored) or the ordinary centres.
The Pile sample is the first 10^8 tokens of one shard, without the copyrighted parts. No test;
one seed; 7 passages; tier 1; post hoc on F13's read output.

**After `/challenge-pr` on #188 (accept with changes, all four taken).** (1) The first write-up
called 2000–4000 L1–8 *unclear* and left out the two cls "carries" (512, 2000 L1–8): stated
above, not read. (2) "Keeps its sign and size" overstated L1–8: the title now gives the shrink.
(3) The linear statistics had no linear reference, so a shrink against the binned `S_c4` mixed
estimators (at 16000 L17–23 `S_c4` −0.01, `S_c~0` +0.12): `S_c~0` added (output regenerated, code
`e4d95bf89a57`, readings unchanged), shrinks above against it. (4) STATE's "turns on it" for
Blocked 35 (a) was overstated: the anchor-and-ballast verdict needs only centres "not attended
more", which no frequency result could change.

**Re-run:** `python tools/run/p10_pile_unigram.py --out <counts dir>`, then `OMP_NUM_THREADS=1
python tools/run/p10_f13_rare.py run --out <dir> --workers 14` and `report --out <dir>`; tests
`tests/test_p10_f13_rare.py` (9).

### 1.43 Stage 3, closed — **at tier 1: H-ANCHOR/BALLAST has no cell (7 v1 passages, Stage 0's dirs). Strong Rényi centres are not attended as anchors with ignored ballast: c3x's non-centre members are not attended less, and late the centres themselves are attended less. Why a late centre is attended less stays open; frequency, class and place in the sentence take part of it in L1–8 only, its one robust band** *(`STATE.md` Blocked 36 (d), the user's pick 2026-10-10; writing only, no pass)*

Each cell list is copied from the row named in "where"; read that row, not this one, for a quote.

| claim | stands? | where |
|---|---|---|
| anchor plus ballast (`questions-10.md` §1.1) | no cell reads it; ballast testable in 5 cells, read in none | §1.41, A9 reading |
| strong centres attended more than other kept tokens (`S_c`) | 64 L1–16; 128 and 2000 L9–16; 1000–8000 L17–23; the arc holds at a fixed 10 % centre share | §1.41, `S_c` |
| strong centres attended less than other kept tokens, late (`S_c`) | 8000–143000 L1–8, 32000–143000 L9–16, 54000–143000 L17–23; shared across frames and c 1.5–2 only by L1–8 from 16000 | §1.41, `S_c`; "After" (2) |
| the handoff's falsifier (centres attended less than c3x's members, `S_cm`) | 16000–143000 L1–8, 32000 and 143000 L9–16, 54000 L17–23 | §1.41, A9 reading |
| the late "less" is rare tokens | no by sign: it survives frequency and place in the sentence in every late cell, class in all but 8000 L1–8 (*unclear*). In size: in L1–8 (the robust band) the three take 24–51 % of the gap, a lean left; in L9–23 none, where the "less" is not robust across frames and c | §1.42, `S_c4` / class / shrink rows |
| F13's count and F15's coverage | read in few cells: at a fixed δ in 1024 dimensions the count is near all-or-nothing | §1.41 |

**Stage 3's "done when"** (a number and a direction on both sweeps, `handoff-10.md` Stage 3) is met
on one sweep. The pilot sweep is dropped, not deferred: it agrees with Stage 0 to ≤ 0.004 on Stage 1's
statistics (§1.11), its partition question is moot (`design-10.md` "Row by row", the rows not re-read), and its
14 extra steps are off Stage 0's axis (`/challenge-pr` on #189, finding 5). Also dropped: a per-record δ
(a refinement; the arc already holds at a fixed share). **Open, parked, not on the path**
(`handoff-10.md` "Stage 3 closed"): what a late strong centre is instead, `⟨Qx, Ky⟩` (the paper's
second distance, in #185's definition of this row), Lemma 5.1's stationarity, F14 as a test
(registering it is the user's), F20. Limits: one seed, 7 passages, 410m (an exploration rung), no test.

### 1.44 LC, loss coupling — **for next-token loss, no gap: no (step, band) cell labels c3x's members lower than the other kept tokens at the same positions, so there is no onset to co-locate with A0's residual (no onset excludes a gap of ~20 % or more; a single cell needs ~30 %). Trained (143000), L1–8 and L9–16 read mixed (L9–16's median −0.135, carried by a few passages), L17–24 has too few passages. Every labelled cell, the one "lower" (512 L9–16) and the "higher" leans in L17–24, is carried by the next token. The members' own tokens point the other way (less surprising, `D_own`, beside and not yet read), so "trash collection has no cell" holds for next-token loss only** *(Corrected after `/challenge-pr` on #192, findings 1, 2, 4: the first title read a "higher" lean in L17–24 that the next token carries, did not limit the claim to next-token loss, and quoted the weaker power.)* *(rule `design-10.md` "LC", `ea4692e`, before any pass; amended at the calibration gate before any pass, frozen `a8be8a8`; `docs/ROADMAP.md` §4 row 10.4; `STATE.md` Blocked 37 (c))* *(`D_own` read in §1.45, LCo: its early gap is the member tokens' own frequency and class; late, adjusted, members' own tokens are less surprising in L17–24 from 4000 and lean so in L9–16 from 16000.)*

Producer `tools/run/p10_lc_loss.py` (code in `plan.json`; the causal-head fix `97dfd14` after the
runner's refusal, before any record); records `data/p10/lc_loss_2026-10-11/` (126 passes, float32
CUDA, hidden states ≤ 7.9e-5 from Stage 0's stored unit rows; `stats.json`, `report.json`,
`report.txt`; calibration in `calibration/`, each version kept). Inputs: R9's c3x labels
(`data/p10/reread_r9_2026-10-08/labels`), 18 steps × 7 v1 passages × L1–24, R0's kept offsets
(first occurrences: no exact copy to complete). `s[i] = −log p(x_{i+1} | x_≤i)`. `D` = members −
rest of s less a membership-blind position fit, in 8 position bins, over the domain's mean s;
labels take their sign from the rank gap `A` and their floor (0.05) from `D`'s median.

**The calibration gate (planted s on the real design points, before any pass)** failed N0 as first
written (2.14 % of cells labelled, tilted to "lower" by the skew of s, not by position) and passed
after the amendment (1.67 %, even; onset "no gap" 98.8 %). Power (cells labelled lower, full or
lean): δ 0.1 39 %, 0.2 74 %, 0.3 85 %. Onset planted at 2000 reads co-locates 95 % (δ 0.3) / 68 %
(δ 0.2); planted at 256 it reads co-locates 7 % / 27 %. The real s's sd / mean is 0.73–1.46 from
2000 (planted: 1) and 0.21–0.68 at 64–512 (power higher there). c3x is sparse: 5 of the 36 primary
(step, band) cells have < 6 readable passages (L1–8 256, 2000; L9–16 1000; L17–24 1000, 143000).

| row (c3x unless named) | reads | values (passage median) |
|---|---|---|
| `D`, the primary | no "lower" cell; 512 L9–16 leans lower (isolated); 64 L17–24 higher; 8000–16000 L17–24 and 4000 L9–16 lean higher: **every one carried by the next token** (`D~nx` not the same sign; the "higher" side read after output, #192 finding 1); L1–8 leans higher at 16000–54000, under the floor or isolated; the rest mixed | −0.135 to +0.127 |
| onset, per band | **no gap** in all three; at the gate a uniform 20 % gap gives no onset in 0.3 % of draws, a 10 % gap in 49 % | — |
| trained, 143000 | L1–8 mixed (+0.075); L9–16 mixed (−0.135; negative in 5 of 7 passages on `D`, 4 on `A`); L17–24 too few | — |
| `D8` (the rule's first statistic) | the same, plus 512 L9–16 full lower and 16000 L9–16 a lean lower (isolated) | — |
| `D~0`, `D~nx` | no cell flagged "position left in the bins"; `D~nx` leans lower under the floor at 64–256 (L1–8, L17–24) and leans higher late in L1–8 | — |
| `P_ct`, the positive control | higher at 8–512 (+0.11 to +0.46: before the model completes words, a continuation is hard to predict); mixed at 1000–2000; lower at 54000–143000; between, leans lower 8000–32000 on `D`'s sign, lower from 16000 (leans from 4000) on the rank sign (#192 finding 5) | −0.41 to −0.56 trained |
| c2, beside | 128 lower in L9–16 and L17–24, else mixed; L17–24 leans higher 8000–32000 | −0.15, −0.08 at 128 |
| `D_own` (the token's own surprisal), beside | **lower** at 64–512 in L1–8 and 64–128 in L9–16; leans lower 4000–32000 L9–16 and 2000–54000 L17–24; through the onset rule, **precedes** in all three bands (64, 64, 128) | −0.07 to −0.21; signs from the mean gap (the tilt the gate found), not adjusted for the token's own frequency or class: not read |
| `D_H` (entropy), beside | mixed but for scattered early cells | — |

**What this says.** For next-token loss, trash collection's prediction (`questions-10.md` §4:
park what is already resolved) has no cell on c3x. No cell labels the positions whose residual
sits in a group as predicting their next token better than ungrouped positions at the same place
in the text, and no gap opens with A0's residual (1000–2000). Every labelled cell, either side, is
the next token's. Bounded by power: no onset excludes a gap of ~20 % of the mean loss or more (a
single cell ~30 %); a gap the size of the continuation control (40–56 %) would have been seen.
**Which surprisal §4 meant decides the headline** (`/challenge-pr` on #192, finding 2): "a
clustered token is a low-surprisal token" usually means the token's own surprisal (as in
`2501.10573`), and that row (`D_own`) points the way trash collection predicts, with onsets that
precede A0's. It is unread: its signs come from the mean gap, and the member token's own frequency
and class are not adjusted for. Frequent, function-like members would give both beside rows (their
own surprisal lower, the token after them harder; finding 3, a hypothesis, not checked). Parked as
`handoff-10.md` "LC done"; STATE Blocked 38 (b). Limits: one seed, 7 passages, 410m (an exploration rung),
correlational (no member is ablated), tier 1, no test.

**Re-run:** `python tools/run/p10_lc_loss.py calibrate|run|stats|report --labels
data/p10/reread_r9_2026-10-08/labels --out data/p10/lc_loss_2026-10-11` (`METS_DATA` set to the
main tree's `data/`; `run` needs CUDA, ~2 min; `calibrate` ~6 min CPU, `--only <arm>` for one arm).

### 1.45 LCo, the members' own-token surprisal, adjusted — **early, the members' own tokens are less surprising only because of their own frequency and class: LC's `D_own` gap at 64–256 (−0.08 to −0.30) goes to about 0 once the token's own Pile frequency and class are fitted out (every one of those cells is carried by the token). Late, adjusted, they are less surprising: in L17–24 a full "lower" at 4000 (7 of 7 passages, −0.21) and leans at 2000–16000 and 54000 (−0.15 to −0.28), so by the rule an onset at 4000 and the headline "beyond frequency and class"; in L9–16 leans at 16000–54000 (−0.29 to −0.36, 5 of 6 readable passages). "Co-locates" with A0's residual is the onset's category, but the gate places a planted onset in its true window only ~30 % of the time, so it is not a match. Trained (143000) has no label (L1–8 and L9–16 mixed, L17–24 too few). c2 shows the same late pattern, so it is not specific to c3x** *(rule `design-10.md` "LCo", `d8ef852`, before any statistic; amended at the calibration gate before any real record, `07dbab2`; calibration recorded `e298bbd`; `STATE.md` Blocked 38 (b), the user's pick, a second 10.4 unit)*

Producer `tools/run/p10_lc_own.py` (CPU, no pass, ~1 min for `stats`); inputs LC's records
(`data/p10/lc_loss_2026-10-11/records`, code `e6ab408ec7a5`), R9's c3x and c2 labels, F13r's Pile
counts; outputs `data/p10/lc_own_2026-10-11/` (`stats.json`, `report.json`, `report.txt`,
`calibration/`, each version kept). `y = ln s_own` (`s_own[i] = −log p(x_i | x_<i)`) over LC's
domain, less a membership-blind fit on a cubic in log(i + 1), the token's own lf, lf², word_start
and continuation; `O` = members − rest of that residual, binned on position (a log ratio: −0.2 is a
geometric mean ~18 % lower); labels take their sign from its rank gap, a full label needs all 7
passages (amended: at 6 the sign rule's own null rate is 3.1 %).

**The gate (planted s_own on the real design points and tokens, 200 draws per arm):** N0 failed as
first written (2.08 %, even): the sign rule fires in 3.4 % of 6-passage cells (2·2⁻⁶), and 53 % of
c3x's cells have 6. After the amendment N0 0.49 %, Nf (s_own planted as a function of the token's
frequency and class alone) 0.43 %: both pass. Power, cells lower full / full or lean: δ 0.2 15 % /
70 %, **0.3 27 % / 84 %**, 0.5 33 % / 86 %; full labels cap near a third. An onset's existence is
powered (no gap 0.3 % at δ 0.3) and its place is not: planted from 2000 it reads co-locates 29 %,
follows 68 %; from 256, precedes 26 %. Onsets that open at a 6-passage step are read late.
*After `/challenge-pr` on #193 (findings 1–2; arms beside, no label moved):* a null with each
record's real noise spread and step-to-step carry-over near the real one (r 0.59 planted, 0.64
real) still passes (0.46 % full; a false onset in 1.5 % of bands, twice the fresh-noise rate).
On the real spread, power at δ 0.3 is 97–99 % at 4000–54000 but **64 % at 143000** (49 % at δ
0.2), so the trained step's unlabelled cells are underpowered, not a "no gap". The late support
(L9–16, `O~`, `O_s`, c2 ⊇ c3x) re-reads the same 7 passages: not independent confirmation.

| row (c3x) | reads | values (passage median) |
|---|---|---|
| `O`, the primary | **L17–24:** lower 4000; leans lower 2000 (isolated), 8000, 16000, 54000 (isolated); 32000 mixed (−0.07); 143000 too few (−0.19). **L9–16:** leans lower 16000–54000 (`camus_letranger` has no members there; `hdbscan_code` the one positive); 512 lower under the floor (−0.05); 143000 mixed (−0.21, bootstrap share 0.99). **L1–8:** lower 8000 (−0.12), not followed (16000 under the floor), so no onset; else mixed. 64–128: higher under the floor in all three bands (+0.03 to +0.04) | −0.36 to +0.04 |
| onset | L17–24 at 4000 (co-locates, with the place rates above); L1–8, L9–16 no gap | — |
| bootstrap, share of passage resamples with median ≤ −0.05 | L17–24 0.88–0.91 at 2000–16000 and 54000; L9–16 0.96–0.99 at 16000–143000; 64–256 ≤ 0.09 in every band | — |
| `O0`, position only (LC's row, rank sign) | lower or leans lower at 64–256 in every band (L9–16 128 full, −0.20); L17–24 also from 2000 (8000 and 54000 full); L1–8 late positive (+0.12 to +0.25, mixed) | −0.31 to +0.25 |
| reading (3) | **carried by the token:** 10 cells, all at 64–512 but L17–24 32000. **Beyond frequency and class:** 8 cells, L17–24 2000–16000 and 54000, L9–16 16000–54000 | — |
| `O~` (least squares) and `O_s` (the s scale) | the same late signs; `O~` L17–24 lower 4000; `O_s` L17–24 lower 4000, 8000, 54000 and L1–8 lower 8000 and 143000 (−0.10) | — |
| c2, beside | the same late shape: L9–16 lower 2000 and 143000 (−0.20), leans 4000–54000; L17–24 lower 4000 and 54000; L1–8 lower 8000 | — |
| `D_own` (LC's, mean sign) | as §1.44 | — |

**What this says.** LC's beside row was two things. At 64–256 the members' own tokens are less
surprising because they are commoner or of an easier class (the members are where those tokens are);
fitting both out leaves nothing, and even a lean the other way under the floor. From 2000–4000 in
L17–24, and from 16000 in L9–16, the members' own tokens are less surprising than kept tokens of the
same frequency and class at the same positions, by about 14–30 % in geometric mean, mostly as leans
(6 of 7 passages share the sign, the size sits in 4–5; `hdbscan_code` often goes the other way). Read with §1.44: a member's
residual does not predict the *next* token better, but the token it carries was the better
predicted one. That is the own-token form of "park what is already resolved"
(`questions-10.md` §4), from 4000 in the deep band. It is not specific to c3x (c2 shows the same),
not yet at the trained step (143000 unlabelled, its medians −0.08 to −0.21), and its onset's
category is not calibrated to place it. Limits: correlational (nothing ablated); frequency and class
fitted linearly (lf, lf²); unigram frequency, not what the model learned of it by that step;
"beyond frequency and class" is not "beyond the token": a kind of token the three-way class does
not separate (punctuation, function words, digits) could give the same late gap, unchecked
(`/challenge-pr` on #193, finding 3); one seed, 7 passages, 410m, tier 1, no test.

**Re-run:** `python tools/run/p10_lc_own.py calibrate|stats|report --labels
data/p10/reread_r9_2026-10-08/labels --out data/p10/lc_own_2026-10-11` (`calibrate` with `--out
<dir>/calibration`, ~8 min CPU, `--only <arm>`; `METS_DATA` the main tree's `data/`).

---

## 2. The blocker that had to be cleared first

**The 410m sweep had no density partition at all.** `hdbscan_labels.json` is
`{}` in **152 of 152** directories and `clustering.json` beside it reads
`"nesting_summary": "HDBSCAN not available"`. The outage `PROJECT.md` §3.41
records was never only `CLAIM-C`'s arms, and `docs/AXES.md` listed the artifact
as present. F0, F5 and F11-A4 all read it.

**A fourth row was hit and nobody noticed — found 2026-09-20, `handoff-10.md`
§0.2.** `pair_agreement` (`pair_hdbscan_agreement`, the project's **only**
semantic instrument: mutual-NN pairs tagged against the embedding Gram) is
computed only when `"labels" in hdb_data`. Through the outage that branch was
never taken, and the `else` wrote a **well-formed record of zeros and nulls**
into all 152 directories rather than failing. A silent zero record looks exactly
like a real one, which is why it survived every check. **The pilot sweep's copy
is populated — 6 066 of 6 075 layer-records — and had never been reported in any
markdown file in this repository.** Same bug class as `docs/AXES.md` listing an
absent artifact as present, and as standing rule 4.

`tools/run/backfill_hdbscan.py` re-derives it from `activations.npz` — no
forward pass, **152 directories in 69 s**. **It does not re-run the analysis**,
by design (item 3 below), so the WDS sweep still carries no semantic record. Mean 47.1 clusters/layer, mean noise
fraction 0.389, in line with the pilot's 45–69 and finding 4's 50–55.

Three properties make it usable rather than merely fast:

1. **It guards on the TOOLCHAIN, not the interpreter path** — the opposite of
   every other runner here, and correct for this one. `clustering.py` records,
   measured, that HDBSCAN's output is a property of the install: conda `mets`
   (py3.10.20, hdbscan 0.8.41, sklearn 1.7.2) reproduces the pilot sweep
   exactly and `.venv` does not.
2. **It re-verifies on every invocation** — `--verify-pilot` replays N pilot
   directories that *do* carry labels and refuses to write unless they come
   back bit-identical. This run: 3 directories × 25 layers, clean.
3. **It writes a separate file and touches nothing.** Filling the canonical one
   would leave `clustering.json` still saying `null` beside it — the shape of
   inconsistency `b55375e` had to un-write. `read_labels` owns the precedence.

---

## 3. The measurement that was not on the ladder

**The HDBSCAN partition is not reproducible run to run** — *confirmed
2026-09-25 (§1.11): up to step 1000 the activations differ by ≤ 2.5e-7, and
24–60 of each step's 200 layer-records still differ. Today's pipeline repeats
itself bit for bit only because it is deterministic on one machine.* Two independent
Phase-1 sweeps cover the same checkpoints and prompts; their `tokens.txt` are
identical in all 104 overlapping directories and their activations differ by at
most **7.9e-05**. Over **2 600 layer-pairs**:

| | value |
|---|---|
| label vectors identical | **83.3 %** |
| ARI median / mean | 1.0 / 0.933 |
| **ARI 5th percentile / minimum** | **0.347 / 0.166** |
| ARI noise-dropped, p05 / min | 0.585 / 0.327 |
| cluster-count \|Δ\| mean / **max** | 0.58 / **20** |

**Superseded 2026-09-26: this floor is the float32-distance defect.** Refit on
float64 distances from the same activations, the same 2 600 pairs agree at ARI
p5 1.000 (99.1 % identical), and Stage 0's stored `repeated_tokens` labels are
rounding (ARI to their float64 refit, mean 0.23). The table above is the stored,
float32-derived labels. Numbers and re-run: `p1d_cluster_ensemble/status-1d.md`
"Float64 distances, and Phase 10 §3's floor re-run on them".

**A measurement-reproducibility floor, not a null** — no hypothesis, no
p-value, by design. No null this project has built accounts for it:
`notes-10.md` §4.4's size-profile null is about ARI's variance under random
*labelling*, a different quantity from its variance under *re-measurement*.

**What it bears on.** `CLAIM-C` reads `cluster_count` and `cluster_membership`
from HDBSCAN and nothing else, and §3.41 scored them 2/8 and 5/8 — the two
weakest of six. **It does NOT follow that the gate's result is noise**: those
arms differ by model and training, not by a re-run, and this measures only the
re-run. What follows is that the comparison has never been made.

### 3.1 Both headline rows were re-run against it, and both hold

*A0's "hold" here is two sweeps sharing one confound: both keep position 0 and the massive token
in the unclustered population, which carry the late flip (§1.17).*

| | WDS (backfilled) | pilot (native) |
|---|---|---|
| directories / units, A0 | 152 / 3 646 | 243 / 5 593 |
| **A0** corrected gap, sweep mean | 0.037 | 0.100 |
| **F0** nucleus position | **0.3164** | **0.3157** |
| F0 ordinary / restricted null mean | 0.2077 / 0.2311 | 0.2053 / 0.2220 |
| F0 median p, ordinary / restricted | 1.00 / 0.9995 | 1.00 / 0.9995 |
| F0 merged E, ordinary / restricted | 0.536 / 0.556 | 0.550 / 0.569 |

A0's sweep means differ because the pilot's checkpoint grid is weighted toward
late training, where §1.1 already showed the residual lives.

A0's per-checkpoint corrected gap: 0.004/0.004 at step 0, −0.072/−0.055 at 256,
−0.164/−0.121 at 512, **0.172/0.230 at 143000**. F0 agrees to **three decimal
places** on the statistic itself — and the pilot finds **fewer** clusters per
layer (42.8 against 47.1), so the agreement is not an artifact of a matching
size profile.

**The floor still binds any PER-LAYER claim.** What these checks establish is
that a statistic aggregated over thousands of units is far less exposed to it.

---

## 4. Ladder status

| row | state |
|---|---|
| **F0** anchor test | **RUN**, both sweeps. Fails in the predicted direction |
| **F0b** slope test | not run — needs the `beta_eff` producer (`AXES.md` §4) |
| **F1** transport | **RUN** |
| **F2** verify J-lens artifacts | not run — needs HF access from this machine |
| **F3** fit a J-lens | blocked on F2 |
| **F4** per-layer functional partition + ARI | blocked on F3 |
| **F5** four-signature concordance | **the phase's central test.** Blocked on F4 |
| **F6** `turnover_decomposition` rebuilt | not run. No new experiment — a groupby |
| **F7** centroid substitution | blocked on F4 |
| **F8** operator decomposition of `J_l` | blocked on F3 |
| **F9** MLP object collapse | not run; needs a forward pass |
| **F10** neuron-basis collapse | blocked on F4 |
| **F11** attention audit | **A0 RUN.** A1–A8 not run; A0 gated them and has now cleared |
| **F12** `Z_beta,i` per token | **RUN** |
| **F13** the centre scan (Rényi + strong Rényi, swept in `δ`) | **new 2026-09-20.** Free, unblocked, and the row F0 was a proxy for |
| **F14** observed count vs Lemma C.1 | new. Free; needs F13 |
| **F15** the coverage curve (the paper's Fig. 3, and its own open problem) | new. Free; needs F13 |
| **F16** intrinsic dimension per layer, as the `d_eff` candidate | new. Free |
| **F17** the graded block-shuffle null | new. Free |
| **F18** `V`-spectrum atlas against Table 1 | new. Free |
| **F19** depth-axis merge intervals and splits | new. Free; needs the particle table |
| **F20** frozen-centre intervention (Thm 5.2) | new. **Forward pass**; needs F13 |

---

## 5. What a next session should do, in order

1. **`CLAIM-C`'s two HDBSCAN metrics against the reproducibility floor** (§3).
   **The only open item here that bears on a *registered* prediction**, which
   is why it is first. `tools/run/p10_partition_stability.py` supplies one side
   — the amount a partition moves when the same measurement is re-run — and
   what is missing is the other: how far that gate's four arms actually differ
   on `cluster_count` and `cluster_membership`. §3.41 scored them 2/8 and 5/8,
   the two weakest of six. Free. **This ordering matches `docs/AXES.md` §7.**
2. **F11 rows A1–A8.** A0 gated them and A0 is done. `attention-10.md` §6 rates
   **A2** (the checkpoint axis) and **A4** (the population×population mass
   matrix) highest, and calls A4 a direct H-PARK vs H-CAT test. Free.
3. **F6, `turnover_decomposition`.** Validated on synthetic sweeps in 2026 and
   awaiting real data ever since; a rebuild against `core/particles.py`, not a
   lift (`archive/README.md` rule 2). No forward pass.
4. **A norm-matched random twin per checkpoint**, which is what would turn
   §1.4's step-0 baseline from an argument into a control. Needs forward
   passes, and it is the single thing that would most strengthen §1.5.
5. **Only then F2/F3**, the J-lens, which is what unblocks F4, F5, F7, F8, F10
   — the functional and causal columns, and the phase's central test.

### 5.1 REVISED ORDERING, 2026-09-20, after the papers were read

The list above was written when `2411.04990` was `[S]`. It is now `[R]`
(`lit-10.md` §11), and **one free row moved to the front.**

1. **F13, the centre scan.** Greedy sequential acceptance over token positions,
   **both rules**, **swept in `δ`**, per layer. It needs positions and a
   distance and **not the HDBSCAN partition at all** — so it is the one row in
   this phase immune to §3's reproducibility floor, and it is the test F0 was
   standing in for. Free.
2. **F14 beside it.** `E[#strong centres] = E_{x∼μ}[1/μ(B_δ(x))]` estimated on
   the same cloud, against the observed count. The phase's
   packing-versus-content discriminant **with an exact i.i.d. null and no free
   parameter but `δ`** (`math-10.md` §7.2) — and the `δ` where the two meet
   reads back `c²/β`, turning `PROJECT.md` §3.40's undecided convention into a
   measurement. Free.
3. **`CLAIM-C`'s two HDBSCAN metrics against the reproducibility floor** —
   item 1 above, unchanged, and still the only open item bearing on a
   *registered* prediction. Free.
4. **F11 rows A1–A8, plus the new A9** (are the strong centres the sinks?
   `attention-10.md` §6). A2 and A4 still carry the most information per unit of
   work. Free.
5. **F16 and F17**, because both are cheap and both improve every row after
   them: the manifold `d_eff` (`math-10.md` §7.3), and a graded calibrated null
   to replace the binary controls (`lit-10.md` §12.2).
6. Then F6, the norm-matched random twin, and only then F2/F3.

**F20 is the phase's natural known-answer dry run** — the only experiment here
whose predicted outcome is a theorem — and `claims/EXPERIMENTS.md` records that
two adjudicable gates never had one. It costs a forward pass and it waits on
F13.

**Before any of this becomes `design-10.md`:** `notes-10.md` §12 as amended.
`2411.04990` **has now been read**; what remains unread and could still change a
construction is `2303.06562` (ContraNorm, before any Phase 9 spreading arm) and
`2607.15495` (the J-lens paper itself) — `lit-10.md` §15.

---

## 6. What this phase has NOT established

*Rewritten at close (10.5, 2026-10-11); the first version (2026-09-20) is in `git log`.*

- **Nothing is registered and nothing is adjudicated.** Tier 1 throughout, on one model
  (`pythia-410m`, an exploration rung), one seed and 7 passages; the 12 held-out v2 passages
  were never read on 410m, and the pilot sweep only up to Stage 1 (§1.11–§1.13).
- **H-PARK is not confirmed.** Parked rather than pinned holds in one window (64–256), on `Z`
  read as a metric, with density controlled for tokens and positions (R2m, §1.18) but not for
  norm or the init's context (no norm-matched random twin).
- **H-CAT is not refuted.** F5, its test, never ran (the J-lens rows F2–F10 were dropped,
  `docs/ROADMAP.md` §4); the functional column has one row (§1.44–§1.45).
- **No group-level mechanism is shown.** Neither attention (§1.36) nor the OV (§1.38–§1.40)
  is shown to act on c3x's groups as groups; each group-level effect is also a nearness,
  position, frequency or step-0 effect, or is not separated from one.
- **The OV's role is shown only far from base.** The attractive-only cut collapses the stream
  at 16000, but every arm sits about one stream-size from the trained model, the sign is not
  shown at 16000 at matched distance, and what removing the repulsive part does there closes
  unanswered (§1.40).
- **No trained-specific attention flip is left anywhere it was checked** (410m §1.17,
  `gpt2-large` §1.19); ALBERT, where 5c's flip was largest, was never re-read (carried to B0′).
- **The late own-token surprisal cells are not the clusters'.** c2's groups show them too, the
  trained step is unlabelled, and the gate does not calibrate where the onset sits (§1.45).
  Which surprisal `questions-10.md` §4 meant is the user's.
- **F0 is not an adjudication of the parking account**: it measured a proxy for the strong Rényi
  centre (`lit-10.md` §11.4). F13, the real row, ran at tier 1 on one sweep and found no
  anchor/ballast cell (§1.43); that is an exploratory answer, not an adjudication.
- **Nothing in the five papers read on 2026-09-20 is a theorem about Pythia.**
  `2411.04990` ties weights across layers, omits the MLP, and proves its
  meta-stability results at `V = I`, `Q = K = I`, `d = 2`. The correspondence is
  a hypothesis to test on a real model; that is the point of testing it.

## Corrections received

Corrections to this phase written elsewhere, one line each (`CLAUDE.md` Stop
step 2; `docs/phase_card.md`). Backfilled 2026-09-24 when the card was written.

- 2026-09-20 · 410m's step 0 and step 1 are the same weights, so every count or pooled statistic over checkpoints here counts one checkpoint twice: the unit counts (3 648 = 19 × 8 × 24, 11 400 = 3 × 19 × 8 × 25, A0's 3 646), sweep means and merged E. Min–max ranges such as the "0–16" rows are unchanged · §3.51.3
- 2026-09-23 · the 12 new v2 prompts are held out on 410m, not pooled into Stages 1–5, so the header's "the enlarged battery can carry a registered prediction" holds only for the 12; they are partly seen already via `CLAIM-C` on 1.4b and gpt2-large · `docs/PHASE_REVIEW.md` "Decisions", `p10_cluster_function/handoff-10.md` §0.4
- 2026-09-24 · §0's "`METS_REPO` defaults to the MAIN tree" stopped being true: every runner now defaults to its own checkout (fixed in place) · `docs/PHASE_REVIEW.md` "Parked"
- 2026-09-25 · §3's floor is almost all one prompt, `repeated_tokens`; the other 7 v1 prompts' minimum ARI is far higher. The per-layer caution in §3.1 binds `repeated_tokens`, and much less the rest. Per-prompt table and producer (`tools/run/p1d_drift_checks.py --baseline`) · `p1d_cluster_ensemble/status-1d.md` "Float-noise drift"
- 2026-09-25 · §3's `repeated_tokens` drift is float32 cancellation in the cosine-distance step (`clustering.py`), not HDBSCAN's sensitivity: refit on float64 from the same activations, the sweeps agree at ARI 1 in 8 of 9 records (0.982), and the stored partitions at steps 32 / 512 share ARI 0.07–0.66 with the float64 ones. Every row that reads `repeated_tokens`' stored labels reads rounding; `wiki_paragraph`'s are exact; the other six prompts unchecked · `p1d_cluster_ensemble/status-1d.md` "Matched k on `repeated_tokens`, and the float32 defect"
- 2026-09-26 · `math-10.md` §5.4's inversion: its "scaled" β = 0.50 is the theory's β ÷ 8 (the fit already sees the model's `1/√d_h`; `status-1c.md` "Corrections received"), and "Lemma 5.1 needs c > 1" is sufficient only for β > 1; the bound is `c_min(β)`, 0.809 at β = 0.5 and 0.978 at β = 4.0. The table's reading survives (no row clears at 0.5, margin −0.016 at d_eff 22; d_eff ≥ 5 clears at 4.0) · `tools/math_checks/lemma51_c_bound.py`, `p1d_cluster_ensemble/status-1d.md` "Attention communities against three nulls"
- 2026-09-26 · §3's floor is the float32-distance defect, not HDBSCAN: on float64 distances ARI p5 is 1.000 over the same 2 600 pairs. Stage 0's stored `repeated_tokens` labels are rounding (mean ARI 0.23 to float64), so every reader here that pools that prompt's stored labels carries one noise prompt in eight; not re-run · `p1d_cluster_ensemble/status-1d.md` "Float64 distances, and Phase 10 §3's floor re-run on them"
- 2026-10-01 · the partition every row here reads, hdbscan `min_cluster_size=2`, orders tied mutual-reachability edges by processing order, and ties are the rule: on deduped v1 tokens 42 % of step143000's groups (53 % of step 0's) are never a connected component of the graph at any distance, two thirds of them pairs; median ARI to tie-merged (level-set) HDBSCAN 0.82, p10 −0.06. Deterministic for fixed input order, so §3's floor stands; group counts and group-level rows carry the artefacts; not re-run · `p1d_cluster_ensemble/status-1d.md` "Admission"
- 2026-10-09 · §1.34 (E1): against non-members paired on similarity (E1m), attention's late alignment with the members holds in L9–16 from 4000 and at 4000 in L17–23, but 5 of E1's 13 "pulls together" cells do not hold in the causal view (128 in L1–8 and L9–16, L17–23 at 8000, 32000, 54000; 11 of 13 hold in the full view); "holds the group against the rest" at L17–23 32000–54000 is **not confirmed under the matched causal comparator** (retained in the full view), and the pairing is not a null (a group-blind neighbour or cloud-mean pull scores X +0.14 / +0.24), so none of it is read as membership; L1–8 from 4000 attention pushes away from the members, which E1 read mixed · §1.35, `design-10.md` "E1m" and its amendment
- 2026-10-09 · §1.34–§1.35 (E1, E1m): with the idealised field's group-blind pulls removed from each move (E1p), 7 of E1m's 9 attention alignment cells go mixed (4000 L9–16 keeps an isolated lean); after /challenge-pr on #178 that reads "not separable from the group-blind pulls", and E1p's own leans are not read (the projection is not a null where members are each other's nearest). §1.34's "pulls the members together" and §1.35's "aligned with the members" are not shown beyond pulls that ignore the group · §1.36
- 2026-12-03 · every two-sided p here (`position_bias_p`, `clustered_minus_noise_p`, `clustered_minus_noise_step_p`; `p10_attention_baseline`, `p10_partition_function`, `transport`, `p10_anchor`) came from `core.nulls.p_from_null`, which centred on the draws' median, not the pooled median, and so ran slightly anti-conservative. At these runners' 2000 draws the fix never lowers p; simulated (`tools/math_checks/two_sided_centre.py` item 3): mean rise 0.0003–0.0004, ≤ 0.0001 near 0.05, largest seen 0.004 on normal nulls and 0.007 (14 draws) on exponential ones, a largest seen and not a bound (`/challenge-pr` on #435 saw 18 draws on another skewed null; on a two-point null, 1000 zeros and 1000 tens with observation 11, p goes from 1/2001 to 1001/2001, CodeRabbit on #435). These are simulation estimates on sampled nulls, not checks on the stored ones. In `reread_r3`'s `a0.json`, 211 of 23,018 p's sit in [0.046, 0.05) and 472 in [0.041, 0.05); at the simulated near-0.05 rise about 4 cross, moving its `frac_below_05` by ~0.0002, and only downward; if all 472 crossed, by 0.021. Not re-run · `tools/math_checks/two_sided_centre.py`, STATE's mutation line, `/challenge-pr` on #434
