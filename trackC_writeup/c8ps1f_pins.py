"""C8′ (s1′f)'s pinned U1 S readings (`design-C8ps1f.md`), one per arm, each set after that arm's U1 S
(and its size gate) and before any of its hybrids. Kept out of `c8ps1f.code_sha()` so that pinning
leaves the hash the hybrids carry unchanged."""
S_SHA = {
    "BKd158h_R": "ccaa4e7b727a",   # 2026-12-09: S 2.41, gate missed ("not size-matched"); never patched
    "BKd158q_R": "ca3ac03d7b20",   # 2026-12-09: S 0.18, gate missed ("not size-matched"); never patched
    "BKd158w5_R": "ada91c38dd48",  # 2026-12-09: S 0.32, gate missed; never patched
    "BKd158w6_R": "8e50be9309ea",  # 2026-12-09: S 1.63, gate missed by 2 %; never patched
    "BKd158w7_R": None,            # not run (the bisection went to 5)
    "BKd158sk_R": "411b899e0e6c",  # 2026-12-09: S 0.78 ((s2⁸)); never patched
    "BKd158w6b_R": "6fbd9008e2e3", # 2026-12-09: S 1.45, in the gate (w6's re-run); pinned before any hybrid; patching is Blocked 228
}
