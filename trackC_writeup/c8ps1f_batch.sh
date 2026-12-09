#!/usr/bin/env bash
# C8′ (s1′f), (s1′g), (s1′h) (design-C8ps1f.md, design-C8ps1g.md, design-C8ps1h.md): an arm's U1 (check, records, S and the gate);
# its patching against BK_R; R_size.   arm <A> | patch <A> (ka, M P, L) | read <A> | size <A>
# A = BKd158h_R ((s1′f), out 2026-12-09-s1f; its S reading was made at 93eb35d, code 4f331e6722f9)
#   | BKd158q_R ((s1′g), out 2026-12-09-s1g; its S reading at code 8b291f40989e) | BKd158w5_R, w6, w7 ((s1′h), out 2026-12-09-s1h). Training: `python -m trackC_writeup.c8ps1{f,g,h}_train train --arm <A>`.
set -euo pipefail
cd "$(dirname "$0")/.."   # the repo root of any checkout; the hash guard below pins the code
export METS_DATA=/run/media/system/WDS_500/Mets/data HF_HUB_OFFLINE=1 HF_HOME=${HF_HOME:-/run/media/system/HDD_1TB/mets_data/hf}
export PYTORCH_ALLOC_CONF=expandable_segments:True
PY=/run/media/system/WDS_500/miniforge3/envs/mets/bin/python
step=${1:?step}; A=${2:?arm}
case "$A" in
  BKd158h_R) O=/run/media/system/WDS_500/Mets/data/trackC/c8p/2026-12-09-s1f; L=/run/media/system/WDS_500/Mets_hdd_storage/c8p/s1f_logs ;;
  BKd158q_R) O=/run/media/system/WDS_500/Mets/data/trackC/c8p/2026-12-09-s1g; L=/run/media/system/WDS_500/Mets_hdd_storage/c8p/s1g_logs ;;
  BKd158sk_R) O=/run/media/system/WDS_500/Mets/data/trackC/c8p/2026-12-09-s2h; L=/run/media/system/WDS_500/Mets_hdd_storage/c8p/s2h_logs ;;
  BKd158w5_R|BKd158w6_R|BKd158w7_R|BKd158w6b_R) O=/run/media/system/WDS_500/Mets/data/trackC/c8p/2026-12-09-s1h; L=/run/media/system/WDS_500/Mets_hdd_storage/c8p/s1h_logs ;;
  *) echo "unknown arm $A"; exit 2 ;;
esac
mkdir -p "$L" "$O"
H=c8eff4019f7a   # c8ps1f.code_sha() after #476's CodeRabbit guards, before w6b's records (w6b's table at 9920189493be, (s2⁸)'s 86c10f34f97d, (s1′h)'s 2a265c7035ce)
$PY -c "from trackC_writeup.c8ps1f import code_sha as c; import sys; sys.exit(c() != \"$H\")" || { echo "code hash differs from $H"; exit 3; }
case "$step" in
  arm) echo "== check, records $A $(date -Is)"; $PY -m trackC_writeup.c8ps1f arm-records --arm "$A" --out "$O/arm" > "$L/arm_records_$A.log" 2>&1
       $PY -m trackC_writeup.c8ps1f s --arm "$A" --out "$O/s/$A" 2>&1 | tee "$L/s_$A.log" ;;
  patch) echo "== ka $A $(date -Is)"; $PY -m trackC_writeup.c8ps1f --arm "$A" ka --out "$O/$A" 2>&1 | tee "$L/ka_$A.log"
       echo "== records M P $A $(date -Is)"; $PY -m trackC_writeup.c8ps1f --arm "$A" records --out "$O/$A" --partition M P > "$L/recMP_$A.log" 2>&1
       echo "== records L $A $(date -Is)"; $PY -m trackC_writeup.c8ps1f --arm "$A" records --out "$O/$A" --partition L > "$L/recL_$A.log" 2>&1 ;;
  read) $PY -m trackC_writeup.c8ps1f --arm "$A" read --out "$O/$A" 2>&1 | tee "$L/read_$A.log" ;;
  size) $PY -m trackC_writeup.c8ps1f size --arm "$A" --out "$O" 2>&1 | tee "$L/size_$A.log" ;;
  *) echo "unknown step $step"; exit 2 ;;
esac
echo "== done $step $A $(date -Is)"
