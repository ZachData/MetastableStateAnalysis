#!/usr/bin/env bash
# C8′ (s1′e) (design-C8ps1e.md): BKd158_R's training and U1; each arm's patching against BK_R.
#   train | arm (check, records, S) | s <arm> | patch <arm> (ka, M P, L)
set -euo pipefail
cd "$(dirname "$0")/.."   # the repo root of any checkout; the hash guard below pins the code
export METS_DATA=/run/media/system/WDS_500/Mets/data HF_HUB_OFFLINE=1 HF_HOME=${HF_HOME:-/run/media/system/HDD_1TB/mets_data/hf}
# pythia-70m sits in this cache and in <main>/data/hf (STATE's HF_HOME); either serves
export PYTORCH_ALLOC_CONF=expandable_segments:True
PY=/run/media/system/WDS_500/miniforge3/envs/mets/bin/python
O=/run/media/system/WDS_500/Mets/data/trackC/c8p/2026-12-08-s1e
L=/run/media/system/WDS_500/Mets_hdd_storage/c8p/s1e_logs
mkdir -p "$L" "$O"
# code: any checkout whose c8ps1e.code_sha() equals the readings' "code" (41d92ef474d4); was a branch check (#475 review 5)
$PY -c "from trackC_writeup.c8ps1e import code_sha as c; import sys; sys.exit(c() != \"41d92ef474d4\")" || { echo "code hash differs from the readings'"; exit 3; }
step=${1:?step}
case "$step" in
  train) echo "== train BKd158_R $(date -Is)"; $PY -m trackC_writeup.c8ps1e_train train --arm BKd158_R > "$L/train.log" 2>&1 ;;
  arm) echo "== check, records BKd158_R $(date -Is)"; $PY -m trackC_writeup.c8ps1e arm-records --out "$O/arm" > "$L/arm_records.log" 2>&1
       $PY -m trackC_writeup.c8ps1e s --arm BKd158_R --out "$O/s/BKd158_R" 2>&1 | tee "$L/s_BKd158_R.log" ;;
  s) $PY -m trackC_writeup.c8ps1e s --arm "$2" --out "$O/s/$2" 2>&1 | tee "$L/s_$2.log" ;;
  patch) A=$2
       echo "== ka $A $(date -Is)"; $PY -m trackC_writeup.c8ps1e --arm "$A" ka --out "$O/$A" 2>&1 | tee "$L/ka_$A.log"
       echo "== records M P $A $(date -Is)"; $PY -m trackC_writeup.c8ps1e --arm "$A" records --out "$O/$A" --partition M P > "$L/recMP_$A.log" 2>&1
       echo "== records L $A $(date -Is)"; $PY -m trackC_writeup.c8ps1e --arm "$A" records --out "$O/$A" --partition L > "$L/recL_$A.log" 2>&1 ;;
  *) echo "unknown step $step"; exit 2 ;;
esac
echo "== done $step $(date -Is)"
