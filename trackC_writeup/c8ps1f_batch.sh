#!/usr/bin/env bash
# C8′ (s1′f) (design-C8ps1f.md): BKd158h_R's U1 (check, records, S and the gate); its patching against BK_R.
#   train | arm (check, records, S) | patch <arm> (ka, M P, L) | read <arm> | size
# Run under `systemd-inhibit --what=sleep` (2026-12-08: the box slept 7.9 h inside BKd158h_R's training).
set -euo pipefail
cd "$(dirname "$0")/.."   # the repo root of any checkout; the hash guard below pins the code
export METS_DATA=/run/media/system/WDS_500/Mets/data HF_HUB_OFFLINE=1 HF_HOME=${HF_HOME:-/run/media/system/HDD_1TB/mets_data/hf}
export PYTORCH_ALLOC_CONF=expandable_segments:True
PY=/run/media/system/WDS_500/miniforge3/envs/mets/bin/python
O=/run/media/system/WDS_500/Mets/data/trackC/c8p/2026-12-09-s1f
L=/run/media/system/WDS_500/Mets_hdd_storage/c8p/s1f_logs
mkdir -p "$L" "$O"
H=4f331e6722f9   # c8ps1f.code_sha() at 93eb35d, before any of X's records
$PY -c "from trackC_writeup.c8ps1f import code_sha as c; import sys; sys.exit(c() != \"$H\")" || { echo "code hash differs from $H"; exit 3; }
step=${1:?step}
case "$step" in
  train) $PY -m trackC_writeup.c8ps1f_train train --arm BKd158h_R > "$L/train.log" 2>&1 ;;
  arm) echo "== check, records BKd158h_R $(date -Is)"; $PY -m trackC_writeup.c8ps1f arm-records --arm BKd158h_R --out "$O/arm" > "$L/arm_records.log" 2>&1
       $PY -m trackC_writeup.c8ps1f s --arm BKd158h_R --out "$O/s/BKd158h_R" 2>&1 | tee "$L/s_BKd158h_R.log" ;;
  patch) A=$2
       echo "== ka $A $(date -Is)"; $PY -m trackC_writeup.c8ps1f --arm "$A" ka --out "$O/$A" 2>&1 | tee "$L/ka_$A.log"
       echo "== records M P $A $(date -Is)"; $PY -m trackC_writeup.c8ps1f --arm "$A" records --out "$O/$A" --partition M P > "$L/recMP_$A.log" 2>&1
       echo "== records L $A $(date -Is)"; $PY -m trackC_writeup.c8ps1f --arm "$A" records --out "$O/$A" --partition L > "$L/recL_$A.log" 2>&1 ;;
  read) $PY -m trackC_writeup.c8ps1f --arm "$2" read --out "$O/$2" 2>&1 | tee "$L/read_$2.log" ;;
  size) $PY -m trackC_writeup.c8ps1f size --out "$O" 2>&1 | tee "$L/size.log" ;;
  *) echo "unknown step $step"; exit 2 ;;
esac
echo "== done $step $(date -Is)"
