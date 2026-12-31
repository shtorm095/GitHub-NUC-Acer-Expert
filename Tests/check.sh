#!/bin/bash
set -eu
cd "$(dirname "$0")"
ulimit -c 0
export EX9_LINK=loop EX9_THREADS=3 EX9_GPU=off
unset EX9_TEST
../NUC/expert-test >offline.log 2>&1
./worker loop >worker.log 2>&1 & p=$!
trap 'kill "$p" 2>/dev/null||true' EXIT
sleep .2
../NUC/expert-test >preflight.log 2>&1
test "$(grep -c 'EX9 validated' preflight.log)" -ge 4
! grep -q 'fallback' preflight.log || exit 2
export EX9_TEST=split
for i in 64 128; do
  EX9_CHUNK=$i ../NUC/expert-test >cpu$i.log 2>&1
  grep -q mode=split cpu$i.log
  if grep -q fallback cpu$i.log; then exit 2; fi
done
kill "$p"; wait "$p" || :
trap - EXIT
python3 interrupt.py
