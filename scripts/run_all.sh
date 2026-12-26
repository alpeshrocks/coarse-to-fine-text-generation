#!/usr/bin/env bash
# The whole experiment in jobs of about seven minutes; each job resumes where the
# last one stopped. Ends when nothing is left. If the shared job queue exists at
# NCM_QUEUE (default ../build-queue/heavy.py), every job waits its turn there;
# otherwise jobs run directly.
set -u
cd "$(dirname "$0")/.."
mkdir -p runs/logs
QUEUE="${NCM_QUEUE:-../build-queue/heavy.py}"
for job in $(seq 1 "${NCM_JOBS:-20}"); do
  set -- uv run ncm work --budget "${NCM_BUDGET:-400}"
  if [ -f "$QUEUE" ]; then
    python3 "$QUEUE" --name coarse-to-fine-text-generation --max-minutes 8 -- "$@" >> runs/logs/work.log 2>&1
  else
    "$@" >> runs/logs/work.log 2>&1
  fi
  code=$?
  echo "job $job exit $code $(date -u +%FT%TZ) load $(sysctl -n vm.loadavg 2>/dev/null)" >> runs/logs/work.log
  # 3 means paused; 124 means the queue stopped a job at its limit. Both resume.
  [ "$code" -eq 3 ] || [ "$code" -eq 124 ] || exit "$code"
done
