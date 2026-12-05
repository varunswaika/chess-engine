#!/usr/bin/env bash
# Runs a command in its own process group at the lowest priority, and pauses the
# whole group (SIGSTOP) while less than MIN_GB of memory is available, resuming
# (SIGCONT) once MIN_GB + 0.5 is free again. Waits before starting too.
#   memguard.sh CMD [ARGS...]      (MIN_GB defaults to 6)
set -u
min_kb=$(( ${MIN_GB:-6} * 1024 * 1024 ))
resume_kb=$(( min_kb + 512 * 1024 ))
avail() { awk '/^MemAvailable:/ {print $2}' /proc/meminfo; }
while [ "$(avail)" -lt "$min_kb" ]; do echo "memguard: waiting, $(( $(avail) / 1024 )) MB free" >&2; sleep 30; done
setsid nice -n 19 "$@" &
pid=$!
trap 'kill -CONT -- -$pid 2>/dev/null; kill -TERM -- -$pid 2>/dev/null' INT TERM
paused=0
while kill -0 "$pid" 2>/dev/null; do
  a=$(avail)
  if [ $paused -eq 0 ] && [ "$a" -lt "$min_kb" ]; then
    kill -STOP -- -"$pid" 2>/dev/null; paused=1; echo "memguard: paused at $(( a / 1024 )) MB free, $(date +%T)" >&2
  elif [ $paused -eq 1 ] && [ "$a" -ge "$resume_kb" ]; then
    kill -CONT -- -"$pid" 2>/dev/null; paused=0; echo "memguard: resumed at $(( a / 1024 )) MB free, $(date +%T)" >&2
  fi
  sleep 5
done
wait "$pid"
