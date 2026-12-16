#!/usr/bin/env bash
# SPRT of a new build against a baseline build, with fastchess, in batches.
#   sprt.sh NEW BASE OUTDIR [ELO0 ELO1]
# Logistic Elo bounds default to [0, 5], alpha = beta = 0.05, pentanomial
# (sprtstat.py). 5 s + 0.05 s a game, Hash=16, openings from a fixed
# 200,000-line sample of UHO_Lichess_4852_v1.epd with colours swapped,
# adjudication as in gauntlet.sh. Games are played in batches of
# 4 x CONCURRENCY pairs (CONCURRENCY defaults to 12); before each batch the
# run waits while less than 6 GB of memory is available, so no game is ever
# paused mid-play. Stops at a bound or after MAX_PAIRS pairs (default 2,000,
# as in STRENGTH.md; reaching it means not kept).
# Environment:
#   SEED=INT        opening seed; default fixed 20261205, saved in OUTDIR/seed
#                   so a resumed run uses the same openings
#   START=N         first batch to consider (default: scan OUTDIR and skip
#                   batches whose PGN already has all their games)
#   MAX_PAIRS       pair cap (default 2000)
#   NEW_NAME, BASE_NAME   PGN names (default new, base)
#   NEW_OPTS, BASE_OPTS   extra fastchess engine tokens, e.g. "option.Hash=32"
#   TC, HASH, CONCURRENCY, MIN_GB
set -u
if [ $# -lt 3 ]; then echo "usage: sprt.sh NEW BASE OUTDIR [ELO0 ELO1]" >&2; exit 1; fi
tools=$(readlink -f "${CHESS_TOOLS:-${XDG_CACHE_HOME:-$HOME/.cache}/chess-engine/tools}")
here=$(dirname "$(readlink -f "$0")")
new=$(readlink -f "$1"); base=$(readlink -f "$2"); out=$3
elo0=${4:-0}; elo1=${5:-5}
conc=${CONCURRENCY:-12}; batch=$((4 * conc)); max=${MAX_PAIRS:-2000}
tc=${TC:-5+0.05}; hash=${HASH:-16}
new_name=${NEW_NAME:-new}; base_name=${BASE_NAME:-base}
mkdir -p "$out"; out=$(readlink -f "$out")
if [ ! -x "$new" ] || [ ! -x "$base" ] || [ ! -x "$tools/fastchess" ]; then
  echo "sprt: missing engine or fastchess" >&2; exit 1
fi
seedfile="$out/seed"
if [ -n "${SEED:-}" ]; then
  seed=$SEED
  if [ -f "$seedfile" ] && [ "$(cat "$seedfile")" != "$seed" ]; then
    echo "sprt: SEED=$seed differs from $seedfile" >&2; exit 1
  fi
  printf '%s\n' "$seed" > "$seedfile"
elif [ -f "$seedfile" ]; then
  seed=$(cat "$seedfile")
else
  seed=20261205
  printf '%s\n' "$seed" > "$seedfile"
fi
case $seed in ''|*[!0-9]*) echo "sprt: bad SEED: $seed" >&2; exit 1 ;; esac
new_opts=(); [ -n "${NEW_OPTS:-}" ] && read -r -a new_opts <<< "$NEW_OPTS"
base_opts=(); [ -n "${BASE_OPTS:-}" ] && read -r -a base_opts <<< "$BASE_OPTS"

min_kb=$(( ${MIN_GB:-6} * 1024 * 1024 ))
avail() { awk '/^MemAvailable:/ {print $2}' /proc/meminfo; }
wait_mem() {
  while [ "$(avail)" -lt "$min_kb" ]; do
    echo "sprt: waiting for memory, $(( $(avail) / 1024 )) MB free" >&2
    sleep 60
  done
}
complete_games() {
  awk -F'"' '/^\[Result "/{ if ($2 != "*") n++ } END{print n+0}' "$1" 2>/dev/null
}
sprtstat() {
  python3 -I "$here/sprtstat.py" "$@" "$elo0" "$elo1" \
    --new-name "$new_name" --base-name "$base_name"
}
decided() {
  local rc=$1
  case $rc in
    10) echo "H1 accepted"; exit 0 ;;
    20) echo "H0 accepted"; exit 0 ;;
  esac
}

shopt -s nullglob
existing=("$out"/games-*.pgn)
if [ ${#existing[@]} -gt 0 ]; then
  sprtstat "${existing[@]}" --decide
  decided $?
fi

start=${START:-}
for ((i = 0; i * batch < max; i++)); do
  [ -n "$start" ] && [ "$i" -lt "$start" ] && continue
  pgn=$(printf "%s/games-%04d.pgn" "$out" "$i")
  if [ -f "$pgn" ] && [ "$(complete_games "$pgn")" -ge $((2 * batch)) ]; then
    continue
  fi
  wait_mem
  if ! ( cd "$out" && nice -n 19 "$tools/fastchess" \
    -engine cmd="$new" name="$new_name" "${new_opts[@]}" \
    -engine cmd="$base" name="$base_name" "${base_opts[@]}" \
    -each tc="$tc" option.Hash="$hash" \
    -rounds "$batch" -games 2 -repeat \
    -openings file="$tools/UHO_Lichess_4852_v1-200k.epd" format=epd order=random -srand $((seed * 1000 + i)) \
    -concurrency "$conc" -recover -startup-ms 60000 \
    -resign movecount=3 score=1000 twosided=true \
    -draw movenumber=40 movecount=8 score=10 \
    -pgnout file="$pgn" append=false -log file="$out/fastchess.log" level=err ) > /dev/null; then
    echo "sprt: fastchess failed on batch $i" >&2; exit 1
  fi
  files=("$out"/games-*.pgn)
  sprtstat "${files[@]}" --decide
  decided $?
done
echo "undecided at the cap"
