#!/usr/bin/env bash
# SPRT of a new build against the previous one, with fastchess, in batches.
#   sprt.sh NEW BASE OUTDIR [ELO0 ELO1]
# Logistic Elo bounds default to [0, 5], alpha = beta = 0.05, pentanomial
# (sprtstat.py). 5 s + 0.05 s a game, Hash=16, openings from a fixed
# 200,000-line sample of UHO_Lichess_4852_v1.epd with colours swapped,
# adjudication as in gauntlet.sh. Games are played in batches of
# 4 x CONCURRENCY pairs (CONCURRENCY defaults to 12); before each batch the
# run waits while less than 6 GB of memory is available, so no game is ever
# paused mid-play. Stops at a bound or after MAX_PAIRS pairs (default 7,000;
# reaching it means not kept). START=N resumes a run at batch N.
set -u
tools=${CHESS_TOOLS:-${XDG_CACHE_HOME:-$HOME/.cache}/chess-engine/tools}
here=$(dirname "$(readlink -f "$0")")
new=$(readlink -f "$1"); base=$(readlink -f "$2"); out=$3
elo0=${4:-0}; elo1=${5:-5}
conc=${CONCURRENCY:-12}; seed=${SEED:-$RANDOM}; batch=$((4 * conc)); max=${MAX_PAIRS:-7000}
mkdir -p "$out"
min_kb=$(( ${MIN_GB:-6} * 1024 * 1024 ))
avail() { awk '/^MemAvailable:/ {print $2}' /proc/meminfo; }
for ((i = ${START:-0}; i * batch < max; i++)); do
  while [ "$(avail)" -lt "$min_kb" ]; do sleep 60; done
  nice -n 19 "$tools/fastchess" \
    -engine cmd="$new" name=new -engine cmd="$base" name=base \
    -each tc=5+0.05 option.Hash=16 \
    -rounds "$batch" -games 2 -repeat \
    -openings file="$tools/UHO_Lichess_4852_v1-200k.epd" format=epd order=random -srand $((seed * 1000 + i)) \
    -concurrency "$conc" -recover \
    -resign movecount=3 score=1000 twosided=true \
    -draw movenumber=40 movecount=8 score=10 \
    -pgnout file="$(printf "%s/games-%04d.pgn" "$out" "$i")" -log file="$out/fastchess.log" level=err > /dev/null
  python3 -I "$here/sprtstat.py" "$out"/games-*.pgn "$elo0" "$elo1" --decide
  case $? in 10) echo "H1 accepted"; exit 0 ;; 20) echo "H0 accepted"; exit 0 ;; esac
done
echo "undecided at the cap"
