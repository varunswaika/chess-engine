#!/usr/bin/env bash
# Rates engines against Stockfish 19 limited by UCI_Elo, with fastchess.
#   gauntlet.sh OUTDIR ENGINE [ENGINE ...]
# Each engine plays only the Stockfish levels, never another engine given
# here: each batch runs one gauntlet per engine, in turn, on the same
# openings, so all engines meet the same load. An engine's name in the PGN
# is "engine" if there is one, else its file name.
# LEVELS defaults to "2700 2800 2900"; ROUNDS (game pairs per level and
# engine) to 150. 10 s + 0.1 s a game, 64 MB hash, one thread, 8moves_v3
# openings with colours swapped. Played in batches of BATCH rounds (default
# 5); before each batch the run waits while less than 6 GB of memory is
# available, so no game is paused mid-play. Then: rate.py OUTDIR/*.pgn [NAME]
set -u
tools=${CHESS_TOOLS:-${XDG_CACHE_HOME:-$HOME/.cache}/chess-engine/tools}
out=$1; shift
levels=${LEVELS:-2700 2800 2900}; rounds=${ROUNDS:-150}; batch=${BATCH:-5}
mkdir -p "$out"
sf=()
for elo in $levels; do
  sf+=(-engine cmd="$tools/stockfish" name="sf$elo" option.Threads=1 option.Hash=64
       option.UCI_LimitStrength=true option.UCI_Elo="$elo")
done
min_kb=$(( ${MIN_GB:-6} * 1024 * 1024 ))
avail() { awk '/^MemAvailable:/ {print $2}' /proc/meminfo; }
for ((i = 0; i * batch < rounds; i++)); do
  for engine in "$@"; do
    name=engine; [ $# -gt 1 ] && name=$(basename "$engine")
    while [ "$(avail)" -lt "$min_kb" ]; do sleep 60; done
    nice -n 19 "$tools/fastchess" \
      -engine cmd="$(readlink -f "$engine")" name="$name" option.Hash=64 "${sf[@]}" \
      -each tc=10+0.1 \
      -tournament gauntlet -seeds 1 -rounds "$batch" -games 2 -repeat \
      -openings file="$tools/8moves_v3.pgn" format=pgn order=random -srand $((20261205 + i)) \
      -concurrency "${CONCURRENCY:-12}" -recover \
      -resign movecount=3 score=1000 twosided=true \
      -draw movenumber=40 movecount=8 score=10 \
      -pgnout file="$(printf "%s/games-%04d-%s.pgn" "$out" "$i" "$name")" -log file="$out/fastchess.log" level=err > /dev/null
  done
done
