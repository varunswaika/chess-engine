#!/usr/bin/env bash
# Rates engines against Stockfish 19 limited by UCI_Elo, with fastchess.
#   gauntlet.sh OUTDIR ENGINE [ENGINE ...]
# Each engine plays only the Stockfish levels, never another engine given here;
# its name in the PGN is "engine" if there is one, else its file name.
# LEVELS defaults to "2700 2800 2900"; ROUNDS (game pairs per level and engine) to 150.
# Then: rate.py OUTDIR/games.pgn [NAME]
set -eu
tools=${CHESS_TOOLS:-/var/tmp/claude-1000-data/chess/tools}
here=$(dirname "$(readlink -f "$0")")
out=$1; shift
levels=${LEVELS:-2700 2800 2900}; rounds=${ROUNDS:-150}
mkdir -p "$out"
args=()
for engine in "$@"; do
  name=engine; [ $# -gt 1 ] && name=$(basename "$engine")
  args+=(-engine cmd="$(readlink -f "$engine")" name="$name" option.Hash=64)
done
for elo in $levels; do
  args+=(-engine cmd="$tools/stockfish" name="sf$elo" option.Threads=1 option.Hash=64
         option.UCI_LimitStrength=true option.UCI_Elo="$elo")
done
exec "$here/memguard.sh" "$tools/fastchess" "${args[@]}" \
  -each tc=10+0.1 \
  -tournament gauntlet -seeds $# -rounds "$rounds" -games 2 -repeat \
  -openings file="$tools/8moves_v3.pgn" format=pgn order=random -srand 20261205 \
  -concurrency "${CONCURRENCY:-12}" -recover \
  -resign movecount=3 score=1000 twosided=true \
  -draw movenumber=40 movecount=8 score=10 \
  -pgnout file="$out/games.pgn" -log file="$out/fastchess.log" level=err
