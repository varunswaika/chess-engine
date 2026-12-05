#!/usr/bin/env bash
# SPRT of a new build against the previous one, with fastchess.
#   sprt.sh NEW BASE OUTDIR [ELO0 ELO1] [MAX_ROUNDS]
# Logistic Elo bounds default to [0, 5], alpha = beta = 0.05, pentanomial.
# 5 s + 0.05 s a move, Hash=16, UHO_Lichess_4852_v1 openings with colours
# swapped, 12 games at a time, at most 7,000 pairs (reaching the cap
# means not kept). Adjudication as in gauntlet.sh.
set -eu
tools=${CHESS_TOOLS:-/var/tmp/claude-1000-data/chess/tools}
here=$(dirname "$(readlink -f "$0")")
new=$(readlink -f "$1"); base=$(readlink -f "$2"); out=$3
elo0=${4:-0}; elo1=${5:-5}; rounds=${6:-7000}
mkdir -p "$out"
exec "$here/memguard.sh" "$tools/fastchess" \
  -engine cmd="$new" name=new -engine cmd="$base" name=base \
  -each tc=5+0.05 option.Hash=16 \
  -rounds "$rounds" -games 2 -repeat \
  -openings file="$tools/UHO_Lichess_4852_v1.epd" format=epd order=random -srand "${SEED:-$RANDOM}" \
  -concurrency "${CONCURRENCY:-12}" -recover \
  -resign movecount=3 score=1000 twosided=true \
  -draw movenumber=40 movecount=8 score=10 \
  -sprt elo0="$elo0" elo1="$elo1" alpha=0.05 beta=0.05 model=logistic \
  -ratinginterval 200 \
  -pgnout file="$out/games.pgn" -log file="$out/fastchess.log" level=err
