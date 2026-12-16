#!/usr/bin/env bash
# Rates engines against Stockfish 19 limited by UCI_Elo, with fastchess.
#   gauntlet.sh OUTDIR ENGINE [ENGINE ...]
# Each engine plays only the Stockfish levels, never another engine given
# here: each batch runs one gauntlet per engine, in turn, on the same
# openings, so all engines meet the same load. An engine's name in the PGN
# is "engine" if there is one, else its file name.
# LEVELS defaults to "2700 2800 2900"; ROUNDS (game pairs per level and
# engine) to 150. Levels must be in Stockfish 19's UCI_Elo range 1320..3190;
# 3200 and above are rejected because Stockfish ignores out-of-range values
# and stays at its default UCI_Elo 1320. 10 s + 0.1 s a game, 64 MB hash,
# one thread, 8moves_v3 openings with colours swapped. Played in batches of
# BATCH rounds (default 5); before each batch the run waits while less than
# 6 GB of memory is available, so no game is paused mid-play. Complete batch
# files are skipped on rerun. Then: rate.py OUTDIR/*.pgn [NAME]
# Environment: LEVELS, ROUNDS, BATCH, TC, HASH, CONCURRENCY, MIN_GB, ENGINE_OPTS
set -u
tools=$(readlink -f "${CHESS_TOOLS:-${XDG_CACHE_HOME:-$HOME/.cache}/chess-engine/tools}")
if [ $# -lt 2 ]; then echo "usage: gauntlet.sh OUTDIR ENGINE [ENGINE ...]" >&2; exit 1; fi
out=$1; shift
for engine in "$@"; do
  if [ ! -x "$engine" ]; then echo "gauntlet: missing engine: $engine" >&2; exit 1; fi
done
levels=${LEVELS:-2700 2800 2900}; rounds=${ROUNDS:-150}; batch=${BATCH:-5}
tc=${TC:-10+0.1}; hash=${HASH:-64}
mkdir -p "$out"; out=$(readlink -f "$out")
if [ ! -x "$tools/fastchess" ] || [ ! -x "$tools/stockfish" ]; then
  echo "gauntlet: missing fastchess or Stockfish" >&2; exit 1
fi
level_list=()
for elo in $levels; do
  case $elo in ''|*[!0-9]*) echo "gauntlet: bad level: $elo" >&2; exit 1 ;; esac
  if [ "$elo" -lt 1320 ] || [ "$elo" -gt 3190 ]; then
    echo "gauntlet: UCI_Elo $elo outside Stockfish 19 range 1320..3190;" \
         "out-of-range values are ignored (default 1320). Use another opponent or time odds above 3190." >&2
    exit 1
  fi
  level_list+=("$elo")
done
[ ${#level_list[@]} -eq 0 ] && { echo "gauntlet: empty LEVELS" >&2; exit 1; }
[ "$rounds" -gt 0 ] && [ "$batch" -gt 0 ] || { echo "gauntlet: ROUNDS and BATCH must be positive" >&2; exit 1; }
sf=()
for elo in "${level_list[@]}"; do
  sf+=(-engine cmd="$tools/stockfish" name="sf$elo" option.Threads=1 option.Hash="$hash"
       option.UCI_LimitStrength=true option.UCI_Elo="$elo")
done
case " ${level_list[*]} " in *" 3190 "*)
  echo "gauntlet: note: UCI_Elo 3190 is Stockfish 19's maximum (skill level about 18.4); there is no 3200 setting." >&2 ;;
esac
engine_opts=(); [ -n "${ENGINE_OPTS:-}" ] && read -r -a engine_opts <<< "$ENGINE_OPTS"
min_kb=$(( ${MIN_GB:-6} * 1024 * 1024 ))
avail() { awk '/^MemAvailable:/ {print $2}' /proc/meminfo; }
wait_mem() {
  while [ "$(avail)" -lt "$min_kb" ]; do
    echo "gauntlet: waiting for memory, $(( $(avail) / 1024 )) MB free" >&2
    sleep 60
  done
}
complete_games() {
  awk -F'"' '/^\[Result "/{ if ($2 != "*") n++ } END{print n+0}' "$1" 2>/dev/null
}
for ((i = 0; i * batch < rounds; i++)); do
  r=$batch; rem=$((rounds - i * batch)); [ "$rem" -lt "$batch" ] && r=$rem
  for engine in "$@"; do
    name=engine; [ $# -gt 1 ] && name=$(basename "$engine")
    pgn=$(printf "%s/games-%04d-%s.pgn" "$out" "$i" "$name")
    expected=$(( ${#level_list[@]} * 2 * r ))
    if [ -f "$pgn" ] && [ "$(complete_games "$pgn")" -ge "$expected" ]; then
      continue
    fi
    wait_mem
    eng=$(readlink -f "$engine")
    if ! ( cd "$out" && nice -n 19 "$tools/fastchess" \
      -engine cmd="$eng" name="$name" option.Hash="$hash" "${engine_opts[@]}" "${sf[@]}" \
      -each tc="$tc" \
      -tournament gauntlet -seeds 1 -rounds "$r" -games 2 -repeat \
      -openings file="$tools/8moves_v3.pgn" format=pgn order=random -srand $((20261205 + i)) \
      -concurrency "${CONCURRENCY:-12}" -recover -startup-ms 60000 \
      -resign movecount=3 score=1000 twosided=true \
      -draw movenumber=40 movecount=8 score=10 \
      -pgnout file="$pgn" append=false -log file="$out/fastchess.log" level=err ) > /dev/null; then
      echo "gauntlet: fastchess failed on batch $i ($name)" >&2; exit 1
    fi
  done
done
