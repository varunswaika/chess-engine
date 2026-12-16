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
# files are skipped on rerun. At the end appends one JSON ledger record per
# engine to LEDGER_FILE (default OUTDIR/ledger.jsonl). Then:
# rate.py OUTDIR/*.pgn [NAME]
# Environment: LEVELS, ROUNDS, BATCH, TC, HASH, CONCURRENCY, MIN_GB,
# ENGINE_OPTS, LEDGER_FILE, EXPERIMENT_ID, STAGE, FAMILY_ID, HYPOTHESIS_ID,
# BASE_COMMIT, BUILD_COMMAND, NOTES, DEVIATION
set -u
tools=$(readlink -f "${CHESS_TOOLS:-${XDG_CACHE_HOME:-$HOME/.cache}/chess-engine/tools}")
if [ $# -lt 2 ]; then echo "usage: gauntlet.sh OUTDIR ENGINE [ENGINE ...]" >&2; exit 1; fi
here=$(dirname "$(readlink -f "$0")")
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
ledger_engine_opts=()
for option in "${engine_opts[@]}"; do
  case $option in option.*=*) ledger_engine_opts+=(--option-new "${option#option.}") ;; esac
done
shopt -s nullglob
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

started=$(date -u +%Y-%m-%dT%H:%M:%SZ)
start_epoch=$(date +%s)
monfile="$out/.monitor"
timefile="$out/.times"
monpid=""
cleanup() {
  if [ -n "$monpid" ]; then
    kill "$monpid" 2>/dev/null || true
    wait "$monpid" 2>/dev/null || true
  fi
  rm -f "$monfile" "$timefile"
}
trap cleanup EXIT
: > "$monfile"
( while :; do
    load=$(awk '{print $1}' /proc/loadavg)
    mem=$(awk '/^MemAvailable:/{print $2}' /proc/meminfo)
    printf '%s %s\n' "$load" "$mem" >> "$monfile"
    sleep 5
  done ) &
monpid=$!

metrics() {
  load_start=$(awk 'NR==1{print $1}' "$monfile" 2>/dev/null)
  load_end=$(awk 'END{print $1}' "$monfile" 2>/dev/null)
  mem_min_gb=$(awk 'BEGIN{m=""} {if(m=="" || $2+0 < m+0) m=$2}
    END{if(m!="") printf "%.2f\n", m/1048576}' "$monfile" 2>/dev/null)
  wall=$(( $(date +%s) - start_epoch ))
  times > "$timefile"
  read -r cpu_user cpu_sys <<< "$(awk 'NR==2 {
    split($1,a,"m"); split($2,b,"m"); sub(/s$/,"",a[2]); sub(/s$/,"",b[2]);
    printf "%.3f %.3f", a[1]*60+a[2], b[1]*60+b[2]}' "$timefile")"
  [ -n "${cpu_user:-}" ] || cpu_user=0
  [ -n "${cpu_sys:-}" ] || cpu_sys=0
  [ -n "${load_start:-}" ] || load_start=$(awk '{print $1}' /proc/loadavg)
  [ -n "${load_end:-}" ] || load_end=$load_start
  [ -n "${mem_min_gb:-}" ] || mem_min_gb=$(awk '/^MemAvailable:/{printf "%.2f\n", $2/1048576}' /proc/meminfo)
}

emit_ledger() {
  local ename=$1 epath=$2
  metrics
  local ledger_file=${LEDGER_FILE:-$out/ledger.jsonl}
  local pgns=("$out"/games-*-"$ename".pgn)
  local pgn_args=()
  local f
  for f in "${pgns[@]}"; do pgn_args+=(--pgn "$f"); done
  local levels_csv
  levels_csv=$(IFS=,; echo "${level_list[*]}")
  local args=( record --out "$ledger_file" --protocol-kind rating
    --date-start "$started" --date-end "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    --new-name "$ename" --engine-name "$ename" --binary-new "$epath"
    --options-new-json "{\"Hash\":$hash,\"Threads\":1}"
    --options-base-json "{\"Hash\":$hash,\"Threads\":1,\"UCI_LimitStrength\":true,\"UCI_Elo\":[$levels_csv]}"
    "${ledger_engine_opts[@]}"
    --tc "$tc"
    --adjudication-json '{"resign_movecount":3,"resign_score":1000,"twosided":true,"draw_movenumber":40,"draw_movecount":8,"draw_score":10}'
    --opening-book "$tools/8moves_v3.pgn"
    --seed 20261205 --batch-pairs "$batch" --concurrency "${CONCURRENCY:-12}" --nice 19
    --min-mem-gb "${MIN_GB:-6}" --levels "$levels"
    --stockfish "$tools/stockfish" --fastchess "$tools/fastchess"
    --load-start "$load_start" --load-end "$load_end" --mem-min-gb "$mem_min_gb"
    --wall-seconds "$wall" --cpu-user-seconds "$cpu_user" --cpu-sys-seconds "$cpu_sys"
    --stopped-reason fixed_complete --notes "${NOTES:-}" --deviation "${DEVIATION:-}"
    --experiment-id "${EXPERIMENT_ID:-}"
    --base-commit "${BASE_COMMIT:-}" --build-command "${BUILD_COMMAND:-}"
    --rustc-version "${RUSTC_VERSION:-$(rustc --version 2>/dev/null || true)}"
    "${pgn_args[@]}")
  [ -n "${STAGE:-}" ] && args+=(--stage "$STAGE")
  [ -n "${FAMILY_ID:-}" ] && args+=(--family-id "$FAMILY_ID")
  [ -n "${HYPOTHESIS_ID:-}" ] && args+=(--hypothesis-id "$HYPOTHESIS_ID")
  [ -n "${BENCH_NPS_BEFORE:-}" ] && args+=(--bench-nps-before "$BENCH_NPS_BEFORE")
  [ -n "${BENCH_NPS_AFTER:-}" ] && args+=(--bench-nps-after "$BENCH_NPS_AFTER")
  if [ ${#pgns[@]} -gt 0 ]; then
    python3 -I "$here/ledger.py" "${args[@]}" || echo "gauntlet: ledger write failed" >&2
  fi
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
for engine in "$@"; do
  name=engine; [ $# -gt 1 ] && name=$(basename "$engine")
  emit_ledger "$name" "$(readlink -f "$engine")"
done
