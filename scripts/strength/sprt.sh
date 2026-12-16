#!/usr/bin/env bash
# SPRT of a new build against a baseline build, with fastchess, in batches.
#   sprt.sh NEW BASE OUTDIR [ELO0 ELO1]
# Logistic Elo bounds default to [0, 5], alpha = beta = 0.05, pentanomial
# exact GSPRT LLR with normal-approximation cross-check (sprtstat.py).
# 5 s + 0.05 s a game, Hash=16, openings from a fixed 200,000-line sample of
# UHO_Lichess_4852_v1.epd with colours swapped, adjudication as in
# gauntlet.sh. Games are played in batches of 4 x CONCURRENCY pairs
# (CONCURRENCY defaults to 12); before each batch the run waits while less
# than 6 GB of memory is available, so no game is ever paused mid-play.
# Stops at a bound or after MAX_PAIRS pairs (default 2,500, per PROTOCOL.md;
# reaching it means not kept). Appends a JSON ledger record to
# LEDGER_FILE (default OUTDIR/ledger.jsonl) when the run stops.
# Environment:
#   SEED=INT        opening seed; default fixed 20261205, saved in OUTDIR/seed
#                   so a resumed run uses the same openings
#   START=N         first batch to consider (default: scan OUTDIR and skip
#                   batches whose PGN already has all their games)
#   MAX_PAIRS       pair cap (default 2500)
#   NEW_NAME, BASE_NAME   PGN names (default new, base)
#   NEW_OPTS, BASE_OPTS   extra fastchess engine tokens, e.g. "option.Hash=32"
#   TC, HASH, CONCURRENCY, MIN_GB
#   EXPERIMENT_ID, STAGE, FAMILY_ID, HYPOTHESIS_ID, BASE_COMMIT, BUILD_COMMAND,
#   NOTES, DEVIATION, LEDGER_FILE
set -u
if [ $# -lt 3 ]; then echo "usage: sprt.sh NEW BASE OUTDIR [ELO0 ELO1]" >&2; exit 1; fi
tools=$(readlink -f "${CHESS_TOOLS:-${XDG_CACHE_HOME:-$HOME/.cache}/chess-engine/tools}")
here=$(dirname "$(readlink -f "$0")")
new=$(readlink -f "$1"); base=$(readlink -f "$2"); out=$3
elo0=${4:-0}; elo1=${5:-5}
conc=${CONCURRENCY:-12}; batch=$((4 * conc)); max=${MAX_PAIRS:-2500}
tc=${TC:-5+0.05}; hash=${HASH:-16}
new_name=${NEW_NAME:-new}; base_name=${BASE_NAME:-base}
mkdir -p "$out"; out=$(readlink -f "$out")
if [ ! -x "$new" ] || [ ! -x "$base" ] || [ ! -x "$tools/fastchess" ]; then
  echo "sprt: missing engine or fastchess" >&2; exit 1
fi
started=$(date -u +%Y-%m-%dT%H:%M:%SZ)
start_epoch=$(date +%s)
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
ledger_new_opts=()
for option in "${new_opts[@]}"; do
  case $option in option.*=*) ledger_new_opts+=(--option-new "${option#option.}") ;; esac
done
ledger_base_opts=()
for option in "${base_opts[@]}"; do
  case $option in option.*=*) ledger_base_opts+=(--option-new "${option#option.}") ;; esac
done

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

shopt -s nullglob
existing=("$out"/games-*.pgn)
if [ ${#existing[@]} -gt 0 ]; then
  rc=0
  sprtstat "${existing[@]}" --decide || rc=$?
  case $rc in
    10) echo "H1 accepted"; exit 0 ;;
    20) echo "H0 accepted"; exit 0 ;;
  esac
fi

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
  local reason=$1
  metrics
  local ledger_file=${LEDGER_FILE:-$out/ledger.jsonl}
  local pgns=("$out"/games-*.pgn)
  local pgn_args=()
  local f
  for f in "${pgns[@]}"; do pgn_args+=(--pgn "$f"); done
  local args=( record --out "$ledger_file" --protocol-kind sprt
    --date-start "$started" --date-end "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    --new-name "$new_name" --base-name "$base_name" --engine-name "$new_name"
    --binary-new "$new" --binary-base "$base"
    --options-new-json "{\"Hash\":$hash,\"Threads\":1}"
    --options-base-json "{\"Hash\":$hash,\"Threads\":1}"
    "${ledger_new_opts[@]}" "${ledger_base_opts[@]}"
    --tc "$tc"
    --adjudication-json '{"resign_movecount":3,"resign_score":1000,"twosided":true,"draw_movenumber":40,"draw_movecount":8,"draw_score":10}'
    --elo0 "$elo0" --elo1 "$elo1" --alpha 0.05 --beta 0.05 --cap-pairs "$max"
    --opening-book "$tools/UHO_Lichess_4852_v1-200k.epd"
    --seed "$seed" --batch-pairs "$batch" --concurrency "$conc" --nice 19
    --min-mem-gb "${MIN_GB:-6}"
    --fastchess "$tools/fastchess"
    --load-start "$load_start" --load-end "$load_end" --mem-min-gb "$mem_min_gb"
    --wall-seconds "$wall" --cpu-user-seconds "$cpu_user" --cpu-sys-seconds "$cpu_sys"
    --stopped-reason "$reason" --notes "${NOTES:-}" --deviation "${DEVIATION:-}"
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
    python3 -I "$here/ledger.py" "${args[@]}" || echo "sprt: ledger write failed" >&2
  fi
}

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
  rc=0
  sprtstat "${files[@]}" --decide || rc=$?
  case $rc in
    10) emit_ledger h1; echo "H1 accepted"; exit 0 ;;
    20) emit_ledger h0; echo "H0 accepted"; exit 0 ;;
  esac
done
emit_ledger cap
echo "undecided at the cap"
