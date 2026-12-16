#!/usr/bin/env bash
# Paired matches of one engine against the external opponent pool, with fastchess.
#   pool.sh OUTDIR ENGINE [OPPONENT ...]
# ENGINE is a UCI executable; OPPONENT ids come from opponents.json, default
# default_pool. Each opponent gets a paired match on the same openings and
# seeds, in batches of BATCH rounds (two games per round, colours swapped).
# Env: TC=10+0.1 ROUNDS=100 BATCH=5 CONCURRENCY=4 SEED=20261216
#      OPENINGS=$CHESS_TOOLS/8moves_v3.pgn (OPENINGS_FORMAT pgn|epd, inferred)
#      ENGINE_NAME=engine ENGINE_OPTIONS="option.Hash=64" MIN_GB=6
# Then: python3 poolstat.py OUTDIR/*.pgn [ENGINE_NAME]
set -u
here=$(dirname "$(readlink -f "$0")")
tools=${CHESS_TOOLS:-${XDG_CACHE_HOME:-$HOME/.cache}/chess-engine/tools}
opp=${CHESS_OPPONENTS:-${XDG_CACHE_HOME:-$HOME/.cache}/chess-engine/opponents}
manifest=$here/opponents.json
out=${1:?usage: pool.sh OUTDIR ENGINE [OPPONENT ...]}
engine=$(readlink -f "${2:?usage: pool.sh OUTDIR ENGINE [OPPONENT ...]}")
shift 2
tc=${TC:-10+0.1}; rounds=${ROUNDS:-100}; batch=${BATCH:-5}; conc=${CONCURRENCY:-4}
seed=${SEED:-20261216}; openings=${OPENINGS:-$tools/8moves_v3.pgn}
case $openings in *.epd) fmt=${OPENINGS_FORMAT:-epd} ;; *) fmt=${OPENINGS_FORMAT:-pgn} ;; esac
[ -x "$engine" ] || { echo "pool.sh: engine not executable: $engine" >&2; exit 1; }
[ -f "$openings" ] || { echo "pool.sh: openings not found: $openings" >&2; exit 1; }
[ -x "$tools/fastchess" ] || { echo "pool.sh: fastchess not found: $tools/fastchess (run fetch-tools.sh)" >&2; exit 1; }
[ -f "$manifest" ] || { echo "pool.sh: manifest not found: $manifest" >&2; exit 1; }
tools=$(readlink -f "$tools")
openings=$(readlink -f "$openings")
export CHESS_TOOLS="$tools" CHESS_OPPONENTS="$opp"
if [ $# -eq 0 ]; then
  mapfile -t opponents < <(python3 -c 'import json,sys; print("\n".join(json.load(open(sys.argv[1]))["default_pool"]))' "$manifest")
else
  opponents=("$@")
fi
resolve() { # id -> path US args US options
  python3 - "$manifest" "$1" <<'PY'
import json, os, sys
manifest, wanted = sys.argv[1:3]
for e in json.load(open(manifest))["engines"]:
    if e["id"] == wanted:
        print("\x1f".join((os.path.expandvars(e["path"]), e.get("args", ""), " ".join(e.get("options", [])))))
        break
else:
    sys.exit("pool.sh: unknown opponent id: " + wanted)
PY
}
mkdir -p "$out"
out=$(readlink -f "$out")
eng_name=${ENGINE_NAME:-engine}
read -r -a eng_opts <<< "${ENGINE_OPTIONS:-option.Hash=64}"
min_kb=$(( ${MIN_GB:-6} * 1024 * 1024 ))
avail() { awk '/^MemAvailable:/ {print $2}' /proc/meminfo; }
for ((i = 0; i * batch < rounds; i++)); do
  span=$batch; rem=$((rounds - i * batch)); [ "$rem" -lt "$span" ] && span=$rem
  for id in "${opponents[@]}"; do
    line=$(resolve "$id") || exit 1
    IFS=$'\x1f' read -r path args opts <<< "$line"
    [ -x "$path" ] || { echo "pool.sh: opponent $id not executable at $path (run fetch-opponents.sh)" >&2; exit 1; }
    path=$(readlink -f "$path")
    opp_args=(); [ -n "$args" ] && opp_args=(args="$args")
    opp_opts=(); [ -n "$opts" ] && read -r -a opp_opts <<< "$opts"
    while [ "$(avail)" -lt "$min_kb" ]; do sleep 60; done
    pgn=$(printf "%s/games-%04d-%s.pgn" "$out" "$i" "$id")
    (cd "$out" && nice -n 19 "$tools/fastchess" \
      -engine cmd="$engine" name="$eng_name" "${eng_opts[@]}" \
      -engine cmd="$path" name="$id" "${opp_args[@]}" "${opp_opts[@]}" \
      -each tc="$tc" \
      -rounds "$span" -games 2 -repeat \
      -openings file="$openings" format="$fmt" order=random -srand $((seed + i)) \
      -concurrency "$conc" -recover \
      -resign movecount=3 score=1000 twosided=true \
      -draw movenumber=40 movecount=8 score=10 \
      -pgnout file="$pgn" append=false -log file="$out/fastchess.log" level=err > /dev/null) || {
        echo "pool.sh: fastchess failed for $id batch $i" >&2; exit 1; }
  done
done
