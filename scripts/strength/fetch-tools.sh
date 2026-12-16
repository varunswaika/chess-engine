#!/usr/bin/env bash
# Downloads the tools the strength tests use into $CHESS_TOOLS and checks them:
# fastchess 1.8.3-alpha, Stockfish 19 and two books from official-stockfish/books,
# plus a fixed 200,000-line sample of the UHO book for SPRTs. Verifies checksums,
# the tool versions, and that Stockfish 19 reports UCI_Elo range 1320..3190.
set -euo pipefail
tools=${CHESS_TOOLS:-${XDG_CACHE_HOME:-$HOME/.cache}/chess-engine/tools}
mkdir -p "$tools"
work=$(mktemp -d)
cleanup() { rm -rf "$work"; rm -f "$tools"/.install-* "$tools"/*.tmp; }
trap cleanup EXIT
cd "$work"
get() { curl -fsSL --retry 3 --retry-delay 2 --connect-timeout 30 -o "$1" "$2"; }
get fc.tar https://github.com/Disservin/fastchess/releases/download/v1.8.3-alpha/fastchess-linux-x86-64.tar
get sf.tgz https://github.com/official-stockfish/Stockfish/releases/download/sf_19/stockfish-linux-x86-64-universal.tar.gz
get 8m.zip https://github.com/official-stockfish/books/raw/master/8moves_v3.pgn.zip
get uho.zip https://github.com/official-stockfish/books/raw/master/UHO_Lichess_4852_v1.epd.zip
sha256sum -c <<'SUMS'
7ab4879eda78de88f210d87c04c65f9ea274d20e18d4f1745c6a3ddd8ef35d7e  fc.tar
9defc0d4e55d49c65a6d042f3e571a39fcea499ade6dbe741b53b8c65e03611f  sf.tgz
SUMS
tar xf fc.tar; tar xzf sf.tgz; unzip -q 8m.zip; unzip -q uho.zip
install_file() { cp "$1" "$tools/.install-$2"; chmod "$3" "$tools/.install-$2"; mv "$tools/.install-$2" "$tools/$2"; }
install_file fastchess-linux-x86-64/fastchess fastchess 755
install_file stockfish/stockfish-linux-x86-64-universal stockfish 755
install_file 8moves_v3.pgn 8moves_v3.pgn 644
install_file UHO_Lichess_4852_v1.epd UHO_Lichess_4852_v1.epd 644
cd "$tools" && sha256sum -c <<'SUMS'
5835239f88cc2c7511b177c32392a69f3ede21819cf0616f80a7f907cd21d17e  8moves_v3.pgn
7a7f6470615a69c6cf23d565417701d38732876f480af90d67b42abade35644a  UHO_Lichess_4852_v1.epd
SUMS
shuf -n 200000 --random-source=<(yes) UHO_Lichess_4852_v1.epd > UHO_Lichess_4852_v1-200k.epd.tmp
mv UHO_Lichess_4852_v1-200k.epd.tmp UHO_Lichess_4852_v1-200k.epd
sha256sum -c <<'SUMS'
cc84e6f17d2f874e58f2169c5aaf5cf5260e0be8997a801e4456ab8b8f958576  UHO_Lichess_4852_v1-200k.epd
SUMS
if ! "$tools/fastchess" -version 2>&1 | grep -q '1\.8\.3'; then
  echo "fetch-tools: fastchess version check failed" >&2; exit 1
fi
sf_uci=$(printf 'uci\nquit\n' | timeout 15 "$tools/stockfish")
if ! grep -q '^id name Stockfish 19$' <<< "$sf_uci"; then
  echo "fetch-tools: Stockfish 19 check failed" >&2; exit 1
fi
if ! grep -q '^option name UCI_Elo type spin default 1320 min 1320 max 3190$' <<< "$sf_uci"; then
  echo "fetch-tools: unexpected Stockfish UCI_Elo range" >&2; exit 1
fi
