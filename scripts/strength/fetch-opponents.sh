#!/usr/bin/env bash
# Downloads and builds the external opponents in $CHESS_OPPONENTS.
# Archives are pinned by SHA256; sources stay in src/ and only binaries go to
# bin/. GNU Chess and Senpai get shutdown-only patches (quit and exit handling,
# no search or eval change) because their UCI frontends otherwise hang on quit.
# Needs curl, unzip, 7z, tar, make, gcc, g++ and clang/clang++; GNU Chess needs
# readline headers. Stockfish 19 comes from fetch-tools.sh.
set -eu
opp=${CHESS_OPPONENTS:-${XDG_CACHE_HOME:-$HOME/.cache}/chess-engine/opponents}
dl=$opp/downloads; src=$opp/src; bin=$opp/bin
mkdir -p "$dl" "$src" "$bin"

get() { # NAME URL SHA256
  if [ -f "$dl/$1" ] && printf '%s  %s\n' "$3" "$dl/$1" | sha256sum -c - >/dev/null 2>&1; then return; fi
  curl -fsSL --retry 3 -o "$dl/$1" "$2"
  printf '%s  %s\n' "$3" "$dl/$1" | sha256sum -c -
}

get fruit_21_linux.zip https://arctrix.com/nas/chess/fruit/fruit_21_linux.zip ad13f6099dc2acebf0112c36cc7d38fd4009316ad60ecc294c5e828380dcd2c0
get gnuchess-6.2.9.tar.gz https://ftp.gnu.org/gnu/chess/gnuchess-6.2.9.tar.gz ddfcc20bdd756900a9ab6c42c7daf90a2893bf7f19ce347420ce36baebc41890
get blunder-8.5.5.zip https://github.com/deanmchris/blunder/releases/download/v8.5.5/blunder-8.5.5.zip 138931552c49693b9460c6a9914c67aa980d72998e571ea26c4a3812b81a294d
get senpai-2.0.tar.gz https://codeload.github.com/B4dT0bi/senpai/tar.gz/refs/tags/2.0 ac507c394ccd69d5107cf83d0bc3c27c40cf539e8addf3c6d132dd600eebfe31
get weiss-2.0.tar.gz https://codeload.github.com/TerjeKir/weiss/tar.gz/refs/tags/v2.0 ddcd263e493987bd7408a5267bc708f667142e5a3f47b0912cd122f2be643a98
get stash-bot-v37.0.tar.gz https://gitlab.com/mhouppin/stash-bot/-/archive/v37.0/stash-bot-v37.0.tar.gz 6d6d259d76a32298b8922db170b6187abaa39289701a0c5886403fa6590d7dd7
get ethereal-14.00.tar.gz https://codeload.github.com/AndyGrant/Ethereal/tar.gz/refs/tags/v14.00 ca2c578810b0dc9d19543806df1a5482d334f53f960a3192042cb8722953a528
get texel112.7z https://github.com/peterosterlund2/texel/releases/download/1.12/texel112.7z d9942f0c73089932a01121c7cfaef20c343285e2f218a6b967a86025c30ec87c

# Prebuilt binaries
unzip -q -o "$dl/fruit_21_linux.zip" -d "$src"
install -m 755 "$src/fruit_21_linux/fruit_21_static" "$bin/fruit-2.1"
unzip -q -o "$dl/blunder-8.5.5.zip" -d "$src"
install -m 755 "$src/blunder-8.5.5/linux/blunder-8.5.5-default" "$bin/blunder-8.5.5"
mkdir -p "$src/texel-1.12"
7z x -y -o"$src/texel-1.12" "$dl/texel112.7z" >/dev/null
install -m 755 "$src/texel-1.12/texel112/bin/texel64" "$bin/texel-1.12"

# Stash 37.0
tar xzf "$dl/stash-bot-v37.0.tar.gz" -C "$src"
make -C "$src/stash-bot-v37.0/src" ARCH=x86-64-popcnt -j1 >/dev/null
install -m 755 "$src/stash-bot-v37.0/src/stash" "$bin/stash-37.0"

# Weiss 2.0 (upstream -Werror trips on bundled Pyrrhic with current gcc)
tar xzf "$dl/weiss-2.0.tar.gz" -C "$src"
make -C "$src/weiss-2.0/src" basic WARN="" -j1 >/dev/null
install -m 755 "$src/weiss-2.0/src/weiss" "$bin/weiss-2.0"

# Senpai 2.0: std::exit deadlocks with the detached stdin reader on an open pipe
tar xzf "$dl/senpai-2.0.tar.gz" -C "$src"
python3 - "$src/senpai-2.0" <<'PY'
import sys
root = sys.argv[1]
for f in ("main.cpp", "search.cpp"):
    p = root + "/src/" + f
    s = open(p).read()
    assert "std::exit(EXIT_SUCCESS)" in s, p
    open(p, "w").write(s.replace("std::exit(EXIT_SUCCESS)", "std::_Exit(EXIT_SUCCESS)"))
PY
make -C "$src/senpai-2.0/src" -j1 >/dev/null
install -m 755 "$src/senpai-2.0/src/senpai" "$bin/senpai-2.0"

# Ethereal 14.00, classical source release without NNUE
tar xzf "$dl/ethereal-14.00.tar.gz" -C "$src"
make -C "$src/Ethereal-14.00/src" basic -j1 >/dev/null
install -m 755 "$src/Ethereal-14.00/src/Ethereal" "$bin/ethereal-14.00"

# GNU Chess 6.2.9: detect quit in a buffered read and exit cleanly in UCI mode
tar xzf "$dl/gnuchess-6.2.9.tar.gz" -C "$src"
python3 - "$src/gnuchess-6.2.9" <<'PY'
import sys
root = sys.argv[1]
p = root + "/src/frontend/engine.cc"
s = open(p).read()
old = '''    if ( strcmp(userinputaux,"quit") == 0 || strcmp(userinputaux,"quit\\n") == 0 ) {
\t  SET (flags, QUIT);
    }'''
new = '''    {
      char * line = userinputaux;
      while (line != NULL && *line != '\\0') {
        if (strncmp(line, "quit", 4) == 0 &&
            (line[4] == '\\0' || line[4] == '\\n' || line[4] == '\\r')) {
          SET (flags, QUIT);
          break;
        }
        line = strchr(line, '\\n');
        if (line != NULL) line++;
      }
    }'''
assert old in s, p
open(p, "w").write(s.replace(old, new, 1))
p = root + "/src/main.cc"
s = open(p).read()
old = "  dbg_close();\n\n  /* Termintate adapter and engine threads and join them */"
new = "  dbg_close();\n\n  if ( flags & UCI ) {\n    _exit(0);\n  }\n\n  /* Termintate adapter and engine threads and join them */"
assert old in s, p
open(p, "w").write(s.replace(old, new, 1))
PY
(cd "$src/gnuchess-6.2.9" && ./configure --disable-nls --with-readline >/dev/null && make -C src -j1 >/dev/null)
install -m 755 "$src/gnuchess-6.2.9/src/gnuchess" "$bin/gnuchess-6.2.9"

sha256sum "$bin"/*
