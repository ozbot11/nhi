#!/usr/bin/env bash
# Build the release downloads: one self-contained program per system and CPU
# level, with the network built in.
#
#   scripts/build_release.sh NET VERSION [OUTDIR]
#   scripts/build_release.sh nn.bin 1.0 dist
#
# Needs g++ and, for Windows, g++-mingw-w64-x86-64-posix (Debian and Ubuntu).
set -euo pipefail
[ $# -ge 2 ] || { sed -n '2,8p' "$0"; exit 1; }
net=$(realpath "$1"); version=$2; out=${3:-dist}
mkdir -p "$out"; out=$(realpath "$out")
cd "$(dirname "$0")/.."

flags=(-std=c++17 -O3 -DNDEBUG -Wall -Wextra -Isrc "-DEMBED_NET=\"$net\"" -static -pthread -s)

build() {  # compiler, -march level, file name, extra flags
    "$1" "${flags[@]}" "-march=$2" "${@:4}" src/*.cpp -o "$out/$3"
    echo "built $3"
}

# avx512: AMD since Zen 4, Intel servers and 11th generation Core. avx2: Intel since
# 2013 (Haswell), AMD since 2015. sse4: any x86-64 since 2009.
build g++ x86-64-v4 "nhi-$version-linux-avx512"
build g++ x86-64-v3 "nhi-$version-linux-avx2"
build g++ x86-64-v2 "nhi-$version-linux-sse4"
# GCC does not keep 32-byte stack alignment on Windows (bug 54412), so aligned
# AVX moves could crash there; have the assembler emit unaligned ones.
build x86_64-w64-mingw32-g++-posix x86-64-v4 "nhi-$version-windows-avx512.exe" \
    -Wa,-muse-unaligned-vector-move
build x86_64-w64-mingw32-g++-posix x86-64-v3 "nhi-$version-windows-avx2.exe" \
    -Wa,-muse-unaligned-vector-move
build x86_64-w64-mingw32-g++-posix x86-64-v2 "nhi-$version-windows-sse4.exe"

cd "$out" && sha256sum "nhi-$version-"* > SHA256SUMS && cat SHA256SUMS
