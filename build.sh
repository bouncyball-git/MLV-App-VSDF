#!/usr/bin/env bash
# Command-line build for the MLV App Qt application (no Qt Creator needed).
#
# Builds out-of-source into build/<qt>-<mode>/ so the source tree stays clean
# and Qt5/Qt6 or debug/release builds can coexist without full rebuilds.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PRO="$ROOT/platform/qt/MLVApp.pro"

QT=6
MODE=release
CLEAN=0
RUN=0
INSTALL=0
JOBS="$(nproc 2>/dev/null || echo 4)"

usage() {
    cat <<EOF
Usage: ./build.sh [options] [-- app args]

Options:
  -6, --qt6       build with Qt6 (default)
  -5, --qt5       build with Qt5
  -r, --release   release build (default)
  -d, --debug     debug build
  -c, --clean     delete the build directory first (full rebuild)
  -i, --install   run 'make install' afterwards (binary, ffmpeg, raw2mlv -> ~/bin)
  -R, --run       start the app after a successful build
  -j N            parallel jobs (default: $JOBS)
  -h, --help      show this help

Output: build/qt<5|6>-<release|debug>/mlvapp
Anything after '--' is passed to the app when --run is used.
EOF
}

APP_ARGS=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        -6|--qt6)     QT=6 ;;
        -5|--qt5)     QT=5 ;;
        -r|--release) MODE=release ;;
        -d|--debug)   MODE=debug ;;
        -c|--clean)   CLEAN=1 ;;
        -i|--install) INSTALL=1 ;;
        -R|--run)     RUN=1 ;;
        -j)           JOBS="${2:?-j needs a number}"; shift ;;
        -j*)          JOBS="${1#-j}" ;;
        -h|--help)    usage; exit 0 ;;
        --)           shift; APP_ARGS=("$@"); break ;;
        *)            echo "Unknown option: $1" >&2; usage >&2; exit 1 ;;
    esac
    shift
done

# Find a qmake for the requested Qt major version.
find_qmake() {
    local candidates
    if [[ $QT == 6 ]]; then
        candidates=(qmake6 qmake-qt6 qmake)
    else
        candidates=(qmake-qt5 qmake5 qmake)
    fi
    for q in "${candidates[@]}"; do
        if command -v "$q" >/dev/null 2>&1 &&
           [[ "$("$q" -query QT_VERSION 2>/dev/null)" == "$QT".* ]]; then
            echo "$q"
            return 0
        fi
    done
    return 1
}

QMAKE="$(find_qmake)" || { echo "Error: no qmake for Qt$QT found in PATH." >&2; exit 1; }
BUILD="$ROOT/build/qt$QT-$MODE"

if [[ $MODE == debug ]]; then
    QMAKE_CONFIG=(CONFIG+=debug CONFIG-=release)
else
    QMAKE_CONFIG=(CONFIG+=release CONFIG-=debug)
fi

# MLVApp.pro forces -std=c++11 on Linux, but Qt6 requires C++17. Assignments
# after -after are applied once the .pro is processed, so the later -std wins.
if [[ $QT == 6 ]]; then
    QMAKE_CONFIG+=(-after "QMAKE_CXXFLAGS+=-std=c++17")
fi

echo "==> Qt $("$QMAKE" -query QT_VERSION) ($QMAKE), $MODE, $JOBS jobs"
echo "==> Build dir: $BUILD"

if [[ $CLEAN == 1 && -d $BUILD ]]; then
    echo "==> Cleaning"
    rm -rf "$BUILD"
fi
mkdir -p "$BUILD"
cd "$BUILD"

# qmake only on first configure; the generated Makefile re-runs qmake itself
# whenever MLVApp.pro changes.
if [[ ! -f Makefile ]]; then
    echo "==> Running qmake"
    "$QMAKE" "$PRO" "${QMAKE_CONFIG[@]}"
fi

echo "==> Building"
make -j"$JOBS"

if [[ $INSTALL == 1 ]]; then
    echo "==> Installing"
    make install
fi

echo "==> Done: $BUILD/mlvapp"

if [[ $RUN == 1 ]]; then
    exec "$BUILD/mlvapp" "${APP_ARGS[@]}"
fi
