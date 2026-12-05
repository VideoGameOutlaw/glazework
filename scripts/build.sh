#!/bin/sh
# Configure, build and test with CMake. Works from any directory.
#   scripts/build.sh            build + run tests
#   scripts/build.sh --no-test  build only
# Build output goes to $BUILD_DIR (default: ${TMPDIR:-/tmp}/glazework-build).
set -eu
ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
BUILD_DIR=${BUILD_DIR:-${TMPDIR:-/tmp}/glazework-build}
JOBS=${JOBS:-4}
cmake -S "$ROOT" -B "$BUILD_DIR" -DCMAKE_BUILD_TYPE=Release >/dev/null
cmake --build "$BUILD_DIR" -j "$JOBS"
if [ "${1:-}" != "--no-test" ]; then
  "$BUILD_DIR/glaze_tests"
fi
echo "binaries: $BUILD_DIR/glazework $BUILD_DIR/glaze_tests"
