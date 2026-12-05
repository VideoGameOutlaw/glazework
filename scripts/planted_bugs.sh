#!/bin/sh
# Planted-bug check: applies one realistic bug at a time to a scratch copy of
# the sources, rebuilds, runs the test suite and requires that the named test
# fails. Exits non-zero if any bug goes undetected (or the clean build fails).
#
#   scripts/planted_bugs.sh          run all bugs
#   CXX=g++ scripts/planted_bugs.sh  pick a compiler
#
# Scratch output goes to $WORK (default: ${TMPDIR:-/tmp}/glazework-bugs).
set -eu
ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
WORK=${WORK:-${TMPDIR:-/tmp}/glazework-bugs}
CXX=${CXX:-c++}
FLAGS="-std=c++20 -O1 -ffp-contract=off -pthread -I$ROOT/src"
rm -rf "$WORK"
mkdir -p "$WORK/base"

obj_name() { basename "$1" .cpp; }

# Compile every translation unit once; each bug only recompiles its file.
echo "building clean objects with $CXX ..."
pids=""
for f in "$ROOT"/src/*.cpp "$ROOT"/tests/*.cpp; do
  n=$(obj_name "$f")
  [ "$n" = main ] && continue
  "$CXX" $FLAGS -DGLAZE_SOURCE_DIR="\"$ROOT\"" -c "$f" -o "$WORK/base/$n.o" &
  pids="$pids $!"
  # At most 4 compiler processes at a time.
  set -- $pids
  if [ $# -ge 4 ]; then wait "$1"; shift; pids="$*"; fi
done
for p in $pids; do wait "$p"; done
"$CXX" $FLAGS "$WORK"/base/*.o -o "$WORK/clean_tests"
if ! "$WORK/clean_tests" >"$WORK/clean.log" 2>&1; then
  echo "clean build fails its own tests:"; cat "$WORK/clean.log"; exit 1
fi
echo "clean build: $(tail -n 1 "$WORK/clean.log")"

failures=0
# plant <id> <file> <expected failing test> <description> <original text> <buggy text>
plant() {
  id=$1 file=$2 test=$3 desc=$4 from=$5 to=$6
  dir="$WORK/$id"
  mkdir -p "$dir"
  src="$ROOT/$file"
  n=$(obj_name "$src")
  # Literal (non-regex) replacement that must match exactly one line.
  awk -v from="$from" -v to="$to" '
    { i = index($0, from); if (i) { $0 = substr($0, 1, i - 1) to substr($0, i + length(from)); hits++ } print }
    END { if (hits != 1) exit 3 }' "$src" >"$dir/$n.cpp" || {
    echo "[$id] pattern not found exactly once in $file"; failures=$((failures + 1)); return; }
  cp "$ROOT"/src/*.h "$dir/" 2>/dev/null || true
  cp "$ROOT"/tests/*.h "$ROOT"/tests/*.inc "$dir/" 2>/dev/null || true
  "$CXX" $FLAGS -I"$dir" -DGLAZE_SOURCE_DIR="\"$ROOT\"" -c "$dir/$n.cpp" -o "$dir/$n.o"
  objs=""
  for o in "$WORK"/base/*.o; do
    [ "$(basename "$o")" = "$n.o" ] || objs="$objs $o"
  done
  "$CXX" $FLAGS $objs "$dir/$n.o" -o "$dir/tests"
  if "$dir/tests" >"$dir/log" 2>&1; then
    echo "[$id] NOT DETECTED: $desc"
    failures=$((failures + 1))
  elif grep -q "^FAIL $test " "$dir/log"; then
    echo "[$id] caught by $test ($(grep -c '^FAIL' "$dir/log") failing tests): $desc"
  else
    echo "[$id] tests failed, but not $test: $desc"
    grep '^FAIL' "$dir/log" | sed 's/^/      /'
    failures=$((failures + 1))
  fi
}

plant fill-rule src/clip.cpp fill_rule_rectangle_on_pixel_centres \
  "top-left rule treats right edges (dy > 0) as left edges" \
  "const bool top_left = (t.dy[e] < 0) ||" \
  "const bool top_left = (t.dy[e] > 0) ||"

plant perspective src/raster.cpp perspective_correct_interpolation_vs_ray_cast \
  "varyings interpolated with screen-space barycentrics (no 1/w)" \
  "const double pw0 = b0 * t.invw[0], pw1 = b1 * t.invw[1], pw2 = b2 * t.invw[2];" \
  "const double pw0 = b0, pw1 = b1, pw2 = b2;"

plant near-clip src/clip.cpp clipping_near_plane_matches_view_space_reference \
  "near plane missing from the clip plane list" \
  "kPlanes[6] = {kNear, kFar," \
  "kPlanes[6] = {kFar, kFar,"

plant mip-lod src/texture.cpp mip_lod_selection_matches_expected \
  "LOD measured in half-resolution texels (one level too blurry)" \
  "return 0.5f * float(log2_d(double(rho2)));" \
  "return 0.5f * float(log2_d(double(rho2))) + 1.0f;"

plant msaa-resolve src/pipeline.cpp msaa_resolve_matches_analytic_edge \
  "resolve indexes samples without the per-pixel stride" \
  "sum = sum + color_[index(x, y, s)];" \
  "sum = sum + color_[(size_t(y) * size_t(w_) + size_t(x)) + size_t(s)];"

plant tile-clamp src/raster.cpp watertight_jittered_mesh_every_sample_once \
  "tile clamp is inclusive: tiles also draw their neighbour's first column" \
  "const int x1 = std::min(t.maxx, tx1 - 1);" \
  "const int x1 = std::min(t.maxx, tx1);"

plant else-mask src/shader_vm.cpp shader_divergent_control_flow \
  "else branch re-enables the lanes that took the if branch" \
  "mask = f.parent & ~f.cond;" \
  "mask = f.parent & f.cond;"

plant stale-regs src/shader_vm.cpp divergent_outputs_do_not_leak_between_quads \
  "scratch registers are not reset, so outputs leak from the previous quad" \
  "for (uint16_t r : scratch_regs_) {" \
  "for (uint16_t r : std::vector<uint16_t>{}) {"

if [ "$failures" -ne 0 ]; then
  echo "$failures planted bug(s) not caught"
  exit 1
fi
echo "all planted bugs caught"
rm -rf "$WORK"
