#!/usr/bin/env bash
# Regression check of the library against stored fingerprints: scripted solver sessions (all four demo scenes, load
# and region drags, f16 and f32 work vectors), rendered images and the recorder's composited frames.
#   cpp/tests/check.sh [build dir] [--update]        default build dir: cpp/build/ref
# The fingerprints in cpp/tests/golden were produced on Dawn v20260911.162847 (tools/fetch_deps.sh dawn-ref), on which
# the JavaScript implementation that this library replaced gave bit-identical results (see cpp/README.md). They hold
# for that Dawn revision and one GPU driver family; another Dawn compiles the same WGSL to slightly different
# arithmetic. --update rewrites them (after an intended change of results).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD="${1:-$HERE/../build/ref}"; [ "${1:-}" = "--update" ] && BUILD="$HERE/../build/ref"
UPDATE=0; for a in "$@"; do [ "$a" = "--update" ] && UPDATE=1; done
TMP="$(mktemp -d)"; trap 'rm -rf "$TMP"' EXIT
mkdir -p "$HERE/golden"
fail=0
check() {  # name, file with the new fingerprints
  if [ "$UPDATE" = 1 ]; then cp "$2" "$HERE/golden/$1.txt"; echo "updated  $1"
  elif diff -q "$2" "$HERE/golden/$1.txt" >/dev/null 2>&1; then echo "ok       $1"
  else echo "DIFFERS  $1"; diff "$2" "$HERE/golden/$1.txt" | head -4 || true; fail=1; fi
}
for c in "$HERE"/cases/*.txt; do
  name="$(basename "$c" .txt)"
  "$BUILD/apps/topopt_solver_check" "$c" "$TMP" 2>/dev/null | grep '^hash' > "$TMP/$name.out" || true
  check "$name" "$TMP/$name.out"
done
# (the recorder plays like the page; a fixed number of updates per frame instead of the page's policy, which depends
# on the GPU's timings)
"$BUILD/apps/headless/topopt_record" --n 32 --size 320x180 --k 2 --out "$TMP/rec.mp4" --frame-hashes "$TMP/recorder_64x32x32_320x180.out" >/dev/null 2>&1
check recorder_64x32x32_320x180 "$TMP/recorder_64x32x32_320x180.out"
# (the plain solver with one update per frame: the frames that were compared with the JavaScript recorder)
"$BUILD/apps/headless/topopt_record" --n 32 --size 320x180 --k 1 --sparse 0 --coarse-start 0 --coarse-on-move 0 --gate 1e-3 --out "$TMP/rec.mp4" \
  --frame-hashes "$TMP/recorder_plain_64x32x32_320x180.out" >/dev/null 2>&1
check recorder_plain_64x32x32_320x180 "$TMP/recorder_plain_64x32x32_320x180.out"
[ "$fail" = 0 ] && echo "all fingerprints match" || { echo "fingerprints differ"; exit 1; }
