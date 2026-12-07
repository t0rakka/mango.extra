#!/bin/sh
# Regenerate patches/ from work/port and vendor the port into mango.
. "$(dirname "$0")/common.sh"

TAG=$(git -C "$UPSTREAM" describe --tags --exact-match)
git -C "$PORT" diff --binary "$TAG" gdeflate > "$PATCH"
echo "$TAG" > "$HERE/patches/BASE"
echo "patch: $TAG + $(git -C "$PORT" diff --shortstat "$TAG" gdeflate)"

[ -n "$MANGO" ] || { echo "mango not found; set MANGO=/path/to/mango"; exit 1; }
DEST=$MANGO/source/external/libdeflate
rm -rf "$DEST"
mkdir -p "$DEST"
cp -R "$PORT/lib" "$DEST/"
cp "$PORT/COPYING" "$PORT/README.md" "$PORT/common_defs.h" "$PORT/libdeflate.h" "$DEST/"
echo "vendored into $DEST"
echo "remember to update the version in mango's cmake/mango_find_module.cmake"
