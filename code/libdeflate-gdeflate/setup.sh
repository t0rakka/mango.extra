#!/bin/sh
# Clone upstream and the NVIDIA reference, and recreate the port branch by
# applying patches/gdeflate.patch on top of patches/BASE.
. "$(dirname "$0")/common.sh"

mkdir -p "$WORK"

if [ ! -d "$UPSTREAM" ]; then
	git clone -q "$UPSTREAM_URL" "$UPSTREAM"
fi
git -C "$UPSTREAM" fetch -q --tags
git -C "$UPSTREAM" checkout -q "$BASE"

if [ ! -d "$NVIDIA" ]; then
	git clone -q "$NVIDIA_URL" "$NVIDIA"
fi
git -C "$NVIDIA" checkout -q "$NVIDIA_COMMIT"

rm -rf "$PORT"
git clone -q "$UPSTREAM" "$PORT"
git -C "$PORT" checkout -q -b gdeflate "$BASE"
git -C "$PORT" apply --index "$PATCH"
git -C "$PORT" -c user.name=port -c user.email=port@localhost commit -q -m "GDeflate port"

echo "work tree ready: $PORT (gdeflate on $BASE)"
