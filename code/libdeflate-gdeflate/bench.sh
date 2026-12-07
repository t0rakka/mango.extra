#!/bin/sh
# Single-threaded GDeflate speed and ratio, NVIDIA reference vs port.
# ./bench.sh [file]   (defaults to the generated source-text sample)
. "$(dirname "$0")/common.sh"

[ -x "$WORK/bin/bench_port" ] || "$HERE/test.sh" quick
FILE=${1:-$WORK/data/src_all}
for b in nv port; do
	echo "== $b: $FILE"
	"$WORK/bin/bench_$b" "$FILE"
done
