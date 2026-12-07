#!/bin/sh
# Cross-check the port against upstream and the NVIDIA reference:
#  - port GDeflate decodes with the NVIDIA decoder and vice versa
#  - port DEFLATE output is byte-identical to upstream
#  - fuzzed and round-tripped pages are clean under ASan/UBSan
# ./test.sh quick   skips the sanitizer pass
. "$(dirname "$0")/common.sh"

[ -d "$PORT" ] || "$HERE/setup.sh"
BIN=$WORK/bin
D=$WORK/data
T=$WORK/tmp
mkdir -p "$BIN" "$D" "$T"

build() {
	name=$1; root=$2; flags=$3; libflags=$4; tooldefs=$5; tools=$6
	obj=$WORK/obj_$name
	rm -rf "$obj" && mkdir -p "$obj"
	for f in $(cd "$root" && find lib -name '*.c'); do
		$CC $flags $libflags -c "$root/$f" -o "$obj/$(echo $f | tr / _).o"
	done
	for tool in $tools; do
		$CC $flags $tooldefs -I"$root" "$HERE/test/$tool.c" "$obj"/*.o -o "$BIN/${tool}_$name"
	done
}

O="-O2 -w"
S="-O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer -w"
build up   "$UPSTREAM" "$O" "" "-DNO_GDEFLATE" "ldtool"
build nv   "$NVIDIA"   "$O" "-I$NVIDIA -I$NVIDIA/common" "" "ldtool bench"
build port "$PORT"     "$O" "" "" "ldtool bench"
echo built

if [ ! -f "$D/.done" ]; then
	: > "$D/empty"
	printf 'a' > "$D/one"
	printf 'ab' > "$D/two"
	head -c 100 "$HERE/README.md" > "$D/text100"
	cat "$PORT"/lib/*.c "$PORT"/lib/*.h "$NVIDIA"/lib/*.c > "$D/src_all"
	head -c 65535 "$D/src_all" > "$D/p65535"
	head -c 65536 "$D/src_all" > "$D/p65536"
	head -c 65537 "$D/src_all" > "$D/p65537"
	head -c 1048576 /dev/zero > "$D/zeros1m"
	head -c 300000 /dev/urandom > "$D/random300k"
	# long run, then text repeated beyond 32 KiB
	{ head -c 70000 /dev/zero | tr '\0' 'x'; head -c 200000 "$D/src_all"; head -c 200000 "$D/src_all"; } > "$D/repeats"
	cp "$BIN/ldtool_up" "$D/binary"
	# random block repeated 40000 bytes later: offsets above 32768
	head -c 40000 /dev/urandom > "$T/r40"
	cat "$T/r40" "$T/r40" "$T/r40" > "$D/far_offsets"
	touch "$D/.done"
fi

cd "$BIN"
fail=0
: > "$WORK/sizes.txt"
for f in "$D"/*; do
	b=$(basename "$f")
	for L in 0 1 2 3 4 5 6 7 8 9 10 11 12; do
		./ldtool_port gcomp $L "$f" "$T/p.gd" || { echo "FAIL port gcomp $b L$L"; fail=1; continue; }
		./ldtool_nv gdec 0 "$T/p.gd" "$T/out" && cmp -s "$f" "$T/out" || { echo "FAIL nvidia decode of port $b L$L"; fail=1; }
		./ldtool_port gdec 0 "$T/p.gd" "$T/out" && cmp -s "$f" "$T/out" || { echo "FAIL port decode of port $b L$L"; fail=1; }
		./ldtool_nv gcomp $L "$f" "$T/n.gd" || { echo "FAIL nvidia gcomp $b L$L"; fail=1; continue; }
		./ldtool_port gdec 0 "$T/n.gd" "$T/out" && cmp -s "$f" "$T/out" || { echo "FAIL port decode of nvidia $b L$L"; fail=1; }
		./ldtool_port dcomp $L "$f" "$T/p.df" && ./ldtool_up dcomp $L "$f" "$T/u.df" || { echo "FAIL dcomp $b L$L"; fail=1; continue; }
		cmp -s "$T/p.df" "$T/u.df" || { echo "FAIL deflate differs from upstream $b L$L"; fail=1; }
		echo "$b L$L orig=$(wc -c < "$f") nvidia=$(wc -c < "$T/n.gd") port=$(wc -c < "$T/p.gd")" >> "$WORK/sizes.txt"
	done
done
[ $fail = 0 ] || { echo "cross-check FAILED"; exit 1; }
echo "cross-check OK (sizes in $WORK/sizes.txt)"

[ "$1" = quick ] && exit 0

build asan "$PORT" "$S" "" "" "ldtool fuzz"
./fuzz_asan "$D/p65536" 6
./fuzz_asan "$D/binary" 1
./fuzz_asan "$D/random300k" 0
./fuzz_asan "$D/src_all" 12
./fuzz_asan "$D/repeats" 9
for L in 0 1 6 9 12; do
	for f in "$D"/*; do
		./ldtool_asan gcomp $L "$f" "$T/x.gd" && ./ldtool_asan gdec 0 "$T/x.gd" "$T/out"
		cmp -s "$f" "$T/out" || { echo "ASAN GDEFLATE ROUNDTRIP FAIL $f L$L"; exit 1; }
		./ldtool_asan dcomp $L "$f" "$T/x.df" && ./ldtool_asan ddec 0 "$T/x.df" "$T/out"
		cmp -s "$f" "$T/out" || { echo "ASAN DEFLATE ROUNDTRIP FAIL $f L$L"; exit 1; }
	done
done
echo "sanitizer pass OK"
