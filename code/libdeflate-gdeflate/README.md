# libdeflate + GDeflate

Maintenance kit for mango's vendored libdeflate (`mango/source/external/libdeflate`):
upstream [libdeflate](https://github.com/ebiggers/libdeflate) with NVIDIA's GDeflate
additions ported from their 1.8-based fork ([NVIDIA/libdeflate](https://github.com/NVIDIA/libdeflate)).

The port is stored as `patches/gdeflate.patch` against the upstream tag in `patches/BASE`.
Everything else is fetched into `work/` (ignored by git).

## Scripts

| Script | Purpose |
|---|---|
| `setup.sh` | Clone upstream and NVIDIA's reference, recreate `work/port` (branch `gdeflate`) from the patch |
| `test.sh` | Cross-check against NVIDIA's decoder and upstream DEFLATE output, then fuzz under ASan/UBSan (`test.sh quick` skips sanitizers) |
| `bench.sh` | Single-threaded GDeflate speed and ratio, NVIDIA vs port |
| `rebase.sh <tag>` | Move the port onto a new upstream release |
| `export.sh` | Regenerate the patch from `work/port` and copy the result into mango |

Set `MANGO=/path/to/mango` if mango is not a sibling of `mango.extra`.

## Updating to a new libdeflate release

```sh
./setup.sh
./rebase.sh v1.28      # resolve conflicts in work/port, then: git rebase --continue
./test.sh
./export.sh
```

Then update the version string in mango's `cmake/mango_find_module.cmake` and the
`CMakeLists.txt` comment, build, and run mango's `core_compress` tests and `codecbench`.

## What the patch changes

The GDeflate format: deflate64 tables (length slot 28 = 3 + 16 extra bits, offset slots
30/31 up to 65535), 64 KiB pages, and 32 interleaved lanes of 32-bit packets with
round-robin symbol distribution and deferred offset bits.

- `lib/deflate_constants.h`: `WITH_GDEFLATE` turns on `GDEFLATE`/`DEFLATE64` and the lane constants.
- `lib/matchfinder_common.h`, `lib/hc_matchfinder.h`: 32-bit match positions for the 64 KiB
  window (the SIMD matchfinder init/rebase is skipped for that build).
- `lib/deflate_compress.c`: deflate64 slot tables, plus a `GDEFLATE` section with the lane
  bit writer and a GDeflate `deflate_flush_block`. The parsers are shared with upstream.
- `lib/gdeflate_compress.c`: compiles `deflate_compress.c` a second time with GDeflate on and
  the public API hidden, so DEFLATE and GDeflate coexist in one library.
- `lib/gdeflate_decompress*.{c,h}`: NVIDIA's lane decoder, self-contained, plus a bounds check
  on refills (the 1.8 decoder reads past the end of truncated pages).
- `libdeflate.h`: the `libdeflate_gdeflate_*` API, including `_ex` allocators.
- `COPYING`, `README.md`: NVIDIA's Apache-2.0 notice and a note about the port.

Matches are capped at 258 bytes, because the near-optimal parser packs lengths into 9 bits.
The bitstream is still valid GDeflate; highly repetitive data just compresses a bit worse.

## Where updates need manual work

- Upstream changes to `deflate_flush_block`, the block cost model, or the Huffman header code
  must be mirrored into the GDeflate `deflate_flush_block`.
- Changes to the parsers' output (`deflate_sequence`, near-optimal item packing) need the
  GDeflate symbol writers adjusted.
- New SIMD matchfinder code that assumes 16-bit positions must be excluded under `DEFLATE64`.

Upstream decoder changes never conflict, since the GDeflate decoder is separate.
