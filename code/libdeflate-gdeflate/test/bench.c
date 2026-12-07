/* Single-threaded GDeflate page throughput for one libdeflate build. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "libdeflate.h"

static double now(void)
{
	struct timespec t;
	clock_gettime(CLOCK_MONOTONIC, &t);
	return t.tv_sec + t.tv_nsec * 1e-9;
}

int main(int argc, char **argv)
{
	FILE *f = fopen(argv[1], "rb");
	size_t n, npages, i, csize = 0;
	unsigned char *in, *out;
	int level;
	fseek(f, 0, SEEK_END); n = ftell(f); fseek(f, 0, SEEK_SET);
	in = malloc(n); out = malloc(n);
	fread(in, 1, n, f); fclose(f);
	for (level = 1; level <= 12; level++) {
		struct libdeflate_gdeflate_compressor *c = libdeflate_alloc_gdeflate_compressor(level);
		struct libdeflate_gdeflate_decompressor *d = libdeflate_alloc_gdeflate_decompressor();
		size_t bound = libdeflate_gdeflate_compress_bound(c, n, &npages);
		struct libdeflate_gdeflate_out_page *op = calloc(npages, sizeof(*op));
		struct libdeflate_gdeflate_in_page *ip = calloc(npages, sizeof(*ip));
		double t0, t1, t2, best_c = 1e9, best_d = 1e9;
		int r;
		for (i = 0; i < npages; i++) { op[i].data = malloc(bound / npages); }
		for (r = 0; r < 5; r++) {
			size_t actual = 0;
			for (i = 0; i < npages; i++) op[i].nbytes = bound / npages;
			t0 = now();
			csize = libdeflate_gdeflate_compress(c, in, n, op, npages);
			t1 = now();
			for (i = 0; i < npages; i++) { ip[i].data = op[i].data; ip[i].nbytes = op[i].nbytes; }
			libdeflate_gdeflate_decompress(d, ip, npages, out, n, &actual);
			t2 = now();
			if (t1 - t0 < best_c) best_c = t1 - t0;
			if (t2 - t1 < best_d) best_d = t2 - t1;
			if (memcmp(in, out, n)) { printf("MISMATCH\n"); return 1; }
		}
		printf("L%-2d %6.2f%%  comp %7.1f MB/s  decomp %7.1f MB/s\n", level,
		       100.0 * csize / n, n / best_c / 1e6, n / best_d / 1e6);
		libdeflate_free_gdeflate_compressor(c);
		libdeflate_free_gdeflate_decompressor(d);
	}
	return 0;
}
