/* Cross-check tool: compiled once per libdeflate build. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include "libdeflate.h"

static unsigned char *read_file(const char *path, size_t *size)
{
	FILE *f = fopen(path, "rb");
	unsigned char *p;
	long n;
	if (!f) { perror(path); exit(2); }
	fseek(f, 0, SEEK_END);
	n = ftell(f);
	fseek(f, 0, SEEK_SET);
	p = malloc(n ? n : 1);
	if (n && fread(p, 1, n, f) != (size_t)n) { perror(path); exit(2); }
	fclose(f);
	*size = n;
	return p;
}

static void write_file(const char *path, const void *p, size_t n)
{
	FILE *f = fopen(path, "wb");
	if (!f) { perror(path); exit(2); }
	if (n) fwrite(p, 1, n, f);
	fclose(f);
}

/* Page container: u32 npages, u32 rawsize, then per page u32 size + bytes. */

int main(int argc, char **argv)
{
	size_t n;
	unsigned char *in;
	if (argc < 4) {
		fprintf(stderr, "usage: %s gcomp|gdec|dcomp|ddec level in out\n", argv[0]);
		return 2;
	}
	in = read_file(argv[3], &n);

	if (!strcmp(argv[1], "dcomp")) {
		struct libdeflate_compressor *c = libdeflate_alloc_compressor(atoi(argv[2]));
		size_t bound = libdeflate_deflate_compress_bound(c, n);
		unsigned char *out = malloc(bound + 4);
		size_t r = libdeflate_deflate_compress(c, in, n, out + 4, bound);
		uint32_t raw = (uint32_t)n;
		if (!r) { fprintf(stderr, "dcomp failed\n"); return 1; }
		memcpy(out, &raw, 4);
		write_file(argv[4], out, r + 4);
		libdeflate_free_compressor(c);
		return 0;
	}
	if (!strcmp(argv[1], "ddec")) {
		struct libdeflate_decompressor *d = libdeflate_alloc_decompressor();
		uint32_t raw;
		unsigned char *out;
		memcpy(&raw, in, 4);
		out = malloc(raw ? raw : 1);
		if (libdeflate_deflate_decompress(d, in + 4, n - 4, out, raw, NULL)) {
			fprintf(stderr, "ddec failed\n");
			return 1;
		}
		write_file(argv[4], out, raw);
		return 0;
	}
#ifndef NO_GDEFLATE
	if (!strcmp(argv[1], "gcomp")) {
		struct libdeflate_gdeflate_compressor *c =
			libdeflate_alloc_gdeflate_compressor(atoi(argv[2]));
		size_t npages, i, total, pos;
		size_t bound = libdeflate_gdeflate_compress_bound(c, n, &npages);
		size_t page_bound = npages ? bound / npages : 0;
		struct libdeflate_gdeflate_out_page *pages = calloc(npages + 1, sizeof(*pages));
		unsigned char *out;
		uint32_t hdr[2] = { (uint32_t)npages, (uint32_t)n };
		for (i = 0; i < npages; i++) {
			pages[i].data = malloc(page_bound);
			pages[i].nbytes = page_bound;
		}
		total = npages ? libdeflate_gdeflate_compress(c, in, n, pages, npages) : 0;
		if (npages && !total) { fprintf(stderr, "gcomp failed\n"); return 1; }
		out = malloc(8 + 4 * npages + total);
		memcpy(out, hdr, 8);
		pos = 8;
		for (i = 0; i < npages; i++) {
			uint32_t s = (uint32_t)pages[i].nbytes;
			memcpy(out + pos, &s, 4);
			memcpy(out + pos + 4, pages[i].data, s);
			pos += 4 + s;
		}
		write_file(argv[4], out, pos);
		libdeflate_free_gdeflate_compressor(c);
		return 0;
	}
	if (!strcmp(argv[1], "gdec")) {
		struct libdeflate_gdeflate_decompressor *d = libdeflate_alloc_gdeflate_decompressor();
		uint32_t hdr[2];
		size_t i, pos = 8, actual = 0;
		struct libdeflate_gdeflate_in_page *pages;
		unsigned char *out;
		memcpy(hdr, in, 8);
		pages = calloc(hdr[0] + 1, sizeof(*pages));
		for (i = 0; i < hdr[0]; i++) {
			uint32_t s;
			memcpy(&s, in + pos, 4);
			pages[i].data = in + pos + 4;
			pages[i].nbytes = s;
			pos += 4 + s;
		}
		out = malloc(hdr[1] ? hdr[1] : 1);
		if (hdr[0] && libdeflate_gdeflate_decompress(d, pages, hdr[0], out, hdr[1], &actual)) {
			fprintf(stderr, "gdec failed\n");
			return 1;
		}
		if (hdr[0] && actual != hdr[1]) {
			fprintf(stderr, "gdec size %zu != %u\n", actual, hdr[1]);
			return 1;
		}
		write_file(argv[4], out, hdr[1]);
		return 0;
	}
#endif
	fprintf(stderr, "bad mode\n");
	return 2;
}
