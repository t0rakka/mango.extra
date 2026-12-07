/* Mutate GDeflate pages and make sure decoding never crashes. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "libdeflate.h"

int main(int argc, char **argv)
{
	FILE *f = fopen(argv[1], "rb");
	static unsigned char in[65536], comp[70000], mut[70000], out[65536];
	size_t n = fread(in, 1, sizeof(in), f);
	struct libdeflate_gdeflate_compressor *c = libdeflate_alloc_gdeflate_compressor(atoi(argv[2]));
	struct libdeflate_gdeflate_decompressor *d = libdeflate_alloc_gdeflate_decompressor();
	struct libdeflate_gdeflate_out_page op = { comp, sizeof(comp) };
	size_t npages, csize, i, ok = 0, bad = 0;
	fclose(f);
	libdeflate_gdeflate_compress_bound(c, n, &npages);
	csize = libdeflate_gdeflate_compress(c, in, n, &op, 1);
	if (!csize) { puts("compress failed"); return 1; }
	srand(1234);
	for (i = 0; i < 200000; i++) {
		struct libdeflate_gdeflate_in_page ip;
		size_t len = csize, k, actual;
		unsigned char *buf;
		memcpy(mut, comp, csize);
		switch (rand() % 3) {
		case 0: len = rand() % (csize + 1); break;           /* truncate */
		case 1: for (k = 0; k < 1 + rand() % 4; k++)         /* flip bytes */
				mut[rand() % csize] ^= 1 + rand() % 255;
			break;
		default: len = rand() % (csize + 1);                 /* both */
			if (len) mut[rand() % len] ^= 1 + rand() % 255;
		}
		/* Exact-size heap copy so that ASan sees any overread. */
		buf = malloc(len ? len : 1);
		memcpy(buf, mut, len);
		ip.data = buf;
		ip.nbytes = len;
		if (libdeflate_gdeflate_decompress(d, &ip, 1, out, n, &actual) == LIBDEFLATE_SUCCESS)
			ok++;
		else
			bad++;
		free(buf);
	}
	printf("no crash: %zu decoded, %zu rejected\n", ok, bad);
	return 0;
}
