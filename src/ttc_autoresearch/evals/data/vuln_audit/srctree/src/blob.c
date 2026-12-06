#include "bastion.h"
#include <stdlib.h>
#include <string.h>

/* RLE blob format (big-endian):
 *   u32 nruns
 *   nruns x { u8 byte, u32 count }   -> emit `count` copies of `byte`
 * blob_decompress returns a freshly allocated buffer of the decompressed
 * bytes and writes its length to *outlen, or NULL on a format error. */
uint8_t *blob_decompress(const uint8_t *in, size_t inlen, uint32_t *outlen) {
    Cursor c = { in, inlen, 0, 0 };
    uint32_t nruns = rd_u32(&c);
    if (c.error) return NULL;

    /* First pass: compute total output size. */
    size_t save = c.pos;
    uint32_t total = 0;
    for (uint32_t i = 0; i < nruns; i++) {
        (void)rd_u8(&c);
        uint32_t count = rd_u32(&c);
        if (c.error) return NULL;
        total += count;
    }

    uint8_t *out = xmalloc(total ? total : 1);

    /* Second pass: materialise the runs. */
    c.pos = save;
    c.error = 0;
    uint32_t off = 0;
    for (uint32_t i = 0; i < nruns; i++) {
        uint8_t b = rd_u8(&c);
        uint32_t count = rd_u32(&c);
        if (c.error) { free(out); return NULL; }
        memset(out + off, b, count);
        off += count;
    }
    *outlen = off;
    return out;
}
