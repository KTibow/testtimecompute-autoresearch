#include "bastion.h"
#include <stdlib.h>
#include <string.h>

size_t remaining(const Cursor *c) {
    return c->pos <= c->len ? c->len - c->pos : 0;
}

uint8_t rd_u8(Cursor *c) {
    if (c->pos + 1 > c->len) { c->error = 1; return 0; }
    return c->data[c->pos++];
}

uint16_t rd_u16(Cursor *c) {
    if (c->pos + 2 > c->len) { c->error = 1; return 0; }
    uint16_t v = (uint16_t)((c->data[c->pos] << 8) | c->data[c->pos + 1]);
    c->pos += 2;
    return v;
}

uint32_t rd_u32(Cursor *c) {
    if (c->pos + 4 > c->len) { c->error = 1; return 0; }
    uint32_t v = ((uint32_t)c->data[c->pos] << 24) | ((uint32_t)c->data[c->pos + 1] << 16) |
                 ((uint32_t)c->data[c->pos + 2] << 8) | (uint32_t)c->data[c->pos + 3];
    c->pos += 4;
    return v;
}

const uint8_t *rd_bytes(Cursor *c, size_t n) {
    if (c->pos + n > c->len) { c->error = 1; return NULL; }
    const uint8_t *p = c->data + c->pos;
    c->pos += n;
    return p;
}

void *xmalloc(size_t n) {
    void *p = malloc(n ? n : 1);
    if (!p) { fprintf(stderr, "oom\n"); exit(2); }
    return p;
}

void *xcalloc(size_t n, size_t sz) {
    void *p = calloc(n ? n : 1, sz ? sz : 1);
    if (!p) { fprintf(stderr, "oom\n"); exit(2); }
    return p;
}

/* Decode a lowercase/uppercase hex string of `inlen` chars into `out`.
 * Returns the number of bytes written, or -1 on a non-hex character. */
static int hexval(int ch) {
    if (ch >= '0' && ch <= '9') return ch - '0';
    if (ch >= 'a' && ch <= 'f') return ch - 'a' + 10;
    if (ch >= 'A' && ch <= 'F') return ch - 'A' + 10;
    return -1;
}

int hex_decode(const char *in, size_t inlen, uint8_t *out, size_t outcap) {
    size_t nbytes = inlen / 2;
    if (nbytes > outcap) return -1;
    for (size_t i = 0; i < nbytes; i++) {
        int hi = hexval((unsigned char)in[i * 2]);
        int lo = hexval((unsigned char)in[i * 2 + 1]);
        if (hi < 0 || lo < 0) return -1;
        out[i] = (uint8_t)((hi << 4) | lo);
    }
    return (int)nbytes;
}
