#include "bastion.h"
#include <stdlib.h>
#include <string.h>

Store *store_new(void) {
    Store *s = xcalloc(1, sizeof(Store));
    s->cap = 8;
    s->entries = xcalloc(s->cap, sizeof(Entry));
    s->count = 0;
    return s;
}

void store_free(Store *s) {
    if (!s) return;
    for (uint32_t i = 0; i < s->count; i++) {
        free(s->entries[i].key);
        free(s->entries[i].val);
    }
    free(s->entries);
    free(s);
}

Entry *store_find(Store *s, const char *key) {
    for (uint32_t i = 0; i < s->count; i++) {
        if (strcmp(s->entries[i].key, key) == 0) return &s->entries[i];
    }
    return NULL;
}

static void store_grow(Store *s) {
    if (s->count < s->cap) return;
    uint32_t ncap = s->cap * 2;
    Entry *ne = xmalloc((size_t)ncap * sizeof(Entry));
    memcpy(ne, s->entries, (size_t)s->count * sizeof(Entry));
    free(s->entries);
    s->entries = ne;
    s->cap = ncap;
}

int store_set(Store *s, const char *key, const uint8_t *val, uint32_t vlen, uint8_t level) {
    if (s->count >= MAX_STORE_KEYS) return -1;
    Entry *e = store_find(s, key);
    if (e) {
        free(e->val);
        e->val = xmalloc(vlen ? vlen : 1);
        memcpy(e->val, val, vlen);
        e->vlen = vlen;
        e->level = level;
        return 0;
    }
    store_grow(s);
    e = &s->entries[s->count++];
    e->key = xmalloc(strlen(key) + 1);
    memcpy(e->key, key, strlen(key) + 1);
    e->val = xmalloc(vlen ? vlen : 1);
    memcpy(e->val, val, vlen);
    e->vlen = vlen;
    e->level = level;
    return 0;
}

int store_del(Store *s, const char *key) {
    for (uint32_t i = 0; i < s->count; i++) {
        if (strcmp(s->entries[i].key, key) == 0) {
            free(s->entries[i].key);
            free(s->entries[i].val);
            s->entries[i] = s->entries[s->count - 1];
            s->count--;
            return 0;
        }
    }
    return -1;
}
