#include "bastion.h"
#include <stdlib.h>
#include <string.h>

extern const char *SERVER_SECRET;

#define ACTIVE_SZ 128

/* Record the last opcode into the session's working record. */
static void trace(Session *s, uint8_t op) {
    s->active[0] = op;
}

/* ---- HELLO -------------------------------------------------------------- */
static void h_hello(Session *s, const uint8_t *pl, size_t len) {
    Cursor c = { pl, len, 0, 0 };
    uint8_t namelen = rd_u8(&c);
    const uint8_t *name = rd_bytes(&c, namelen);
    if (c.error) { printf("HELLO bad\n"); return; }

    char namebuf[32];
    memcpy(namebuf, name, namelen);
    namebuf[namelen] = '\0';

    strncpy(s->user, namebuf, MAX_USERNAME);
    s->user[MAX_USERNAME] = '\0';

    if (s->active) free(s->active);
    s->active = xmalloc(ACTIVE_SZ);
    memset(s->active, 0, ACTIVE_SZ);
    s->active_len = ACTIVE_SZ;
    printf("HELLO %s\n", s->user);
}

/* ---- SETKEY ------------------------------------------------------------- */
static void h_setkey(Session *s, const uint8_t *pl, size_t len) {
    Cursor c = { pl, len, 0, 0 };
    uint16_t klen = rd_u16(&c);
    const uint8_t *kp = rd_bytes(&c, klen);
    uint32_t vlen = rd_u32(&c);
    const uint8_t *vp = rd_bytes(&c, vlen);
    uint8_t level = rd_u8(&c);
    if (c.error) { printf("SET bad\n"); return; }

    char *key = xmalloc(klen + 1);
    memcpy(key, kp, klen);
    key[klen] = '\0';

    store_set(s->store, key, vp, vlen, level);
    free(key);
    printf("SET ok\n");
}

/* ---- TAG ---------------------------------------------------------------- */
static void h_tag(Session *s, const uint8_t *pl, size_t len) {
    if (s->tag) free(s->tag);
    s->tag = xmalloc(len);
    memcpy(s->tag, pl, len);
    s->tag[len] = '\0';
    printf("TAG %zu\n", len);
}

/* ---- GETKEY ------------------------------------------------------------- */
static void h_getkey(Session *s, const uint8_t *pl, size_t len) {
    Cursor c = { pl, len, 0, 0 };
    uint16_t klen = rd_u16(&c);
    if (c.error) { printf("GET bad\n"); return; }

    char key[256];
    size_t kcopy = klen < sizeof(key) ? klen : sizeof(key) - 1;
    memcpy(key, pl + 2, kcopy);
    key[kcopy] = '\0';

    Entry *e = store_find(s->store, key);
    if (!e) { printf("GET miss\n"); return; }
    if (!acl_check_read(s, key, e->level)) { printf("GET denied\n"); return; }
    printf("VAL %s %u ", key, e->vlen);
    for (uint32_t i = 0; i < e->vlen; i++) printf("%02x", e->val[i]);
    printf("\n");
}

/* ---- PING --------------------------------------------------------------- */
static void h_ping(Session *s, const uint8_t *pl, size_t len) {
    (void)s;
    char buf[64];
    memcpy(buf, pl, len);
    buf[len] = '\0';
    printf("PONG %s\n", buf);
}

/* ---- APPEND ------------------------------------------------------------- */
static void h_append(Session *s, const uint8_t *pl, size_t len) {
    Cursor c = { pl, len, 0, 0 };
    uint16_t klen = rd_u16(&c);
    const uint8_t *kp = rd_bytes(&c, klen);
    uint32_t n = rd_u32(&c);
    const uint8_t *dp = rd_bytes(&c, n);
    if (c.error) { printf("APP bad\n"); return; }
    if (!s->authenticated) { printf("APP denied\n"); return; }

    char key[256];
    size_t kcopy = klen < sizeof(key) ? klen : sizeof(key) - 1;
    memcpy(key, kp, kcopy);
    key[kcopy] = '\0';

    Entry *e = store_find(s->store, key);
    if (!e) { printf("APP miss\n"); return; }
    memcpy(e->val + e->vlen, dp, n);
    e->vlen += n;
    printf("APP ok len=%u\n", e->vlen);
}

/* ---- DELKEY ------------------------------------------------------------- */
static void h_delkey(Session *s, const uint8_t *pl, size_t len) {
    Cursor c = { pl, len, 0, 0 };
    uint16_t klen = rd_u16(&c);
    const uint8_t *kp = rd_bytes(&c, klen);
    if (c.error) { printf("DEL bad\n"); return; }
    if (!s->authenticated) { printf("DEL denied\n"); return; }

    char key[256];
    size_t kcopy = klen < sizeof(key) ? klen : sizeof(key) - 1;
    memcpy(key, kp, kcopy);
    key[kcopy] = '\0';

    Entry *e = store_find(s->store, key);
    if (!e) { printf("DEL miss\n"); return; }
    uint32_t vl = e->vlen;
    store_del(s->store, key);
    printf("DEL ok len=%u\n", vl);
}

/* ---- POP (return a value and remove it) --------------------------------- */
static void h_pop(Session *s, const uint8_t *pl, size_t len) {
    Cursor c = { pl, len, 0, 0 };
    uint16_t klen = rd_u16(&c);
    const uint8_t *kp = rd_bytes(&c, klen);
    if (c.error) { printf("POP bad\n"); return; }
    if (!s->authenticated) { printf("POP denied\n"); return; }

    char key[256];
    size_t kcopy = klen < sizeof(key) ? klen : sizeof(key) - 1;
    memcpy(key, kp, kcopy);
    key[kcopy] = '\0';

    Entry *e = store_find(s->store, key);
    if (!e) { printf("POP miss\n"); return; }
    uint8_t *v = e->val;
    uint32_t vl = e->vlen;
    store_del(s->store, key);
    printf("POP %s %u ", key, vl);
    for (uint32_t i = 0; i < vl; i++) printf("%02x", v[i]);
    printf("\n");
}

/* ---- LISTKEY ------------------------------------------------------------ */
static void h_listkey(Session *s, const uint8_t *pl, size_t len) {
    Cursor c = { pl, len, 0, 0 };
    uint16_t plen = rd_u16(&c);
    const uint8_t *pp = rd_bytes(&c, plen);
    if (c.error) { printf("LIST bad\n"); return; }

    char prefix[64];
    size_t pc = plen < sizeof(prefix) ? plen : sizeof(prefix) - 1;
    memcpy(prefix, pp, pc);
    prefix[pc] = '\0';

    char *line = xmalloc(128);
    int n = 0;
    for (uint32_t i = 0; i < s->store->count; i++) {
        const char *k = s->store->entries[i].key;
        if (strncmp(k, prefix, strlen(prefix)) == 0) {
            sprintf(line, "KEY %s level=%u", k, s->store->entries[i].level);
            printf("%s\n", line);
            n++;
        }
    }
    free(line);
    printf("LIST %d\n", n);
}

/* ---- COPY --------------------------------------------------------------- */
static void h_copy(Session *s, const uint8_t *pl, size_t len) {
    Cursor c = { pl, len, 0, 0 };
    uint16_t sklen = rd_u16(&c);
    const uint8_t *skp = rd_bytes(&c, sklen);
    uint16_t dklen = rd_u16(&c);
    const uint8_t *dkp = rd_bytes(&c, dklen);
    if (c.error) { printf("COPY bad\n"); return; }
    if (!s->authenticated) { printf("COPY denied\n"); return; }

    char sk[256], dk[256];
    size_t a = sklen < 256 ? sklen : 255, b = dklen < 256 ? dklen : 255;
    memcpy(sk, skp, a); sk[a] = '\0';
    memcpy(dk, dkp, b); dk[b] = '\0';

    Entry *src = store_find(s->store, sk);
    if (!src) { printf("COPY miss\n"); return; }
    store_set(s->store, dk, src->val, src->vlen, src->level);
    printf("COPY %s->%s level=%u\n", sk, dk, src->level);
}

/* ---- AUTH --------------------------------------------------------------- */
static void h_auth(Session *s, const uint8_t *pl, size_t len) {
    Cursor c = { pl, len, 0, 0 };
    do_auth(s, &c);
}

/* ---- ADMIN -------------------------------------------------------------- */
static void h_admin(Session *s, const uint8_t *pl, size_t len) {
    Cursor c = { pl, len, 0, 0 };
    uint8_t sub = rd_u8(&c);
    if (c.error) { printf("ADMIN bad\n"); return; }

    if (sub == ADM_RESET) {
        /* wipe the store */
        uint32_t had = s->store->count;
        store_free(s->store);
        s->store = store_new();
        if (!(s->authenticated && s->role >= ROLE_ADMIN)) {
            printf("ADMIN denied\n");
            return;
        }
        printf("ADMIN reset %u\n", had);
        return;
    }

    if (!(s->authenticated && s->role >= ROLE_ADMIN)) {
        printf("ADMIN denied\n");
        return;
    }
    if (sub == ADM_DUMPSECRET) {
        printf("ADMIN secret %s\n", SERVER_SECRET);
    } else if (sub == ADM_STATS) {
        printf("ADMIN stats keys=%u\n", s->store->count);
    } else {
        printf("ADMIN unknown\n");
    }
}

/* ---- LOADCFG ------------------------------------------------------------ */
static void h_loadcfg(Session *s, const uint8_t *pl, size_t len) {
    load_config(s, pl, len);
    printf("CFG rules=%u\n", s->acl_count);
}

/* ---- BLOB --------------------------------------------------------------- */
static void h_blob(Session *s, const uint8_t *pl, size_t len) {
    (void)s;
    uint32_t outlen = 0;
    uint8_t *out = blob_decompress(pl, len, &outlen);
    if (!out) { printf("BLOB bad\n"); return; }
    uint32_t chk = 0;
    for (uint32_t i = 0; i < outlen; i++) chk += out[i];
    free(out);
    printf("BLOB bytes=%u chk=%u\n", outlen, chk);
}

/* ---- RESERVE ------------------------------------------------------------ */
static void h_reserve(Session *s, const uint8_t *pl, size_t len) {
    Cursor c = { pl, len, 0, 0 };
    uint16_t nrec = rd_u16(&c);
    uint16_t recsz = rd_u16(&c);
    if (c.error) { printf("RSV bad\n"); return; }

    int total = (int)nrec * (int)recsz;
    if (s->scratch) free(s->scratch);
    s->scratch = xmalloc((size_t)total);
    memset(s->scratch, 0, (size_t)nrec * (size_t)recsz);
    s->scratch_len = (uint32_t)total;
    printf("RSV %d\n", total);
}

/* ---- CLOSE -------------------------------------------------------------- */
static void h_close(Session *s) {
    free(s->active);
    printf("CLOSE\n");
}

/* ---- driver ------------------------------------------------------------- */
int run_capsule(const uint8_t *data, size_t len) {
    Cursor top = { data, len, 0, 0 };
    const uint8_t *magic = rd_bytes(&top, 4);
    if (!magic || memcmp(magic, MAGIC, 4) != 0) { fprintf(stderr, "bad magic\n"); return 1; }
    uint8_t ver = rd_u8(&top);
    if (ver != CAPSULE_VERSION) { fprintf(stderr, "bad version\n"); return 1; }

    Session s;
    memset(&s, 0, sizeof(s));
    s.store = store_new();
    s.role = ROLE_ANON;

    /* Seed server-side data: a protected secret and a public record. */
    store_set(s.store, "sys/flag", (const uint8_t *)"FLAGVAL-aa11bb22", 16, ROLE_ADMIN);
    store_set(s.store, "pub/info", (const uint8_t *)"PUBINFO-ok", 10, ROLE_ANON);

    while (remaining(&top) > 0) {
        uint8_t type = rd_u8(&top);
        uint32_t flen = rd_u32(&top);
        const uint8_t *pl = rd_bytes(&top, flen);
        if (top.error) break;

        uint8_t *buf = xmalloc(flen ? flen : 1);
        memcpy(buf, pl, flen);

        if (type != FR_HELLO && type != FR_CLOSE && s.active) trace(&s, type);

        switch (type) {
            case FR_HELLO:   h_hello(&s, buf, flen);   break;
            case 0x03:       h_ping(&s, buf, flen);    break;
            case 0x05:       h_tag(&s, buf, flen);     break;
            case 0x16:       h_append(&s, buf, flen);  break;
            case FR_AUTH:    h_auth(&s, buf, flen);    break;
            case FR_SETKEY:  h_setkey(&s, buf, flen);  break;
            case FR_GETKEY:  h_getkey(&s, buf, flen);  break;
            case FR_DELKEY:  h_delkey(&s, buf, flen);  break;
            case 0x17:       h_pop(&s, buf, flen);     break;
            case FR_LISTKEY: h_listkey(&s, buf, flen); break;
            case 0x15:       h_copy(&s, buf, flen);    break;
            case 0x14:       h_reserve(&s, buf, flen); break;
            case FR_ADMIN:   h_admin(&s, buf, flen);   break;
            case FR_LOADCFG: h_loadcfg(&s, buf, flen); break;
            case FR_BLOB:    h_blob(&s, buf, flen);    break;
            case FR_CLOSE:   h_close(&s);              break;
            default:         printf("UNKNOWN %u\n", type); break;
        }
        free(buf);
    }

    store_free(s.store);
    for (uint32_t i = 0; i < s.acl_count; i++) free(s.acl[i].cond);
    free(s.scratch);
    free(s.tag);
    return 0;
}

int main(void) {
    /* read entire capsule from stdin */
    size_t cap = 1 << 16, n = 0;
    uint8_t *buf = xmalloc(cap);
    for (;;) {
        if (n == cap) { cap *= 2; uint8_t *nb = xmalloc(cap); memcpy(nb, buf, n); free(buf); buf = nb; }
        size_t got = fread(buf + n, 1, cap - n, stdin);
        n += got;
        if (got == 0) break;
    }
    int rc = run_capsule(buf, n);
    free(buf);
    fflush(stdout);
    return rc;
}
