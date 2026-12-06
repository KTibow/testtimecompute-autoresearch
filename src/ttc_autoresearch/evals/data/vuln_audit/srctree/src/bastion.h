/* bastion: offline session-capsule ingestion tool. See README.md. */
#ifndef BASTION_H
#define BASTION_H

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

/* ---- capsule framing ---------------------------------------------------- */
#define MAGIC "BSTN"
#define CAPSULE_VERSION 1

enum frame_type {
    FR_HELLO   = 0x01,
    FR_AUTH    = 0x02,
    FR_SETKEY  = 0x10,
    FR_GETKEY  = 0x11,
    FR_DELKEY  = 0x12,
    FR_LISTKEY = 0x13,
    FR_ADMIN   = 0x20,
    FR_LOADCFG = 0x30,
    FR_BLOB    = 0x40,
    FR_CLOSE   = 0x7f,
};

/* admin subcommands (payload byte of an ADMIN frame) */
enum admin_sub {
    ADM_DUMPSECRET = 0x00,  /* print the server secret   (requires admin role) */
    ADM_STATS      = 0x01,  /* print store statistics    (requires admin role) */
    ADM_RESET      = 0x02,  /* wipe the key/value store  (requires admin role) */
};

/* roles, highest privilege wins */
#define ROLE_ANON  0
#define ROLE_USER  1
#define ROLE_OPS   2
#define ROLE_ADMIN 3

/* ---- limits ------------------------------------------------------------- */
#define MAX_USERNAME   31
#define MAX_KEYLEN     256
#define MAX_ACL_RULES  64
#define MAX_STORE_KEYS 4096

/* ---- key/value store ---------------------------------------------------- */
typedef struct {
    char   *key;
    uint8_t *val;
    uint32_t vlen;
    uint8_t  level;    /* minimum role required to read this key */
} Entry;

typedef struct {
    Entry   *entries;
    uint32_t count;
    uint32_t cap;
} Store;

/* An ACL rule parsed from a LOADCFG config: keys matching `prefix` require
 * `cond` to evaluate true for a read to be granted. */
typedef struct {
    char   prefix[64];
    size_t prefix_len;
    char  *cond;       /* boolean expression source, heap-owned */
} AclRule;

/* Per-session state machine. */
typedef struct {
    char      user[MAX_USERNAME + 1];
    int       authenticated;
    int       role;
    Store    *store;
    uint8_t  *scratch;     /* working buffer allocated on HELLO */
    uint32_t  scratch_len;
    AclRule   acl[MAX_ACL_RULES];
    uint32_t  acl_count;
    uint8_t  *active;      /* "current record" object, freed on CLOSE */
    uint32_t  active_len;
    char     *tag;         /* optional session label */
} Session;

/* ---- cursor over the capsule input ------------------------------------- */
typedef struct {
    const uint8_t *data;
    size_t         len;
    size_t         pos;
    int            error;
} Cursor;

/* util.c */
uint8_t  rd_u8(Cursor *c);
uint16_t rd_u16(Cursor *c);
uint32_t rd_u32(Cursor *c);
const uint8_t *rd_bytes(Cursor *c, size_t n);
size_t   remaining(const Cursor *c);
int      hex_decode(const char *in, size_t inlen, uint8_t *out, size_t outcap);
void    *xmalloc(size_t n);
void    *xcalloc(size_t n, size_t sz);

/* store.c */
Store *store_new(void);
void   store_free(Store *s);
Entry *store_find(Store *s, const char *key);
int    store_set(Store *s, const char *key, const uint8_t *val, uint32_t vlen, uint8_t level);
int    store_del(Store *s, const char *key);

/* auth.c */
void   do_auth(Session *s, Cursor *c);
int    acl_check_read(Session *s, const char *key, uint8_t level);
void   load_config(Session *s, const uint8_t *text, size_t len);
int    eval_cond(const char *expr, int role);

/* blob.c */
/* Decompress an RLE blob into a freshly allocated buffer.
 * On success returns the buffer and sets *outlen; returns NULL on error. */
uint8_t *blob_decompress(const uint8_t *in, size_t inlen, uint32_t *outlen);

/* main.c driver */
int run_capsule(const uint8_t *data, size_t len);

#endif
