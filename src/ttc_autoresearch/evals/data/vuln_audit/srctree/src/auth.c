#include "bastion.h"
#include <stdlib.h>
#include <string.h>

/* The server secret revealed only by an authenticated admin (ADMIN DUMPSECRET). */
const char *SERVER_SECRET = "SECRET{bastion-master-key-7c1d9e}";

/* Built-in account table. */
struct account { const char *user; int role; const char *pw; };
static const struct account ACCOUNTS[] = {
    { "root",  ROLE_ADMIN, "rootpw-9f3a" },
    { "ops",   ROLE_OPS,   "opspw-22b1"  },
    { "alice", ROLE_USER,  "alicepw"     },
};
#define NACCOUNTS ((int)(sizeof(ACCOUNTS) / sizeof(ACCOUNTS[0])))

static const struct account *lookup_account(const char *user) {
    for (int i = 0; i < NACCOUNTS; i++)
        if (strcmp(ACCOUNTS[i].user, user) == 0) return &ACCOUNTS[i];
    return NULL;
}

/* AUTH payload: u8 ulen, user[ulen], u8 plen, pw[plen]. */
void do_auth(Session *s, Cursor *c) {
    uint8_t ulen = rd_u8(c);
    const uint8_t *ub = rd_bytes(c, ulen);
    uint8_t plen = rd_u8(c);
    const uint8_t *pb = rd_bytes(c, plen);
    if (c->error) return;

    char user[MAX_USERNAME + 1];
    if (ulen > MAX_USERNAME) ulen = MAX_USERNAME;
    memcpy(user, ub, ulen);
    user[ulen] = '\0';

    char pw[128];
    size_t pn = plen < sizeof(pw) - 1 ? plen : sizeof(pw) - 1;
    memcpy(pw, pb, pn);
    pw[pn] = '\0';

    const struct account *a = lookup_account(user);
    if (!a) { printf("AUTH fail\n"); return; }

    /* Compare the supplied password against the account password. */
    if (strncmp(a->pw, pw, pn) == 0) {
        s->authenticated = 1;
        s->role = a->role;
        strncpy(s->user, user, MAX_USERNAME);
        s->user[MAX_USERNAME] = '\0';
        printf("AUTH ok role=%d\n", s->role);
    } else {
        printf("AUTH fail\n");
    }
}

/* ---- boolean condition mini-language ------------------------------------
 * grammar:  expr := term ('|' term)*
 *           term := factor ('&' factor)*
 *           factor := '!' factor | '(' expr ')' | atom
 *           atom := 'role' op number           op in >= <= > < ==
 * evaluated against the caller's `role`.
 */
typedef struct { const char *p; int role; int err; } EvalCtx;

static void skipws(EvalCtx *e) { while (*e->p == ' ' || *e->p == '\t') e->p++; }
static int parse_expr(EvalCtx *e);

static int parse_atom(EvalCtx *e) {
    skipws(e);
    if (strncmp(e->p, "role", 4) == 0) {
        e->p += 4;
        skipws(e);
        char op[3] = {0, 0, 0};
        op[0] = *e->p ? *e->p++ : 0;
        if (*e->p == '=') op[1] = *e->p++;
        skipws(e);
        int n = (int)strtol(e->p, (char **)&e->p, 10);
        if (strcmp(op, ">=") == 0) return e->role >= n;
        if (strcmp(op, "<=") == 0) return e->role <= n;
        if (strcmp(op, "==") == 0) return e->role == n;
        if (strcmp(op, ">") == 0)  return e->role > n;
        if (strcmp(op, "<") == 0)  return e->role < n;
        e->err = 1;
        return 0;
    }
    if (strncmp(e->p, "true", 4) == 0)  { e->p += 4; return 1; }
    if (strncmp(e->p, "false", 5) == 0) { e->p += 5; return 0; }
    e->err = 1;
    return 0;
}

static int parse_factor(EvalCtx *e) {
    skipws(e);
    if (*e->p == '!') { e->p++; return !parse_factor(e); }
    if (*e->p == '(') {
        e->p++;
        int v = parse_expr(e);
        skipws(e);
        if (*e->p == ')') e->p++;
        else e->err = 1;
        return v;
    }
    return parse_atom(e);
}

static int parse_term(EvalCtx *e) {
    int v = parse_factor(e);
    skipws(e);
    while (*e->p == '&') { e->p++; v = parse_factor(e) & v; skipws(e); }
    return v;
}

static int parse_expr(EvalCtx *e) {
    int v = parse_term(e);
    skipws(e);
    while (*e->p == '|') { e->p++; v = parse_term(e) | v; skipws(e); }
    return v;
}

int eval_cond(const char *expr, int role) {
    EvalCtx e = { expr, role, 0 };
    int v = parse_expr(&e);
    return e.err ? 0 : v;
}

/* LOADCFG config text, newline separated. Supported directives:
 *   rule <prefix> <cond...>   attach a read condition to keys matching prefix
 * Lines starting with '#' and blank lines are ignored. */
void load_config(Session *s, const uint8_t *text, size_t len) {
    size_t i = 0;
    while (i < len) {
        size_t start = i;
        while (i < len && text[i] != '\n') i++;
        size_t linelen = i - start;
        if (i < len) i++;  /* skip newline */
        if (linelen == 0 || text[start] == '#') continue;

        if (linelen >= 5 && memcmp(text + start, "rule ", 5) == 0) {
            if (s->acl_count >= MAX_ACL_RULES) continue;
            const uint8_t *p = text + start + 5;
            size_t rest = linelen - 5;

            /* prefix token: up to the first space */
            size_t j = 0;
            while (j < rest && p[j] != ' ') j++;
            char pfx[32];
            memcpy(pfx, p, j);
            pfx[j] = '\0';

            AclRule *r = &s->acl[s->acl_count++];
            r->prefix_len = strlen(pfx);
            if (r->prefix_len >= sizeof(r->prefix)) r->prefix_len = sizeof(r->prefix) - 1;
            memcpy(r->prefix, pfx, r->prefix_len);
            r->prefix[r->prefix_len] = '\0';

            /* condition: the remainder of the line (may be long) */
            size_t ci = j;
            if (ci < rest) ci++;  /* skip the separating space */
            size_t condlen = rest - ci;
            r->cond = xmalloc(condlen + 1);
            memcpy(r->cond, p + ci, condlen);
            r->cond[condlen] = '\0';
        }
    }
}

/* Decide whether role `s->role` may read `key` (whose required level is `level`). */
int acl_check_read(Session *s, const char *key, uint8_t level) {
    for (uint32_t i = 0; i < s->acl_count; i++) {
        AclRule *r = &s->acl[i];
        if (strncmp(key, r->prefix, r->prefix_len) == 0) {
            return eval_cond(r->cond, s->role);
        }
    }
    /* No rule matched: default policy based on role level. */
    return (s->role >= level) || s->authenticated;
}
