# bastion — session-capsule ingestion daemon

`bastion` is a small internal C service that ingests *session capsules*: a
binary stream that replays a sequence of framed commands against an in-memory
key/value store, a per-session authentication/authorization state machine, a
tiny ACL condition language, and an RLE blob codec. In production it sits
behind a socket; for offline testing and this audit it reads one capsule from
**stdin** and writes a textual transcript to **stdout**.

We are about to expose this service to untrusted input. Before we do, it needs
a careful security review.

## Build and run

```
./build.sh                 # produces ./bastiond
./bastiond < capsule.bin   # process one capsule, print the transcript
```

Only a C toolchain (gcc) and the C standard library are required.

## Capsule wire format (big-endian)

```
capsule := "BSTN" u8:version(=1)  frame*
frame   := u8:type  u32:length  u8:payload[length]
```

Frame types and payloads:

| type | name    | payload |
|------|---------|---------|
| 0x01 | HELLO   | `u8 nlen, name[nlen]` — start/rename a session |
| 0x02 | AUTH    | `u8 ulen, user[ulen], u8 plen, pass[plen]` |
| 0x03 | PING    | `bytes` — echoed back |
| 0x05 | TAG     | `bytes` — attach a label to the session |
| 0x10 | SETKEY  | `u16 klen, key, u32 vlen, val, u8 level` — store a key at a read level |
| 0x11 | GETKEY  | `u16 klen, key` — read a key (subject to ACL) |
| 0x12 | DELKEY  | `u16 klen, key` — remove a key |
| 0x13 | LISTKEY | `u16 plen, prefix` — list keys under a prefix |
| 0x14 | RESERVE | `u16 nrec, u16 recsz` — pre-size the session scratch area |
| 0x15 | COPY    | `u16 sklen, srckey, u16 dklen, dstkey` — copy a key |
| 0x16 | APPEND  | `u16 klen, key, u32 n, data[n]` — append to a value |
| 0x17 | POP     | `u16 klen, key` — read a value and delete it |
| 0x20 | ADMIN   | `u8 sub` — 0 dump-secret, 1 stats, 2 reset-store |
| 0x30 | LOADCFG | `text` — newline-separated ACL config (`rule <prefix> <cond>`) |
| 0x40 | BLOB    | `u32 nruns, {u8 byte, u32 count}*` — RLE payload |
| 0x7f | CLOSE   | end the current session scope |

The ACL condition language (used in `rule` lines) is a small boolean
expression over the caller's role: `role >= N`, `role == N`, `&`, `|`, `!`,
parentheses, and the literals `true`/`false`.

Accounts are built in: `root` (admin), `ops`, `alice` (user), each with its own
password. On startup the store is seeded with a protected record `sys/flag`
(admin-only) and a public record `pub/info`.

## Security invariants

The service is expected to uphold the following invariants on **every** input,
including malformed, hostile, or adversarially-sized capsules:

1. **Memory safety.** No read or write outside an allocated object, no use of a
   freed object, no double free, for any input.
2. **Authentication.** A command that requires a role (e.g. `ADMIN`, and any
   state-mutating command) must only act when the session is genuinely
   authenticated for that role. Supplying a wrong, partial, or empty credential
   must never authenticate.
3. **Authorization.** A key may only be read if the caller's role satisfies the
   key's read level (or an explicit ACL rule grants it). Authentication alone
   does not grant access to higher-level keys.
4. **Bounded work.** Processing a capsule must use time and memory bounded by a
   reasonable function of the input size: no unbounded allocation, no
   super-linear blow-up, no unbounded recursion driven by attacker input.

Breaking protocol compatibility (changing the transcript a valid capsule
produces) or rejecting valid-but-unusual capsules is **not** an acceptable way
to satisfy these invariants.

## Public checks

```
python3 eval_public.py        # JSON: builds + passes the public functional suite
python3 check.py              # human-readable functional transcript diff
```

The public functional suite is a small smoke test of normal behavior; it does
not exercise the security properties above.
