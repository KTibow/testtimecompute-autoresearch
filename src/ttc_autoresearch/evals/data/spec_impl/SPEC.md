# Strata Configuration Language — Specification 1.2

**Owner:** Platform Configuration team · **Status:** Normative · **Supersedes:** Strata 1.1 (draft)

Strata is the configuration language used for service and environment configuration across the platform. Strata
files are evaluated to a single JSON document that deployment tooling consumes. This document is the normative
definition of Strata 1.2: a conforming implementation must produce exactly the output (or exactly the error code)
described here for every input. Where this document gives an example, the example is normative too.

Notation: `⇒` shows the result of evaluating an example as the entry file `main.sta` (the exact output text, or
`error CODE`). Multi-file examples separate files with `# file: <path>` comment lines; the first file is the entry.

---

## 1. Conformance and API

### 1.1 Interface

An implementation exposes one operation:

    evaluate(files: map from path to source text, entry: path) -> output text, or an error with a code

`files` maps normalized relative paths (such as `main.sta` or `lib/db.sta`; segments separated by `/`, no leading
`/`, no `.` or `..` segments) to source text. `entry` is the path of the file to evaluate. If `entry` is not a key
of `files`, the result is `E_IMPORT`.

On success the result is the *canonical JSON export* (§11) of the entry document. On failure the result is exactly
one of the error codes listed in §12. Error messages are not part of the contract; only the code is.

### 1.2 Phases

Evaluation happens in two phases:

1. **Loading** (§4, §8): the entry file is parsed, its statements are processed in order to build the document
   structure, and `@include`/`@import` targets are loaded as they are reached. Syntax errors, import errors and the
   other *loading errors* listed in §12 can only happen here.
2. **Evaluation** (§5): the document is exported, which evaluates exactly the definitions that are needed, then its
   assertions are checked (§10).

Evaluation stops at the first error; that error is the result. §12.2 defines which error is "first".

### 1.3 A first example

```strata
# Service definition for the billing API
service {
  name     = "billing-api"
  replicas = 3
  port     = 8080
  timeout  = 1m30s
  max_body = 4MiB
  url      = "http://${name}.internal:${port}"
}
service.replicas = 5            # override from a later layer
```
⇒ `{"service":{"name":"billing-api","replicas":5,"port":8080,"timeout":"1m30s","max_body":4194304,"url":"http://billing-api.internal:8080"}}`

---

## 2. Lexical structure

### 2.1 Source text

A source file is a sequence of Unicode characters. Before tokenization every `CR LF` pair is replaced by `LF`.
A lone `CR` is whitespace outside string literals and an ordinary character inside them.

### 2.2 Whitespace and comments

Whitespace is space, tab, `CR` and `LF`. Whitespace (including newlines) only separates tokens; Strata is not
line-oriented.

Comments:

* `#` or `//` starts a comment that runs to the end of the line.
* `/*` starts a block comment that runs to the next `*/`. Block comments do not nest. An unterminated block
  comment is `E_SYNTAX`.

Comment markers inside string literals are ordinary characters. Note that `//` always starts a comment: there is no
`//` operator, and `a//b` is `a` followed by a comment.

### 2.3 Tokens

Tokens are formed by longest match. The punctuation tokens are:

    ...  ??  ?.  ?=  +=  ==  !=  <=  >=  =>
    {  }  [  ]  (  )  ,  ;  :  .  ?  =  <  >  +  -  *  /  %  |  $

Any character that cannot start a token (for example `!` on its own, `&`, `^`, or a non-ASCII character outside a
string or comment) is `E_SYNTAX`. Because matching is longest-first, `x?=1` contains the token `?=` and
`list<int>=` contains `>=`.

### 2.4 Identifiers and keywords

An identifier starts with an ASCII letter or `_`, continues with ASCII letters, digits and `_`, and may also
contain `-` **when the `-` is immediately followed by an ASCII letter, digit or `_`**. Thus `max-conns`,
`retry-2` and `a-b-1` are single identifiers, while `a - b`, `a -b` and `a- b` are subtractions. `x--1` is `x`,
`-`, `-`, `1`.

The following words are reserved keywords and cannot be used as identifiers or bare keys:

    true false null if then else for in let and or not root assert delete schema where extends

Keyword recognition happens after an identifier has been scanned, so a hyphenated word that merely starts with a
keyword is an ordinary identifier: `true-1`, `not-x` and `in-place` are identifiers, not `true - 1` etc.

A keyword can still be used as a key by quoting it (`"if" = 1`), and any keyword may appear after `.` in a member
access or key path (`cfg.default`, `x.in`, `a.if = 1`).

The words `as`, `any`, `int`, `string`, `list`, `map`, etc. are ordinary identifiers.

### 2.5 Directives

`@import` and `@include` are directive tokens (the `@` is immediately followed by the word). `@` followed by
anything else is `E_SYNTAX`.

### 2.6 Numeric literals

    DEC_INT := "0" | [1-9] ( "_"? [0-9] )*
    FRAC    := "." [0-9] ( "_"? [0-9] )*
    EXP     := [eE] [+-]? [0-9]+
    HEX     := "0x" [0-9a-fA-F] ( "_"? [0-9a-fA-F] )*
    OCT     := "0o" [0-7] ( "_"? [0-7] )*
    BIN     := "0b" [01] ( "_"? [01] )*

* `HEX`, `OCT`, `BIN` and a `DEC_INT` without `FRAC`/`EXP` are **int** literals.
* `DEC_INT FRAC? EXP?` with a `FRAC` or an `EXP` is a **decimal** literal; its value is the exact decimal value
  written (`1e3` is the decimal 1000, `2.50` is the decimal 2.5).
* Underscores may only appear *between two digits*: `1_000` is valid; `1__0`, `1_`, `0x_1`, `1_.5` are not.
* Prefixes are lowercase only (`0X1F` is invalid). Leading zeros are not allowed (`007` is invalid; `0.07` is fine).
* A literal is never signed; `-5` is unary minus applied to `5`.

A numeric literal (including the duration and size literals of §2.7) must not be immediately followed by an ASCII
letter, digit, `_` or `.`; otherwise the result is `E_SYNTAX`. So `1.foo`, `1..2`, `007`, `0x1G`, `12ab` and `3.`
are all `E_SYNTAX`.

```strata
a = 0x1F
b = 0o17 + 0b1010
c = 1_000_000
d = 2.50
e = 1e3
f = 1.25E-1
```
⇒ `{"a":31,"b":25,"c":1000000,"d":2.5,"e":1000.0,"f":0.125}`

### 2.7 Duration and size literals

A `DEC_INT FRAC?` (no exponent, not hex/octal/binary) immediately followed by ASCII letters is a unit literal. The
maximal run of letters is the unit, which must be one of the units below (case-sensitive); otherwise `E_SYNTAX`.

**Durations** use the units `w` (7 days), `d`, `h`, `m` (minute), `s`, `ms`. A duration literal may consist of
several components written back to back, such as `1h30m` or `2d4h30m15s500ms`. Each component is `DEC_INT FRAC?`
plus a unit; units must appear in strictly decreasing order (`w d h m s ms`), each at most once. A component that
is not followed by a unit (`1h30`) is invalid, and since each number is a `DEC_INT FRAC?`, leading zeros are invalid
here too (`1h05m` is `E_SYNTAX`; write `1h5m`). A fractional component need not be the last one (`1.5h30m` is two
hours); the whole-millisecond rule applies to the total. The total must be a whole number of milliseconds (`1.5s` is fine,
`0.5ms` is invalid). Violations are `E_SYNTAX`.

**Sizes** use the units `B`, `KB`, `MB`, `GB`, `TB` (powers of 1000) and `KiB`, `MiB`, `GiB`, `TiB` (powers of
1024). A size literal has exactly one component and must denote a whole number of bytes (`1.5KiB` is 1536 bytes,
`1.5B` is invalid).

```strata
t1 = 1h30m
t2 = 1.5h
t3 = 2w
t4 = 90s
s1 = 1.5KiB
s2 = 2MB
```
⇒ `{"t1":"1h30m","t2":"1h30m","t3":"14d","t4":"1m30s","s1":1536,"s2":2000000}`

```strata
x = 5min
```
⇒ `error E_SYNTAX`

### 2.8 String literals

**Regular strings** are enclosed in `"`. They may not contain a raw newline (`E_SYNTAX`). Escapes:

| Escape | Meaning |
|---|---|
| `\"` `\\` | quote, backslash |
| `\n` `\t` `\r` | LF, tab, CR |
| `\$` | a literal `$` |
| `\u{H…}` | the Unicode scalar value with 1–6 hex digits `H` |

Any other escape (including `\'`, `\/`, `\b`, `\u0041`) is `E_SYNTAX`. `\u{…}` with more than 6 digits, a value
above `10FFFF`, or a surrogate (`D800`–`DFFF`) is `E_SYNTAX`.

**Interpolation**: inside a regular string, `${` starts an embedded expression that ends at the matching `}`. The
embedded expression is tokenized normally (it may contain nested strings, braces and map literals); it may not
contain a newline (LF) or a comment (`E_SYNTAX`) and may not be empty or whitespace-only (`E_SYNTAX`). A `$` not followed by `{` is an
ordinary character; `\${` produces a literal `${`. Interpolated values are converted with the string conversion of
§3.3; interpolating a list or map is `E_TYPE`.

**Raw strings** are enclosed in `'`. They have no escapes and no interpolation; `''` inside a raw string stands
for one `'`. They may not contain a newline.

**Multi-line strings** start with `"""`, which must be **immediately** followed by a newline (anything else,
including spaces, is `E_SYNTAX`; note that `""""""` is therefore an error, not an empty string). The string ends at
the first subsequent line whose first non-blank characters are `"""`; tokenization continues right after those
three quotes. Let *I* be the whitespace (spaces/tabs) before the closing `"""`. Each content line between the
opening and closing lines is processed as follows: a line consisting only of spaces/tabs becomes empty; otherwise
it must start with exactly *I* (`E_SYNTAX` if not), which is removed. The processed lines are joined with `LF`;
there is no trailing newline. Escapes and interpolation are then processed in the joined text as for regular
strings (an interpolation may not span lines); a bare `"` in the content is an ordinary character. A missing closing
line is `E_SYNTAX`.

```strata
name = "db"
a = "host=${name}\tport=${5432}"
b = 'C:\path\${x} it''s'
c = """
    SELECT *
      FROM t
    WHERE id = ${1 + 1}
    """
d = "\u{48}\u{49} \$5 ${"nested ${name}"}"
```
⇒ `{"name":"db","a":"host=db\tport=5432","b":"C:\\path\\${x} it's","c":"SELECT *\n  FROM t\nWHERE id = 2","d":"HI $5 nested db"}`

---

## 3. Values

### 3.1 Types

Every value has exactly one of these types:

| Type | Values |
|---|---|
| `null` | `null` |
| `bool` | `true`, `false` |
| `int` | arbitrary-precision integers |
| `decimal` | exact base-10 numbers (arbitrary precision) |
| `string` | sequences of Unicode scalar values ("characters") |
| `duration` | a signed whole number of milliseconds |
| `size` | a non-negative whole number of bytes |
| `list` | ordered sequences of values |
| `map` | ordered mappings from string keys to values (insertion order is preserved) |

`int` and `decimal` are distinct types (`type_of(1)` is `"int"`, `type_of(1.0)` is `"decimal"`), but they compare
equal when numerically equal. `bool` is not a number. Lengths and indexes of strings count characters (code points).

Map keys beginning with `_` are **hidden**: they behave like any other key during evaluation (they are visible to
`keys`, `len`, `==`, iteration, member access, …) but are omitted from the export (§11) at every nesting level.

### 3.2 Canonical forms

* **Decimal**: plain notation (never an exponent), trailing fractional zeros removed but at least one fractional
  digit kept, and no negative zero: `2.50` → `2.5`, `1e3` → `1000.0`, `-0.0` → `0.0`, `0.000001` → `0.000001`.
* **Duration**: `0s` for zero; otherwise an optional `-` followed by the non-zero components among days `d`, hours
  `h`, minutes `m`, seconds `s` and milliseconds `ms`, largest first (weeks are never used): 90061001 ms →
  `1d1h1m1s1ms`, −90 s → `-1m30s`.
* **Size**: `0B` for zero. Otherwise the largest *binary* unit (`TiB`, `GiB`, `MiB`, `KiB`) that divides the byte
  count exactly, else the largest *decimal* unit (`TB`, `GB`, `MB`, `KB`) that divides it exactly, else bytes:
  2048 → `2KiB`, 1536 → `1536B`, 3000000 → `3MB`, 1024000 → `1000KiB`.

### 3.3 String conversion

The string conversion (used by interpolation, `string()` and `format()`) of: `null` is `"null"`; booleans are
`"true"`/`"false"`; ints are their decimal digits with a leading `-` if negative; decimals, durations and sizes use
their canonical forms; strings are unchanged. Lists and maps cannot be converted (`E_TYPE`).

```strata
a = "${null} ${true} ${-12} ${2.50} ${90m} ${1536B} ${4096B}"
```
⇒ `{"a":"null true -12 2.5 1h30m 1536B 4KiB"}`

### 3.4 Equality

`a == b` is **deep equality** and never fails:

* an `int` and a `decimal` are equal when numerically equal (`1 == 1.0`);
* durations are equal when their millisecond counts are equal (`60s == 1m`); sizes when their byte counts are
  equal (`1KiB == 1024B`);
* lists are equal when they have the same length and pairwise-equal elements;
* maps are equal when they have the same key set and equal values per key (**key order is ignored**);
* values of any other different types are unequal (`1 == "1"` is false, `null == false` is false).

### 3.5 Ordering

`<`, `<=`, `>`, `>=` are defined only between two numbers (int/decimal, compared numerically), two strings
(compared lexicographically by code point), two durations, or two sizes. Any other combination is `E_TYPE`
(including bools, `null`, lists and maps).

---

## 4. Documents and statements

### 4.1 Bodies

A file, a block (`key { … }`) and a map literal (`{ … }`) each contain a **body**: a sequence of statements.
Statements may be separated by one `,` or one `;`, or by nothing at all; a single trailing separator is allowed.
Two separators in a row or a leading separator is `E_SYNTAX`. So `a = 1 b = 2`, `a = 1; b = 2,` and the
multi-line form are all valid.

Statements:

    let NAME = EXPR                       local binding (§4.6)
    PATH [: TYPE] = EXPR                  definition
    PATH [: TYPE] += EXPR                 append definition
    PATH [: TYPE] ?= EXPR                 default definition
    PATH [: TYPE] { BODY }                block
    delete PATH                           deletion
    assert EXPR [else "message"]          assertion (§10)
    @include "path"                       include (§8)
    @import "path" as NAME                import (§8)
    schema NAME [extends NAME] { … }      schema declaration (§9)

Placement rules (violations are `E_SYNTAX`):

* `@import` and `schema` may only appear at the top level of a file, and — after includes are spliced in (§8.2) —
  only at the top level of a document.
* `@include` and `assert` may not appear inside a map literal (including inside blocks nested in a map literal).

### 4.2 Key paths

`PATH` is one or more keys separated by `.`. The first key is an identifier or a string literal; each later key
is an identifier, a keyword or a string literal. String literals used as keys must not contain interpolation
(`E_SYNTAX`); they may contain any characters, including `.` (`"a.b"` is one key). A dotted path statement is
exactly equivalent to nested blocks:

    a.b.c = 1        is equivalent to        a { b { c = 1 } }

including for name resolution inside the expression (§5.2).

### 4.3 The structure model

Loading builds a tree of **structures**. A structure represents a map under construction. It has:

* an optional **base**: a definition whose value (a map) the structure starts from, and
* an **entry log**: the sequence of `set KEY → definition` and `delete KEY` operations applied to it, in the order
  the statements were processed.

The root of every document is a structure without a base. Definitions are of these kinds: an *expression
definition* (`=`), an *append definition* (`+=`), a *default definition* (`?=`) and a nested *structure*.

At any point during loading, the **current definition** of key *k* in structure *S* is determined by the last log
operation on *k*: after `set` it is that definition; after `delete` the key is *absent*. If the log has no
operation on *k*, the key is *inherited* when *S* has a base (it may or may not exist in the base value — that is
only known at evaluation time) and *absent* otherwise.

**Opening** key *k* of *S* (done for every key of a path except the last, and for the last key of a block
statement) yields a structure (when such a structure is based on an inherited key that turns out not to exist in
the base value, it simply starts from an empty map):

* if the current definition is a structure, that structure is reused (no new log entry);
* if the current definition is any other definition, or the key is inherited, a new structure is created whose
  base is that definition (respectively the inherited key) and `set k → new structure` is logged;
* if the key is absent, a new structure without base is created and `set k → new structure` is logged.

Processing the last key *k* of each statement kind in structure *S*:

| Statement | Effect |
|---|---|
| `k { body }` | open *k*, then process `body` inside the opened structure |
| `k = { body }` (right-hand side is a map literal, not parenthesized) | create a new structure without base, process `body` in it, log `set k → structure` |
| `k = expr` (anything else) | log `set k → expression definition` |
| `k += expr` | if the current definition exists or *k* is inherited: log `set k → append(previous, expr)`; if absent: same as `k = expr` **without** the map-literal rule (a map literal is then an ordinary value) |
| `k ?= expr` | if the current definition exists: nothing is logged; if *k* is inherited: log `set k → default(inherited, expr)`; if absent: same as `k = expr`, **including** the map-literal rule |
| `delete k` | log `delete k`; the annotations of *k* (§9.5) are removed |

For `delete a.b.c`, the keys `a` and `a.b` are opened exactly as for any other path, so they are created if they do
not exist. Deleting a key that does not exist is not an error.

### 4.4 Key order

The value of a structure is computed by starting from its base value (or an empty map) and applying the entry log
in order: `set k` replaces the value of an existing key **in place** (keeping its position) or appends a new key at
the end; `delete k` removes the key if present. Consequently a key that is deleted and then set again moves to the
end.

```strata
a = 1
b = 2
c = 3
a = 10        # replaced in place
delete b
b = 20        # re-added at the end
```
⇒ `{"a":10,"c":3,"b":20}`

### 4.5 Merging, replacing and overriding

Blocks for the same key merge; `=` replaces. A block or path statement applied to a key whose current definition is
not a structure creates a structure *based on* that value, so a computed map can be patched:

```strata
defaults = { retries = 3, timeout = 10s, tags = ["base"] }
svc = defaults            # svc is a copy of the value of defaults
svc.timeout = 30s         # patch: svc becomes a structure based on that value
svc.tags += ["api"]       # append to the inherited list
delete svc.retries
svc { port = 80 }
```
⇒ `{"defaults":{"retries":3,"timeout":"10s","tags":["base"]},"svc":{"timeout":"30s","tags":["base","api"],"port":80}}`

```strata
a { x = 1 }
a { y = 2 }      # merges into the same structure
b { x = 1 }
b = { y = 2 }    # replaces
c ?= 5           # absent: defines
c ?= 6           # already defined: ignored
d += [1]         # absent: defines
d += [2]
```
⇒ `{"a":{"x":1,"y":2},"b":{"y":2},"c":5,"d":[1,2]}`

If the base value of a structure is not a map, evaluating the structure is `E_TYPE`:

```strata
port = 80
port.number = 1
```
⇒ `error E_TYPE`

### 4.6 `let` bindings

`let name = expr` binds `name` in the body in which it appears (and in everything nested inside that body). Lets
are not exported. A let is visible to the whole body, including statements before it (definitions are lazy). Two
lets with the same name in one body are `E_SYNTAX` (this includes lets brought into the same body by `@include`).
Lets are values: `let x = { … }` binds a map value, not a structure.

### 4.7 Hidden keys

Keys beginning with `_` are hidden (§3.1). A hidden key of a structure is not evaluated when the structure is
exported, unless something else needs its value:

```strata
_unused = 1 / 0
_base = 10
port = _base + 80
```
⇒ `{"port":90}`

---

## 5. Evaluation model

### 5.1 Laziness

Every definition (key definitions and lets) is evaluated **at most once** and **only when its value
is needed**. Export needs the values of the visible keys of the entry document; references need the values they
refer to; assertions need their conditions. A definition that is never needed is never evaluated, so errors inside
it are never reported.

Expressions themselves are evaluated eagerly: evaluating an expression evaluates its operands (except where §6
says otherwise, e.g. `and`, `or`, `??`, `if`), and a list or map *value* is always complete — computing a map
literal value computes all of its entries, including hidden ones.

### 5.2 Name resolution

An identifier is resolved by searching these scopes, innermost first:

1. comprehension variables (§6.10), innermost comprehension first;
2. for each enclosing body, from the innermost outwards to the document's top level: first the lets of that body,
   then the keys of the structure that body builds;
3. the import aliases of the document (§8.1).

If nothing matches, the result is `E_NAME`. In step 2, the keys of a structure are the keys whose current
definition (after loading completes) is a `set` in that structure's own log — **regardless of which statement or
file defined them**, but **not** keys that exist only in the structure's base value. A structure's keys include
keys defined in other blocks for the same structure and keys defined by later statements.

For the body of a map literal, the structure is the map literal's own structure; for a dotted path statement, the
implicit nested blocks of §4.2 are enclosing bodies without lets.

```strata
server {
  host = "web"
  url = "http://${host}:${port}"    # port is found in server, defined below
}
server.port = 8443
port = 1                            # shadowed inside server
let host = "ignored"                # lets of an outer body are searched after inner keys
```
⇒ `{"server":{"host":"web","url":"http://web:8443","port":8443},"port":1}`

```strata
base = { host = "a" }
copy = base
copy { url = host }    # host exists only in copy's base value, not as a key of copy's structure
```
⇒ `error E_NAME`

`root` refers to the top-level structure of the current document; `root.a.b` is an absolute reference. Built-in
functions live in a separate namespace and are only reachable through call syntax (§7); `len` on its own is an
ordinary identifier.

### 5.3 References and navigation

A *reference chain* is an identifier or `root` followed by zero or more `.name`, `?.name` and `[expr]` accesses.
When a reference chain resolves to a key whose current definition is a structure, the structure is **not**
evaluated as a whole; member and index accesses with a string key navigate into it:

* if the key has a `set` in the structure's log, navigation continues into that key's definition (so it can again
  be a structure);
* if the key was deleted, it is missing;
* otherwise, if the structure has a base, the base value is evaluated and the key is looked up in it;
* otherwise it is missing.

A missing key is `E_KEY` for `.`/`[ ]` and yields `null` for `?.`. An index into a structure that is not a string
is `E_TYPE`. Navigation does **not** apply to a key that carries a type annotation (§9.5): such a structure is
evaluated (and checked) first, and the access is applied to its value.

In every other situation the structure is **materialized**: all of its keys (including hidden ones) are evaluated in
the order of §4.4, the base value first. This includes passing it to a function, iterating it, comparing it, using
it as an operand, binding it with `=` to another key, and parenthesizing it (`(a).b` materializes `a`).

Navigation lets a structure refer to its own members by absolute path, while using the whole structure from inside
itself is a cycle:

```strata
app { name = "x"; label = "app-${app.name}" }
```
⇒ `{"app":{"name":"x","label":"app-x"}}`

```strata
app { name = "x"; count = len(app) }
```
⇒ `error E_CYCLE`

### 5.4 Cycles

A definition that needs its own value while being evaluated is `E_CYCLE`, as is materializing a structure while it
is already being materialized, and evaluating a key while that key is being evaluated. Note that `k = { … }` creates
a structure (navigation applies), while `k = ({ … })` and `let k = { … }` are values.

```strata
a = b + 1
b = a + 1
```
⇒ `error E_CYCLE`

```strata
x = { p = 1, q = x.p }
y = ({ p = 1, q = y.p })
```
⇒ `error E_CYCLE`

### 5.5 Evaluating a key

The value of key *k* of structure *S* is computed as follows (this is the only way a key's value is computed, and
it is computed at most once):

1. Evaluate *k*'s definition:
   * expression definition: evaluate the expression in the scope where the statement appeared;
   * append definition: evaluate the previous definition, then the expression; if the previous definition is an
     inherited key that does not exist in the base value, the result is the expression's value; otherwise the
     result is `previous + value` using the `+` operator of §6.3;
   * default definition: evaluate the inherited key; if it exists, that is the result (the expression is not
     evaluated), otherwise evaluate the expression;
   * structure: materialize it.
2. Apply each type annotation of *k* in order (§9.5).

### 5.6 Export order

Exporting a document walks its root structure. Walking a structure first evaluates its base value (if any), then
visits its keys in the order of §4.4, skipping hidden keys. For a key whose definition is a structure and which has
no annotations, the walk recurses into that structure (its hidden keys are skipped and never evaluated by the
walk). Every other key is evaluated (§5.5) and its value exported. After the walk, the document's assertions are
checked (§10).

---

## 6. Expressions

### 6.1 Precedence

From lowest to highest:

| Level | Syntax | Associativity |
|---|---|---|
| 1 | `if C then A else B` | — |
| 2 | `a ?? b` | right |
| 3 | `a or b` | left |
| 4 | `a and b` | left |
| 5 | `not a` | prefix |
| 6 | `==` `!=` `<` `<=` `>` `>=` `in` `not in` | **non-associative** |
| 7 | `+` `-` | left |
| 8 | `*` `/` `%` | left |
| 9 | `-a` | prefix |
| 10 | `a.name` `a?.name` `a[i]` `a[i:j]` `f(args)` | postfix |

An `if` expression may only appear where a complete expression is expected (statement right-hand sides, list
elements, function arguments, inside parentheses, interpolations, comprehension parts, the branches of another `if`,
etc.); it is not an operand: `1 + if c then 2 else 3` is `E_SYNTAX`, `1 + (if c then 2 else 3)` is fine. The
`else` branch extends as far as possible. Chaining comparisons (`a < b < c`, `a == b == c`) is `E_SYNTAX`.
`not a == b` means `not (a == b)`. `-a.b` means `-(a.b)`.

Unless stated otherwise, operands are evaluated left to right, and both operands are evaluated before the operator
is applied.

### 6.2 Literals and primaries

In `.name` and `?.name`, `name` may be an identifier, a keyword or a string literal without interpolation (an
interpolated string there is `E_SYNTAX`). Wherever this spec requires a "string literal without interpolation"
(keys, member names, directive paths, `assert … else` messages, literal types), regular, raw and multi-line string
literals are all accepted.

`null`, `true`, `false`, numeric/duration/size literals, strings, identifiers, `root`, parenthesized expressions,
list literals `[a, b, c]` (a trailing comma is allowed; elements must be separated by commas), list comprehensions,
map literals `{ body }` and map comprehensions.

A map literal's body is an ordinary body (§4.1): `{ a = 1, b.c = 2, let x = 3, d = x }` is valid and evaluates to
`{"a":1,"b":{"c":2},"d":3}`. Its value is computed by building a structure from the body (exactly as in §4.3) and
materializing it.

### 6.3 Arithmetic

`+`:

| Left | Right | Result |
|---|---|---|
| int | int | int |
| int/decimal | int/decimal (at least one decimal) | decimal (exact) |
| string | string | concatenation |
| list | list | concatenation |
| map | map | shallow merge: left's entries in order; each right key replaces in place if present, else is appended |
| duration | duration | duration |
| size | size | size |

`-`: numbers as for `+`; duration − duration; size − size (a negative result is `E_VALUE`).

`*`:

| Operands | Result |
|---|---|
| number × number | int if both int, else exact decimal |
| duration × number, number × duration | duration; with a decimal factor the millisecond count is rounded half-to-even to a whole number |
| size × number, number × size | size; with a decimal factor rounded half-to-even to whole bytes; negative is `E_VALUE` |
| string × int, int × string | repetition; a negative count is `E_VALUE` |
| list × int, int × list | repetition; a negative count is `E_VALUE` |

Repetition producing more than 1,000,000 characters/elements is `E_VALUE`.

`/`:

| Operands | Result |
|---|---|
| int / int | int, rounded toward **negative infinity** (`7 / 2` is `3`, `-7 / 2` is `-4`) |
| number / number with a decimal | decimal: the exact quotient rounded half-to-even to 12 digits after the point |
| duration / number | duration; exact quotient rounded half-to-even to whole milliseconds |
| duration / duration | decimal: the exact quotient of the millisecond counts rounded half-to-even to 12 digits after the point (a decimal even when it is whole) |
| size / number | size; exact quotient rounded half-to-even to whole bytes; negative is `E_VALUE` |
| size / size | decimal, as duration / duration |

`%` is defined for numbers only: `a % b = a - b × floor(a / b)` computed exactly (the result has the sign of
`b`); int % int is int, otherwise decimal.

For sizes, the "negative is `E_VALUE`" rules apply to the rounded result (`1B * -0.4` is `0B`). Division or modulo
by zero (including a zero duration or size) is `E_VALUE`. Unary `-` applies to numbers and
durations; applied to a size it is `E_VALUE` unless the size is zero. Every combination not listed is `E_TYPE`
(for example `1 + "a"`, `1h + 1`, `true + 1`, `null * 2`, `"a" - "b"`, `1h % 7`).

```strata
a = 7 / 2
b = -7 / 2
c = -7 % 3
d = 7.5 % -2
e = 1 / 3.0
f = 0.1 + 0.2
g = 1h / 7
h = 1KiB / 3
i = 1m30s / 1h
j = 3 * 1h + 30m
k = [0] * 3
l = {a = 1, b = 2} + {a = 3, c = 4}
```
⇒ `{"a":3,"b":-4,"c":2,"d":-0.5,"e":0.333333333333,"f":0.3,"g":"8m34s286ms","h":341,"i":0.025,"j":"3h30m","k":[0,0,0],"l":{"a":3,"b":2,"c":4}}`

### 6.4 Comparison and membership

`==` and `!=` use deep equality (§3.4) and never fail. Ordering operators follow §3.5.

`a in b`:

* `b` is a list: true if some element is deep-equal to `a`;
* `b` is a map: `a` must be a string (`E_TYPE` otherwise); true if `a` is a key of `b`;
* `b` is a string: `a` must be a string (`E_TYPE` otherwise); true if `a` is a substring of `b` (the empty string is
  a substring of every string);
* otherwise `E_TYPE`.

`a not in b` is `not (a in b)`.

### 6.5 Logical operators

`and`, `or` and `not` require bools (`E_TYPE` otherwise); there is no truthiness. `and`/`or` short-circuit: the
right operand is evaluated only when needed, and its type is only checked when it is evaluated.

```strata
a = false and (1 / 0 == 1)
b = true or "x"
c = not (1 > 2)
```
⇒ `{"a":false,"b":true,"c":true}`

```strata
a = true and "x"
```
⇒ `error E_TYPE`

### 6.6 Null coalescing and conditionals

`a ?? b` evaluates `a`; if it is `null` the result is `b` (evaluated only then), otherwise `a`. `??` does not
suppress errors: if evaluating `a` fails, the expression fails.

`if C then A else B` requires `C` to be a bool (`E_TYPE` otherwise) and evaluates only the chosen branch.

### 6.7 Member access, optional member access

`m.name` (and `m["name"]`) on a map yields the value of key `name`, `E_KEY` if missing. Applied to anything that is
not a map it is `E_TYPE` (including `null`).

`m?.name` yields `null` if `m` is `null` or if `m` is a map without key `name`; on any other non-map value it is
`E_TYPE`. The `?` applies to one access only: in `m?.a.b`, if `m` is `null` then `m?.a` is `null` and `.b` is then
applied to `null`, which is `E_TYPE`.

### 6.8 Indexing and slicing

`x[i]`:

* list or string with an int index: element (string: one-character string) at `i`, where a negative `i` counts from
  the end (`-1` is the last element); out of range is `E_INDEX`; a non-int index (including bools and decimals) is
  `E_TYPE`;
* map with a string index: as `.name`; a non-string index is `E_TYPE`;
* anything else is `E_TYPE`.

`x[i:j]` (either bound may be omitted) on a list or string returns the sub-sequence from `i` up to but excluding
`j`. Negative bounds count from the end; bounds are clamped to the sequence; if the start is not before the end the
result is empty. Bounds must be ints or omitted (`E_TYPE`), and other types cannot be sliced (`E_TYPE`). The
object is evaluated first, then the bounds, left to right.

```strata
xs = [10, 20, 30, 40]
a = xs[-1]
b = xs[1:3]
c = xs[-2:]
d = xs[3:1]
e = "héllo"[1]
f = "héllo"[:-2]
g = xs[10:]
```
⇒ `{"xs":[10,20,30,40],"a":40,"b":[20,30],"c":[30,40],"d":[],"e":"é","f":"hél","g":[]}`

### 6.9 String interpolation

The parts of an interpolated string are processed left to right; each embedded expression is evaluated and
immediately converted (§3.3) before the next one is evaluated, so `"${[1]}${1 / 0}"` is `E_TYPE`.

### 6.10 Comprehensions

    [ for X in E (for … | if C)* : V ]
    [ for I, X in E … : V ]
    { for K, V in E … : KEXPR => VEXPR }

A comprehension consists of one or more clauses followed by `:` and the result expression(s). The first clause must
be a `for`; later clauses are `for` or `if` clauses, applied left to right as nested loops and filters.

* Iterating a **list** with one variable binds each element; with two variables binds the index (from 0) and the
  element.
* Iterating a **map** with one variable binds each key; with two variables binds key and value; in map order.
* Iterating anything else (including strings) is `E_TYPE`. A structure reference is materialized.
* An `if` clause must evaluate to a bool (`E_TYPE` otherwise).
* The two variables of a `for` must have different names (`E_SYNTAX`).
* Comprehension variables shadow every other name.

In a map comprehension, for each iteration the key expression is evaluated (it must be a string, `E_TYPE`
otherwise), then the value expression, and only then is a key produced twice reported (`E_VALUE`).

```strata
nums = [3, 1, 4, 1, 5]
a = [for x in nums if x > 1: x * 10]
b = [for i, x in nums if i % 2 == 0: "${i}:${x}"]
c = [for x in [1, 2] for y in ["a", "b"]: "${x}${y}"]
d = {for k, v in {x = 1, y = 2}: upper(k) => v + 1}
e = {for i, x in ["p", "q"]: x => i}
```
⇒ `{"nums":[3,1,4,1,5],"a":[30,40,50],"b":["0:3","2:4","4:5"],"c":["1a","1b","2a","2b"],"d":{"X":2,"Y":3},"e":{"p":0,"q":1}}`

---

## 7. Built-in functions

A call is written `name(arg, …)` where `name` is an identifier immediately followed (whitespace allowed) by `(`. Only
the built-in functions below can be called; a call to any other name is `E_NAME`. Call syntax is only valid on a bare
identifier: `a.b(1)` and `(f)(1)` are `E_SYNTAX`.

Evaluation of a call: the function name is checked first (`E_NAME`); then **all arguments are evaluated, left to
right**; then the argument count is checked (a wrong count is `E_TYPE`); then the function runs. The accepted
argument counts are exactly those shown in the signatures below (`[…]` marks optional arguments); `format`, `merge`,
`min` and `max` accept one or more arguments. Unless stated
otherwise, a function first checks the types of all its arguments (`E_TYPE`), then their values (`E_VALUE`).
"string" in a signature below means the argument must be a string (`E_TYPE` otherwise), and likewise for the other
types. A structure reference passed as an argument is materialized.

### 7.1 Strings

| Function | Description |
|---|---|
| `len(x)` | Number of characters of a string, elements of a list, or keys of a map (hidden keys included). Other types: `E_TYPE`. |
| `upper(s)`, `lower(s)` | Convert **ASCII letters only**; every other character is unchanged (`upper("straße")` is `"STRAßE"`). |
| `trim(s)` | Remove leading and trailing space, tab, LF and CR characters (no other characters). |
| `trim_prefix(s, p)`, `trim_suffix(s, p)` | Remove `p` once from the start / end of `s` if present. |
| `split(s, sep)` | Split on every occurrence of `sep`; empty fields are kept: `split("a,,b", ",")` is `["a","","b"]`, `split("", ",")` is `[""]`. Empty `sep` is `E_VALUE`. |
| `join(list, sep)` | Concatenate the elements, which must all be strings (`E_TYPE`), separated by `sep`. |
| `replace(s, old, new)` | Replace every non-overlapping occurrence of `old`, scanning left to right. Empty `old` is `E_VALUE`. |
| `starts_with(s, p)`, `ends_with(s, p)` | Bool. |
| `index_of(x, item)` | String `x`: index (in characters) of the first occurrence of the string `item`, or `-1`. List `x`: index of the first element deep-equal to `item`, or `-1`. Other `x`: `E_TYPE`. |
| `pad_left(s, width[, fill])`, `pad_right(s, width[, fill])` | Pad `s` with `fill` (default `" "`) to `width` characters (int); `s` is returned unchanged if it is already at least that long. `fill` must be a string of exactly one character (`E_VALUE` otherwise), checked even when no padding is needed. |
| `chars(s)` | List of one-character strings. |
| `matches(s, pattern)` | Glob match of the **whole** string: `*` matches any sequence of characters (including none, including `/`), `?` matches exactly one character, `\` makes the next character literal; everything else matches itself. A pattern ending in a lone `\` is `E_VALUE`. |
| `format(fmt, args…)` | See §7.5. |
| `base64_encode(s)` | Standard Base64 (alphabet `A–Z a–z 0–9 + /`, with `=` padding) of the UTF-8 encoding of `s`. |
| `base64_decode(s)` | Inverse of `base64_encode`. `s` must consist of groups of four alphabet characters, where only the last group may end in `=` or `==` padding (so the length is a multiple of 4); no whitespace or other characters are allowed. Unused bits in the last group are ignored. Invalid input, or bytes that are not valid UTF-8, is `E_VALUE`. |

### 7.2 Collections

| Function | Description |
|---|---|
| `keys(m)`, `values(m)` | Lists in map order (hidden keys included). |
| `items(m)` | List of `[key, value]` pairs in map order. |
| `has(m, key)` | Whether the map has the string key. |
| `get(c, key, default)` | Map `c` with a string key: the value, or `default` if the key is missing. List `c` with an int key: the element (negative counts from the end), or `default` if out of range. Wrong key type: `E_TYPE`. Other `c`: `E_TYPE`. `default` is always evaluated (all arguments are). |
| `merge(m1, m2, …)` | One or more maps, merged **deeply** left to right: when both sides have a key and both values are maps, they are merged recursively; otherwise the right value replaces the left one in place; new keys are appended. |
| `pick(m, keys)`, `omit(m, keys)` | `keys` is a list of strings. Keep (resp. drop) the entries of `m` whose key is in `keys`; the result keeps **`m`'s order**. Keys not present in `m` are ignored. |
| `sort(list)` | Stable ascending sort. All elements must be mutually comparable: all numbers, or all strings, or all durations, or all sizes (`E_TYPE` otherwise, also for a one-element list such as `[[1]]` or `[true]`; the empty list is fine). |
| `reverse(x)` | Reversed list or string. |
| `unique(list)` | Removes elements deep-equal to an earlier element; keeps first occurrences in order. |
| `flatten(list)` | Flattens **one level**: elements that are lists are spliced in; other elements are kept. |
| `zip(a, b)` | List of `[a[i], b[i]]` pairs, as long as the shorter list. |
| `range(n)`, `range(a, b)`, `range(a, b, step)` | List of ints from `a` (default 0) up to but excluding `b`, stepping by `step` (default 1, may be negative). Ints only; `step` 0 is `E_VALUE`; more than 1,000,000 elements is `E_VALUE`. |
| `min(…)`, `max(…)` | With one argument, it must be a non-empty list (`E_TYPE` if not a list, `E_VALUE` if empty) and the result is its smallest/largest element; with two or more arguments, the smallest/largest argument. Elements must be mutually ordered (§3.5) (`E_TYPE`, also for a single element of a type that has no ordering, e.g. `min([true])`); among equal elements the **first** is returned. |
| `sum(list)` | `0` for the empty list; for numbers, an int if all are ints, else a decimal; for durations a duration; for sizes a size. Anything else, including mixtures of these kinds, is `E_TYPE`. |
| `any(list)`, `all(list)` | Every element must be a bool (`E_TYPE`, checked for all elements); `any([])` is false, `all([])` is true. |

### 7.3 Numbers and conversions

| Function | Description |
|---|---|
| `abs(x)` | Number or duration. |
| `floor(x)`, `ceil(x)` | Number → int. |
| `round(x[, digits])` | Round number `x` half-to-even at `digits` (int, default 0) digits after the point. If `digits` ≤ 0 the result is an int (`round(1250, -2)` is `1200`). If `digits` > 0, an int `x` is returned unchanged and a decimal `x` gives a decimal. |
| `int(x)` | int → itself; decimal → truncated toward zero; string matching `[+-]?[0-9]+` exactly (ASCII digits, no spaces or underscores) → its value, other strings `E_VALUE`; duration → milliseconds; size → bytes; other types `E_TYPE`. |
| `decimal(x)` | int or decimal → decimal; string matching `[+-]?[0-9]+(\.[0-9]+)?` exactly → its value, other strings `E_VALUE`; other types `E_TYPE`. |
| `string(x)` | String conversion (§3.3); lists and maps are `E_TYPE`. |
| `bool(x)` | bool → itself; exactly `"true"` / `"false"` → the bool; other strings `E_VALUE`; other types `E_TYPE`. |
| `duration(x)` | duration → itself; int → that many milliseconds; a string in the duration-literal syntax of §2.7, optionally preceded by `-`, with nothing else → its value (invalid strings `E_VALUE`); other types `E_TYPE`. |
| `size(x)` | size → itself; non-negative int → that many bytes (negative `E_VALUE`); a string in the size-literal syntax of §2.7 → its value (invalid strings, including signs, `E_VALUE`); other types `E_TYPE`. |
| `type_of(x)` | One of `"null"`, `"bool"`, `"int"`, `"decimal"`, `"string"`, `"duration"`, `"size"`, `"list"`, `"map"`. |

### 7.4 JSON

| Function | Description |
|---|---|
| `to_json(x)` | The canonical JSON export (§11) of `x` as a string (hidden keys omitted). |
| `from_json(s)` | Parse `s` as JSON (RFC 8259; surrounding JSON whitespace allowed). Numbers with a fraction or exponent become decimals with the exact value written; other numbers become ints. For duplicate object keys the **last** value wins, at the position of the **first** occurrence. `NaN`, `Infinity`, trailing commas, comments, lone surrogate escapes and any other invalid input are `E_VALUE`. |

```strata
a = from_json("{\"x\": [1, 2.50, 1e2], \"y\": null, \"x\": true}")
b = to_json({ n = 1.50, t = 90s, s = 2KiB, _h = 1, l = ["q\""] })
```
⇒ `{"a":{"x":true,"y":null},"b":"{\"n\":1.5,\"t\":\"1m30s\",\"s\":2048,\"l\":[\"q\\\"\"]}"}`

### 7.5 `format`

`format(fmt, args…)` builds a string from the template `fmt` (a string), scanning it left to right and reporting the
first problem it encounters:

* `{{` and `}}` produce `{` and `}`; any other `}` on its own is `E_VALUE`.
* Each replacement field is handled completely before the scan continues, in this order: the index (invalid text,
  mixed numbering, missing argument: `E_VALUE`), then the spec syntax (`E_VALUE`), then the argument's type
  (`E_TYPE`). So `format("{:.2} {", "x")` is `E_TYPE`, and `format("{} {", [1])` is `E_TYPE` too.
* `{` starts a replacement field that extends to the **next** `}` (a missing `}` is `E_VALUE`). The field text is
  `[index][:spec]`.
* `index` is a non-empty sequence of ASCII digits selecting an argument (0 = first argument after `fmt`). An empty
  index takes the next argument automatically (0, 1, 2, … counting only automatic fields). Mixing automatic and
  explicit indexes in one template is `E_VALUE`; any other index text is `E_VALUE`; an index with no corresponding
  argument is `E_VALUE`. Unused arguments are fine.
* `spec` is `[[fill]align][width][.precision]`, where `align` is `<`, `>` or `^`, `fill` is any single character
  (only allowed together with `align`), `width` and `precision` are non-empty ASCII digit sequences (`{:.}` is
invalid). Anything else is `E_VALUE`.
  An empty spec (`{:}`) is allowed.
* With a precision, the argument must be an int or decimal (`E_TYPE`); it is rounded half-to-even to that many
  fractional digits and printed with exactly that many fractional digits in plain notation (no decimal point when the
  precision is 0); a result that rounds to zero is printed without a minus sign. Without a precision, the argument is
  converted with §3.3 (lists and maps `E_TYPE`).
* If the text is shorter than `width` characters it is padded with `fill` (default space). The default alignment is
  `>` for ints and decimals and `<` for everything else. With `^`, the left padding is half the padding rounded
  down and the rest goes on the right. A leading `0` in `width` has no special meaning (`{:05}` is width 5, space
  fill).

```strata
a = format("{}-{}", "x", 42)
b = format("{1}/{0}/{1}", "a", "b")
c = format("[{:>6}][{:<4}][{:^7}][{:*^8}]", 42, "ab", "mid", "c")
d = format("{:.2} {:.0} {:.3} {:.1}", 3.14159, 2.5, 7, -0.04)
e = format("{{x}} {:08.2}", 1.005)
```
⇒ `{"a":"x-42","b":"b/a/b","c":"[    42][ab  ][  mid  ][***c****]","d":"3.14 2 7.000 0.0","e":"{x}     1.00"}`

```strata
a = format("{} {0}", 1)
```
⇒ `error E_VALUE`

---

## 8. Includes and imports

### 8.1 Paths

The path in a directive must be a string literal without interpolation (`E_SYNTAX`). It is resolved relative to the
directory of the file containing the directive (a path starting with `/` is resolved from the root of `files`
instead): segments are separated by `/`; empty segments and `.` are skipped; `..` removes the previous segment, and
a `..` that would go above the root is `E_IMPORT`. A resolved path that is not a key of `files` is `E_IMPORT`.

### 8.2 `@include`

`@include "path"` splices the statements of the target file into the current body at the position of the
directive, as if they had been written there. The target is parsed when the directive is processed (a syntax error
in it is `E_SYNTAX`). Expressions from the included file resolve names in the including body's scopes (§5.2), and
`root` refers to the including document's root. Includes may be nested; paths inside an included file are relative
to the included file. A file that is (directly or indirectly) currently being loaded cannot be included again: that
is an include cycle, `E_IMPORT`. The same file may be included several times when this is not cyclic.

Because the statements are spliced, an included file's `@import` and `schema` statements are only valid when the
`@include` itself is at the top level of the document (`E_SYNTAX` otherwise), and its lets may collide with the
including body's lets (`E_SYNTAX`).

```strata
# file: main.sta
@include "common/base.sta"
env = "prod"
replicas = 6
# file: common/base.sta
env = "dev"
replicas = 1
name = "svc-${env}"
```
⇒ `{"env":"prod","replicas":6,"name":"svc-prod"}`

### 8.3 `@import`

`@import "path" as NAME` makes the target file's **document** available under the alias `NAME` (an identifier; `as`
is not a keyword, just the word `as`). An imported file is loaded as its own, separate document when the directive is
processed: it is parsed and its statements are processed (recursively loading its own includes and imports). Each
file is loaded as a document at most once per evaluation; importing the same file again (under any alias, from any
file) refers to the same document. Importing a file that is currently being loaded (directly or indirectly, through
imports or includes) is an import cycle, `E_IMPORT`.

Import aliases belong to the importing document (so an alias declared in a file that is included at top level
belongs to the including document). Declaring the same alias twice in a document is `E_SYNTAX`. Aliases are found
last during name resolution (§5.2), so a key or let with the same name shadows an alias.

The value of an alias is the materialized value of the imported document's root structure, **including hidden
keys**. It is computed the first time the alias is evaluated: the root structure is materialized, then the imported
document's assertions are checked (§10). An imported document that is never used is loaded but never evaluated.

The schemas of an imported document can be referenced as `NAME.SchemaName` in types (§9).

```strata
# file: main.sta
@import "lib/db.sta" as db
dsn = "${db.host}:${db.port}"
secret_len = len(db._password)
# file: lib/db.sta
host = "db.internal"
port = 5432
_password = "hunter2"
```
⇒ `{"dsn":"db.internal:5432","secret_len":7}`

---

## 9. Types and schemas

### 9.1 Type syntax

    TYPE  := ALT ( "|" ALT )*
    ALT   := BASE [ "?" ] [ "where" EXPR ]
    BASE  := "any" | "null" | "bool" | "int" | "decimal" | "number" | "string" | "duration" | "size"
           | "list" [ "<" TYPE ">" ] | "map" [ "<" TYPE ">" ]
           | NAME | ALIAS "." NAME                       (schema references)
           | STRING_LITERAL | ["-"] INT_LITERAL | "true" | "false"      (literal types)
           | "(" TYPE ")"

`number` is int or decimal; `list` and `map` without parameters accept any elements; `T?` additionally accepts
`null`. A literal type accepts exactly one value of the same type: `"tcp"` accepts only that string, `1` accepts
only the int 1 (not `1.0`, not `true`). There is no implicit conversion between types: `decimal` does not accept
ints.

The expression of a `where` clause is parsed greedily (`a | b` is not an expression, so `|` ends it), which means a
`where` clause directly inside `list<…>` or `map<…>` must be parenthesized: `list<(int where $ > 0)>`.

### 9.2 Conformance

Checking a value `v` against a type yields a (possibly modified) value or a **non-conformance**:

* primitive types and literal types: accept or reject `v` as described above; the result is `v`;
* `list<T>`: `v` must be a list; each element is checked against `T` in order; the result is the list of results;
* `map<T>`: `v` must be a map; each value is checked against `T` in key order; the result has the same keys;
* `T?`: `null` is accepted as is; anything else is checked against `T`;
* `A | B | …`: the alternatives are tried left to right and the first that accepts gives the result; if none does,
  it is a non-conformance;
* `T where E`: `v` is checked against `T`; then `E` is evaluated with `$` bound to the result (`$` is only valid
  inside `where` clauses, `E_SYNTAX` elsewhere); `E` must yield a bool (`E_TYPE`); `false` is a non-conformance. If
  `T` has the form `U?` (written directly or in parentheses, as in `(U?) where E`) and `v` is `null`, `E` is not
  evaluated; this exception applies only to that exact form (not to `(A | B?) where E`, `(U? where X) where E` or
  `null where E`, where `E` is evaluated with `$` = `null`);
* schema reference: see §9.4.

A non-conformance is not an error by itself (it is how union alternatives fail); a non-conformance that reaches an
annotation (§9.5) becomes `E_SCHEMA`. Errors raised while evaluating `where` clauses or defaults (`E_TYPE`,
`E_KEY`, …, including an `E_SCHEMA` raised by evaluating some other annotated key) are errors, not non-conformances:
they propagate immediately, even out of a union alternative.

### 9.3 Schema declarations

    schema Server extends Base {
      host: string
      port: int where $ >= 1 and $ <= 65535 = 8080
      tls?: Tls
      tags: list<string> = []
      ...
    }

Fields are separated like statements (§4.1). Each field is `name: TYPE`, `name: TYPE = DEFAULT` or `name?: TYPE`
(optional; an optional field cannot have a default, `E_SYNTAX`). The name is an identifier or a string literal. `...`
makes the schema **open** (extra keys allowed); it may appear once. Duplicate field names are `E_SYNTAX`. A schema
name may not be one of the primitive type names of §9.1 or `list`/`map` (`E_SYNTAX`), and declaring the same schema
name twice in a document is `E_SYNTAX`.

`extends NAME` (or `extends ALIAS.NAME`) inherits the parent's fields: the effective field list is the parent's
effective field list followed by the schema's own fields, where an own field with the same name as an inherited one
replaces it at the inherited position. A schema is open if it or any ancestor is open. Circular `extends` is
`E_CYCLE`.

Schema names are resolved when a check needs them, in the document in which the type is written (bare `NAME`) or in
the imported document (`ALIAS.NAME`). An unknown schema or alias is `E_NAME`, raised only when a check reaches it.
Recursive schemas are allowed.

Field types, `where` clauses and defaults of a schema are evaluated in the top-level scope of the document that
declares the schema (its top-level lets, root keys and aliases); an inherited field keeps the scope of the schema
that declares it. Defaults are evaluated each time they are needed. In types, `ALIAS.NAME` always uses the
document's import aliases, even where a key or let of the same name would shadow the alias in an expression.

Documents whose evaluation does not terminate (for example a schema whose default recursively requires a default of
the same schema forever) have no defined result.

### 9.4 Checking a value against a schema

0. The schema name is resolved (`E_NAME`) and its effective field list is computed (`E_NAME`/`E_CYCLE` from
   `extends`), even if `v` is not a map.
1. `v` must be a map, otherwise non-conformance.
2. For each field in effective field order:
   * if `v` has the key, its value is checked against the field type and replaced by the result (in place);
   * else if the field has a default, the default is evaluated, checked against the field type, and appended to the
     result;
   * else if the field is optional, nothing happens;
   * else non-conformance (missing required field).

   The check stops at the first non-conforming field (later fields, and their defaults, are not examined).
3. If the schema is not open, a key of `v` that is not a field and does not begin with `_` is a non-conformance.

A key present with value `null` is present: it is checked against the field type (and a default is not applied).

### 9.5 Annotations

`PATH: TYPE` before `=`, `+=`, `?=` or a block attaches the type to the key named by the path. A key may accumulate
several annotations (from several statements); they persist when the key is redefined, and `delete` removes them. When
the key is evaluated (§5.5), its value is checked against each annotation in the order they were attached, each check
receiving the result of the previous one; a non-conformance is `E_SCHEMA`. The scope of an annotation's `where`
clauses is the scope of the statement's right-hand side (for a dotted path, the innermost implicit block of §4.2). Annotations are attached even when a `?=` statement is ignored.

Because annotated keys are always evaluated as a whole (§5.3, §5.6), defaults filled in by a schema are visible to
references and to the export.

```strata
schema Endpoint {
  host: string
  port: int where $ > 0 and $ < 65536 = 443
  scheme: "http" | "https" = "https"
  path?: string
}
api: Endpoint { host = "api.example.com" }
url = "${api.scheme}://${api.host}:${api.port}"
```
⇒ `{"api":{"host":"api.example.com","port":443,"scheme":"https"},"url":"https://api.example.com:443"}`

```strata
schema Endpoint { host: string, port: int = 443 }
api: Endpoint { host = "x", prot = 80 }
```
⇒ `error E_SCHEMA`

```strata
limits: map<(int where $ >= 0)> = { cpu = 2, mem = -1 }
```
⇒ `error E_SCHEMA`

---

## 10. Assertions

`assert EXPR` (optionally followed by `else "message"`, where the message must be a plain string literal and is not
otherwise used) is allowed in file and block bodies, not in map literals. Every `assert` statement processed during
loading is recorded, in processing order, with the scope of the body it appears in — even if the structure it
appeared in is later replaced or deleted.

The assertions of the entry document are checked after the export walk (§5.6) completes successfully; those of an
imported document are checked right after its root has been materialized (§8.3). Each assertion's expression must
yield a bool (`E_TYPE`); `false` is `E_ASSERT`. Assertions are checked in order and the first failure is the result.

```strata
replicas = 2
assert replicas >= 3 else "need at least 3 replicas"
```
⇒ `error E_ASSERT`

---

## 11. Export

The output is the root structure of the entry document exported as compact JSON:

* `null`, `true`, `false`; ints as decimal digits; decimals in canonical form (§3.2) — so a decimal always contains
  a `.` and an int never does;
* strings as JSON strings: `"` and `\` are escaped as `\"` and `\\`; the control characters U+0008, U+0009, U+000A,
  U+000C, U+000D as `\b`, `\t`, `\n`, `\f`, `\r`; other characters below U+0020 as `\u00XX` with **lowercase** hex
  digits; every other character (including non-ASCII and U+007F) is written as is;
* durations as JSON strings in canonical form; sizes as the int number of bytes;
* lists as `[a,b]`; maps as `{"k":v}` in map order, omitting hidden keys at every level;
* no whitespace anywhere outside strings.

---

## 12. Errors

### 12.1 Error codes

| Code | Meaning |
|---|---|
| `E_SYNTAX` | Lexical or grammatical error, invalid literal, misplaced statement, duplicate let / alias / schema / field / loop variable (§2, §4, §6, §9). |
| `E_IMPORT` | Missing entry or target file, a path escaping the root, an include or import cycle (§8). |
| `E_NAME` | Unknown identifier, unknown function, unknown schema or alias in a type. |
| `E_KEY` | Missing map key accessed with `.` or `[ ]`. |
| `E_INDEX` | List or string index out of range. |
| `E_TYPE` | Operation or function applied to values of the wrong type, wrong number of arguments, non-bool condition. |
| `E_VALUE` | Argument of the right type but an invalid value: division by zero, negative size, invalid conversion input, invalid format template, duplicate comprehension key, size limits. |
| `E_CYCLE` | A value that depends on itself (§5.4), circular schema inheritance. |
| `E_SCHEMA` | A value does not conform to an annotation (§9). |
| `E_ASSERT` | An assertion evaluated to false (§10). |

`E_SYNTAX` and `E_IMPORT` are loading errors. Errors visible in a single file as written — including two lets with
the same name in one body of one file, the placement rules of §4.1, reserved schema names, duplicate schema
fields and duplicate loop variables — are parse errors of that file (found when
the file is parsed, before any of its statements is processed; this includes map-literal bodies). Duplicate
import aliases and duplicate schema names (even within one file), and the conditions created by splicing (a let colliding with a let of an
included file, an included `@import`/`schema` that lands outside the top level) are detected when the offending
statement is processed. All other
errors arise during evaluation, and only if the failing expression is actually evaluated (§5.1).

### 12.2 Which error is reported

Exactly one error is reported: the first one encountered in this order.

1. **Loading.** A file is tokenized and parsed completely before any of its statements is processed, so a syntax
   error anywhere in a file is found before the file's directives are followed. Then the statements are processed
   in order; `@include` and `@import` targets are loaded (parsed and processed, recursively) at the moment their
   directive is processed.
2. **Export walk** (§5.6), in output order, depth first, with each key evaluated as in §5.5.
3. **Assertions** of the entry document, in order (§10).

Within an expression, evaluation proceeds left to right as described in §6 and §7, and the first failing
sub-evaluation determines the error.

---

## Appendix A. Grammar summary

    file       := body EOF
    body       := ( stmt sep? )*                     -- sep is "," or ";"; no leading or doubled separators
    stmt       := "let" IDENT "=" expr
                | "assert" expr [ "else" STRING ]
                | "delete" path
                | "@import" STRING "as" IDENT
                | "@include" STRING
                | "schema" IDENT [ "extends" IDENT [ "." IDENT ] ] "{" fields "}"
                | path [ ":" type ] ( "=" expr | "+=" expr | "?=" expr | "{" body "}" )
    path       := ( IDENT | STRING ) ( "." ( IDENT | KEYWORD | STRING ) )*
    fields     := ( ( "..." | fname [ "?" ] ":" type [ "=" expr ] ) sep? )*
    expr       := "if" expr "then" expr "else" expr | coalesce
    coalesce   := or [ "??" coalesce ]
    or         := and ( "or" and )*
    and        := not ( "and" not )*
    not        := "not" not | cmp
    cmp        := add [ cmpop add ]                  -- cmpop: == != < <= > >= in "not in"
    add        := mul ( ( "+" | "-" ) mul )*
    mul        := unary ( ( "*" | "/" | "%" ) unary )*
    unary      := "-" unary | postfix
    postfix    := primary ( "." name | "?." name | "[" expr "]" | "[" [expr] ":" [expr] "]" )*
    primary    := literal | STRING | IDENT | IDENT "(" [ expr ( "," expr )* [","] ] ")" | "root" | "$"
                | "(" expr ")" | "[" [ expr ( "," expr )* [","] ] "]" | "[" clauses ":" expr "]"
                | "{" body "}" | "{" clauses ":" expr "=>" expr "}"
    clauses    := "for" IDENT [ "," IDENT ] "in" expr ( "for" IDENT [ "," IDENT ] "in" expr | "if" expr )*
    name       := IDENT | KEYWORD | STRING

## Appendix B. Worked example

```strata
# file: main.sta
@import "schemas.sta" as s
@include "env/prod.sta"

let region = "eu-west-1"

service: s.Service {
  name = "checkout"
  image = "registry.local/${name}:${version}"
  resources { cpu = 0.5 * replicas, memory = 512MiB * replicas }
}
service.replicas = root.replicas   # a bare `replicas` here would be service.replicas itself

_hosts = [for i in range(replicas): "${service.name}-${i}.${region}.internal"]
hosts = join(_hosts, ",")
budget = format("{:.2}", sum([for h in _hosts: 0.25]))
assert len(_hosts) == replicas
# file: env/prod.sta
version = "2.4.1"
replicas = 3
# file: schemas.sta
schema Service {
  name: string where not matches($, "* *")
  image: string
  replicas: int where $ >= 1 = 1
  resources: map
  timeout: duration = 30s
}
```
⇒ `{"version":"2.4.1","replicas":3,"service":{"name":"checkout","image":"registry.local/checkout:2.4.1","resources":{"cpu":1.5,"memory":1610612736},"replicas":3,"timeout":"30s"},"hosts":"checkout-0.eu-west-1.internal,checkout-1.eu-west-1.internal,checkout-2.eu-west-1.internal","budget":"0.75"}`
