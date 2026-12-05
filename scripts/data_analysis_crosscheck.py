"""Independent cross-check solver for the data_analysis benchmark workspace.

Usage:
    uv run python scripts/data_analysis_crosscheck.py <workspace_dir> <out.json>

Reads only <workspace_dir>/data/* and <workspace_dir>/questions.json, implements the rules of the workspace's
POLICIES.md / DATA_DICTIONARY.md from scratch, loads the cleaned tables into an in-memory sqlite database and
answers every question (mostly with SQL).  Stdlib only, deterministic.
"""
from __future__ import annotations

import bisect
import csv
import gzip
import ipaddress
import json
import os
import re
import sqlite3
import statistics
import sys
from collections import Counter, defaultdict
from datetime import date, datetime, timedelta, timezone
from decimal import ROUND_HALF_UP, Decimal
from zoneinfo import ZoneInfo

UTC = timezone.utc
CHI = ZoneInfo("America/Chicago")
NY = ZoneInfo("America/New_York")
STORE_TZ = {
    "US": ZoneInfo("America/Chicago"),
    "CA": ZoneInfo("America/Toronto"),
    "UK": ZoneInfo("Europe/London"),
    "EU": ZoneInfo("Europe/Berlin"),
    "AU": ZoneInfo("Australia/Sydney"),
}
NULLS = {"", "null", "n/a", "-", "none"}
COMPLETED = {"paid", "shipped", "delivered", "partially_refunded", "refunded"}
WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
COUNTRY_ALIASES = {
    "us": "US", "usa": "US", "united states": "US", "u.s.": "US",
    "ca": "CA", "canada": "CA", "can": "CA",
    "gb": "GB", "uk": "GB", "united kingdom": "GB", "great britain": "GB",
    "de": "DE", "germany": "DE", "deutschland": "DE",
    "fr": "FR", "france": "FR",
    "nl": "NL", "netherlands": "NL", "the netherlands": "NL",
    "ie": "IE", "ireland": "IE",
    "au": "AU", "australia": "AU", "aus": "AU",
    "nz": "NZ", "new zealand": "NZ",
}
CHANNELS = {"organic", "paid_search", "paid_social", "referral", "affiliate", "email", "legacy_import"}
PLAN_RANK = {"starter": 0, "classic": 1, "connoisseur": 2}
BOT_TOKENS = ("bot", "crawler", "spider", "headless", "python-requests", "curl/")
OFFICE_NETS = [ipaddress.ip_network("10.0.0.0/8"), ipaddress.ip_network("198.51.100.0/24")]
MONTHS = {m: i for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], 1)}


# --------------------------------------------------------------------------------------------- helpers
def nz(v):
    """Null-normalise a raw value (CSV string or JSON value); returns None or a stripped string/value."""
    if v is None:
        return None
    if isinstance(v, str):
        s = v.strip()
        return None if s.lower() in NULLS else s
    return v


def norm_cid(v):
    v = nz(v)
    if v is None:
        return None
    m = re.search(r"(\d{6})", str(v))
    return "CU-" + m.group(1) if m else None


def norm_oid(v):
    v = nz(v)
    if v is None:
        return None
    m = re.search(r"(\d+)", str(v))
    return int(m.group(1)) if m else None


def to_bool(v):
    v = nz(v)
    return v is not None and str(v).strip().lower() in {"true", "1", "yes", "y"}


def norm_channel(v):
    v = nz(v)
    if v is None:
        return "unknown"
    s = re.sub(r"[\s\-]+", "_", v.strip().lower())
    s = {"affiliates": "affiliate", "e_mail": "email"}.get(s, s)
    if s not in CHANNELS:
        raise ValueError(f"unknown acquisition channel {v!r}")
    return s


def norm_country(v):
    v = nz(v)
    if v is None:
        return None
    s = v.strip()
    if s.lower() in COUNTRY_ALIASES:
        return COUNTRY_ALIASES[s.lower()]
    if len(s) == 2:
        return s.upper()
    raise ValueError(f"unknown country {v!r}")


def parse_utc(s) -> float:
    """UTC timestamp string (Z / +00:00 / naive / ' UTC' suffix) -> epoch seconds."""
    s = str(s).strip()
    if s.endswith(" UTC"):
        s = s[:-4]
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    dt = datetime.fromisoformat(s)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt.timestamp()


def parse_offset(s) -> float:
    """ISO timestamp carrying an offset -> epoch seconds."""
    s = str(s).strip()
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    dt = datetime.fromisoformat(s)
    assert dt.tzinfo is not None, s
    return dt.timestamp()


def local_to_epoch(naive: datetime, tz) -> float:
    """Naive wall clock in tz -> epoch. fold=0 = first occurrence of an ambiguous wall time (§1.3)."""
    return naive.replace(tzinfo=tz, fold=0).timestamp()


GAP_TIMES = []  # naive local times that do not exist (spring-forward gap) — recorded as an ambiguity


def local_to_epoch_checked(naive: datetime, tz, label):
    aware = naive.replace(tzinfo=tz, fold=0)
    back = datetime.fromtimestamp(aware.timestamp(), tz).replace(tzinfo=None)
    if back != naive:
        GAP_TIMES.append((label, naive.isoformat()))
    return aware.timestamp()


def chi(epoch: float) -> datetime:
    return datetime.fromtimestamp(epoch, CHI)


def rdate(epoch: float) -> str:
    return chi(epoch).date().isoformat()


def end_of_day_epoch(d: str) -> float:
    """§1.2: 'end of D' = 00:00 America/Chicago of D+1 (events strictly before it have happened)."""
    nd = date.fromisoformat(d) + timedelta(days=1)
    return datetime(nd.year, nd.month, nd.day, tzinfo=CHI).timestamp()


def days_between(d1: str, d2: str) -> int:
    return (date.fromisoformat(d2) - date.fromisoformat(d1)).days


def median(xs):
    xs = sorted(xs)
    return statistics.median(xs) if xs else None


def pct(a, b):
    return 100.0 * a / b if b else None


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def open_text(path):
    return gzip.open(path, "rt", encoding="utf-8") if path.endswith(".gz") else open(path, encoding="utf-8")


# --------------------------------------------------------------------------------------------- loader
class Ctx:
    pass


def load_fx(ctx, data):
    best = {}
    for r in read_csv(os.path.join(data, "fx_rates.csv")):
        key = (r["date"].strip(), r["base"].strip().upper(), r["quote"].strip().upper())
        pub = parse_utc(r["published_at"])
        if key not in best or pub > best[key][0]:
            best[key] = (pub, float(r["rate"]))
    per_cur = defaultdict(dict)
    for (d, base, quote), (_, rate) in best.items():
        if base == "USD":
            per_cur[quote][d] = ("div", rate)  # 1 USD = rate C  -> USD = C / rate
        elif quote == "USD":
            per_cur[base][d] = ("mul", rate)  # 1 C = rate USD  -> USD = C * rate
        else:
            raise ValueError(key)
    ctx.fx = {c: (sorted(v), v) for c, v in per_cur.items()}
    ctx._fx_cache = {}


def fx_entry(ctx, cur, d):
    dates, table = ctx.fx[cur]
    i = bisect.bisect_right(dates, d) - 1
    if i < 0:
        raise ValueError(f"no fx rate for {cur} on/before {d}")
    return dates[i], table[dates[i]]


def to_usd(ctx, amount, cur, d):
    if amount is None:
        return None
    cur = cur.upper()
    if cur == "USD":
        return float(amount)
    key = (cur, d)
    if key not in ctx._fx_cache:
        ctx._fx_cache[key] = fx_entry(ctx, cur, d)[1]
    how, rate = ctx._fx_cache[key]
    return amount / rate if how == "div" else amount * rate


def load_customers(ctx, data):
    raw = read_csv(os.path.join(data, "customers.csv"))
    ctx.n_customer_ids_raw = len({r["customer_id"].strip() for r in raw})
    latest = {}
    for r in raw:
        cid = norm_cid(r["customer_id"])
        up = parse_utc(r["updated_at"])
        if cid not in latest or up > latest[cid][0]:
            latest[cid] = (up, r)
    cust = {}
    for cid, (_, r) in latest.items():
        email = r["email"].strip().lower()
        local, _, domain = email.rpartition("@")
        is_test = domain in ("example.com", "example.net") or local.startswith("qa+") or to_bool(r["is_internal"])
        signup = parse_utc(r["signup_at"])
        cust[cid] = dict(cid=cid, email=email, domain=domain, test_acct=is_test, signup=signup,
                         signup_date=rdate(signup), country=norm_country(r["country"]),
                         channel=norm_channel(r["acquisition_channel"]), opt_in=to_bool(r["marketing_opt_in"]))
    by_email = defaultdict(list)
    for c in cust.values():
        by_email[c["email"]].append(c)
    persons = {}
    cid2pid = {}
    email2pid = {}
    for email, cs in by_email.items():
        canon = min(cs, key=lambda c: (c["signup"], int(c["cid"][3:])))
        pid = canon["cid"]
        persons[pid] = dict(pid=pid, email=email, is_test=any(c["test_acct"] for c in cs), n_ids=len(cs),
                            country=canon["country"], signup_date=canon["signup_date"], channel=canon["channel"],
                            opt_in=canon["opt_in"], domain=canon["domain"])
        for c in cs:
            cid2pid[c["cid"]] = pid
        email2pid[email] = pid
    ctx.cust, ctx.persons, ctx.cid2pid, ctx.email2pid = cust, persons, cid2pid, email2pid
    db = ctx.db
    db.execute("CREATE TABLE customers(cid TEXT PRIMARY KEY, pid TEXT, email TEXT, test_acct INT)")
    db.executemany("INSERT INTO customers VALUES(?,?,?,?)",
                   [(c["cid"], cid2pid[c["cid"]], c["email"], int(c["test_acct"])) for c in cust.values()])
    db.execute("CREATE TABLE persons(pid TEXT PRIMARY KEY, email TEXT, domain TEXT, is_test INT, n_ids INT, "
               "country TEXT, signup_date TEXT, channel TEXT, opt_in INT)")
    db.executemany("INSERT INTO persons VALUES(?,?,?,?,?,?,?,?,?)",
                   [(p["pid"], p["email"], p["domain"], int(p["is_test"]), p["n_ids"], p["country"],
                     p["signup_date"], p["channel"], int(p["opt_in"])) for p in persons.values()])


def person_of(ctx, cid):
    """-> (pid or None, is_test)"""
    pid = ctx.cid2pid.get(cid)
    if pid is None:
        ctx.unknown_cids.add(cid)
        return None, False
    return pid, ctx.persons[pid]["is_test"]


def money_minor(v) -> int:
    v = nz(v)
    return 0 if v is None else int(round(float(v) * 100))


def load_skus(ctx, data):
    ctx.products = {}
    for r in read_csv(os.path.join(data, "products.csv")):
        ctx.products[r["sku"].strip().upper()] = dict(
            category=r["category"].strip(), cost=float(r["unit_cost_usd"]),
            launch=nz(r["launch_date"]), disc=nz(r["discontinued_date"]))
    ren = {}
    for r in read_csv(os.path.join(data, "sku_renames.csv")):
        ren[r["old_sku"].strip().upper()] = r["new_sku"].strip().upper()
    ctx.renames = ren

    def mapsku(s):
        s = s.strip().upper()
        seen = set()
        while s in ren and s not in seen:
            seen.add(s)
            s = ren[s]
        return s

    ctx.mapsku = mapsku


def load_orders(ctx, data):
    versions = defaultdict(list)  # oid -> [(updated_epoch, src, record)]
    old_ids, new_ids = set(), set()
    for r in read_csv(os.path.join(data, "orders_2023.csv")):
        oid = norm_oid(r["order_id"])
        old_ids.add(oid)
        versions[oid].append((parse_utc(r["updated_at"]), "old", r))
    raw_skus = set()
    new_items = {}
    with open_text(os.path.join(data, "orders_2024.jsonl.gz")) as f:
        for line in f:
            if not line.strip():
                continue
            d = json.loads(line)
            oid = norm_oid(d.get("order_id") if d.get("schema_version") != 2 else d.get("id"))
            new_ids.add(oid)
            versions[oid].append((parse_utc(d["updated_at"]), "new", d))
            for it in d.get("items") or []:
                raw_skus.add(it["sku"].strip().upper())
    lines_old = {}
    for r in read_csv(os.path.join(data, "order_lines_2023.csv")):
        oid = norm_oid(r["order_id"])
        lines_old[(oid, int(r["line_no"]))] = r
        raw_skus.add(r["sku"].strip().upper())
    ctx.raw_skus = raw_skus
    ctx.old_ids, ctx.new_ids = old_ids, new_ids

    orders = []
    tie_count = 0
    for oid, vs in versions.items():
        vs.sort(key=lambda x: x[0])
        if len(vs) > 1 and vs[-1][0] == vs[-2][0]:
            a, b = vs[-1], vs[-2]
            if json.dumps(a[2], sort_keys=True) != json.dumps(b[2], sort_keys=True):
                tie_count += 1
        up, src, r = vs[-1]
        if src == "old":
            store = r["store"].strip().upper()
            cur = r["currency"].strip().upper()
            naive = datetime.strptime(r["order_date"].strip(), "%Y-%m-%d %H:%M:%S")
            placed = local_to_epoch_checked(naive, STORE_TZ[store], f"order {oid}")
            cid = norm_cid(r["customer_ref"])
            chan = r["channel"].strip().lower()
            promo = nz(r["promo_code"])
            sub, disc, ship, tax = (money_minor(r[k]) for k in ("subtotal", "discount", "shipping", "tax"))
            status = r["status"].strip().lower()
        else:
            d = r
            v2 = d.get("schema_version") == 2
            store = d["store"].strip().upper()
            cur = d["currency"].strip().upper()
            placed = parse_offset(d["placed_at"])
            if v2:
                cid = norm_cid((d.get("customer") or {}).get("id"))
                chan = str(d["sales_channel"]).strip().lower()
                dd = d.get("discount") or {}
                promo = nz(dd.get("code"))
                disc = int(nz(dd.get("amount_minor")) or 0)
                sub = sum(int(i["quantity"]) * int(i["unit_price_minor"]) for i in d["items"])
            else:
                cid = norm_cid(d.get("customer_id"))
                chan = str(d["channel"]).strip().lower()
                promo = nz(d.get("promo_code"))
                disc = int(nz(d.get("discount_minor")) or 0)
                sub = int(d["subtotal_minor"])
            ship = int(nz(d.get("shipping_minor")) or 0)
            tax = int(nz(d.get("tax_minor")) or 0)
            status = str(d["status"]).strip().lower()
        if status == "canceled":
            status = "cancelled"
        promo = promo.strip().upper() if promo else None
        pid, is_test = person_of(ctx, cid)
        # line items (§3.1): old-platform orders from order_lines_2023, otherwise items of the current row
        if oid in old_ids:
            items = None  # filled from order_lines_2023 below
        else:
            items = [(n + 1, i["sku"], int(i.get("qty", i.get("quantity"))), int(i["unit_price_minor"]))
                     for n, i in enumerate(r["items"])]
        odate = rdate(placed)
        orders.append(dict(oid=oid, cid=cid, pid=pid, is_test=is_test, store=store, currency=cur, channel=chan,
                           promo=promo, subtotal=sub, discount=disc, shipping=ship, tax=tax, status=status,
                           placed=placed, odate=odate, items=items, src=src))
    ctx.order_tie_conflicts = tie_count
    old_lines_by_oid = defaultdict(list)
    for (oid, ln), r in lines_old.items():
        old_lines_by_oid[oid].append((ln, r["sku"], int(r["quantity"]), int(round(float(r["unit_price"]) * 100))))
    for o in orders:
        if o["items"] is None:
            o["items"] = sorted(old_lines_by_oid[o["oid"]])
    ctx.orders = {o["oid"]: o for o in orders}

    db = ctx.db
    db.execute("""CREATE TABLE orders(oid INT PRIMARY KEY, cid TEXT, pid TEXT, is_test INT, store TEXT,
        currency TEXT, channel TEXT, promo TEXT, subtotal INT, discount INT, shipping INT, tax INT, status TEXT,
        placed REAL, odate TEXT, ohour INT, weekday TEXT, completed INT, gross INT, gross_usd REAL,
        disc_usd REAL, ship_usd REAL, tax_usd REAL, in_old INT, in_new INT, units INT)""")
    db.execute("""CREATE TABLE lines(oid INT, line_no INT, raw_sku TEXT, sku TEXT, category TEXT, qty INT,
        unit_minor INT, line_minor INT, line_usd REAL, cogs REAL)""")
    orow, lrow = [], []
    ctx.unknown_skus = set()
    for o in orders:
        d = o["odate"]
        c = o["currency"]
        gross = o["subtotal"] - o["discount"]
        lt = chi(o["placed"])
        completed = int(o["status"] in COMPLETED and not o["is_test"])
        units = sum(q for _, _, q, _ in o["items"])
        orow.append((o["oid"], o["cid"], o["pid"], int(o["is_test"]), o["store"], c, o["channel"], o["promo"],
                     o["subtotal"], o["discount"], o["shipping"], o["tax"], o["status"], o["placed"], d,
                     lt.hour, WEEKDAYS[lt.weekday()], completed, gross,
                     to_usd(ctx, gross / 100.0, c, d), to_usd(ctx, o["discount"] / 100.0, c, d),
                     to_usd(ctx, o["shipping"] / 100.0, c, d), to_usd(ctx, o["tax"] / 100.0, c, d),
                     int(o["oid"] in ctx.old_ids), int(o["oid"] in ctx.new_ids), units))
        for ln, raw, q, p in o["items"]:
            sku = ctx.mapsku(raw)
            prod = ctx.products.get(sku)
            if prod is None:
                ctx.unknown_skus.add(sku)
            lrow.append((o["oid"], ln, raw.strip().upper(), sku, prod["category"] if prod else None, q, p, q * p,
                         to_usd(ctx, q * p / 100.0, c, d), q * prod["cost"] if prod else None))
    db.executemany(f"INSERT INTO orders VALUES({','.join('?' * 26)})", orow)
    db.executemany(f"INSERT INTO lines VALUES({','.join('?' * 10)})", lrow)
    db.execute("CREATE INDEX lines_oid ON lines(oid)")


def load_refunds(ctx, data):
    latest = {}
    for r in read_csv(os.path.join(data, "refunds.csv")):
        rid = r["refund_id"].strip()
        up = parse_utc(r["updated_at"])
        if rid not in latest or up > latest[rid][0]:
            latest[rid] = (up, r)
    rows = []
    ctx.refund_unknown_orders = 0
    ctx.refund_currency_mismatch = 0
    for rid, (_, r) in latest.items():
        oid = norm_oid(r["order_ref"])
        o = ctx.orders.get(oid)
        if o is None:
            ctx.refund_unknown_orders += 1
        cur = r["currency"].strip().upper()
        if o is not None and o["currency"] != cur:
            ctx.refund_currency_mismatch += 1
        created = parse_utc(r["created_at"])
        d = rdate(created)
        amt = money_minor(r["amount"])
        rows.append((rid, oid, r["type"].strip().lower(), amt, cur, nz(r["reason"]), r["status"].strip().lower(),
                     created, d, to_usd(ctx, amt / 100.0, cur, d),
                     int(o["is_test"]) if o else 0, o["store"] if o else None, o["pid"] if o else None))
    ctx.db.execute("""CREATE TABLE refunds(rid TEXT PRIMARY KEY, oid INT, type TEXT, amount INT, currency TEXT,
        reason TEXT, status TEXT, created REAL, rdate TEXT, amount_usd REAL, is_test INT, store TEXT, pid TEXT)""")
    ctx.db.executemany(f"INSERT INTO refunds VALUES({','.join('?' * 13)})", rows)


def ts_any(v) -> float:
    """subscription timestamps: epoch milliseconds (int or digit string) or ISO-8601 UTC."""
    if isinstance(v, (int, float)):
        return v / 1000.0
    s = str(v).strip()
    if re.fullmatch(r"\d{11,}", s):
        return int(s) / 1000.0
    return parse_utc(s)


def norm_plan(v):
    if v is None:
        return None
    s = str(v).strip().lower()
    if s.startswith("kettle-club-"):
        s = s[len("kettle-club-"):]
    assert s in PLAN_RANK, v
    return s


def load_subscriptions(ctx, data):
    by_eid = {}
    with open(os.path.join(data, "subscription_events.jsonl"), encoding="utf-8") as f:
        for line in f:
            if line.strip():
                e = json.loads(line)
                by_eid.setdefault(e["event_id"], e)
    subs = defaultdict(lambda: dict(events=[]))
    for e in by_eid.values():
        s = subs[e["subscription_id"]]
        ev = dict(type=e["type"].strip().lower(), ts=ts_any(e["occurred_at"]), plan=norm_plan(nz(e.get("plan"))),
                  eff=ts_any(e["effective_at"]) if nz(e.get("effective_at")) is not None else None,
                  currency=(nz(e.get("currency")) or "").upper() or None, cid=norm_cid(e["customer_id"]))
        s["events"].append(ev)
    ctx.subs_all = {}
    for sid, s in subs.items():
        s["events"].sort(key=lambda e: e["ts"])
        st = [e for e in s["events"] if e["type"] == "started"]
        cids = {e["cid"] for e in s["events"]}
        pids = {person_of(ctx, c)[0] for c in cids}
        s["sid"] = sid
        s["pid"] = next(iter(pids)) if len(pids) == 1 else sorted(p for p in pids if p)[0]
        s["is_test"] = any(person_of(ctx, c)[1] for c in cids)
        s["started"] = st[0] if st else None
        s["currency"] = st[0]["currency"] if st else None
        ctx.subs_all[sid] = s
    ctx.subs = {k: v for k, v in ctx.subs_all.items() if not v["is_test"]}
    ctx.plan_prices = []
    for r in read_csv(os.path.join(data, "plans.csv")):
        ctx.plan_prices.append((r["plan_id"].strip().lower(), r["currency"].strip().upper(),
                                float(r["monthly_price"]), r["valid_from"].strip(), nz(r["valid_to"])))


def sub_state(s, T):
    evs = [e for e in s["events"] if e["ts"] < T]
    started = any(e["type"] == "started" for e in evs)
    cancelled = any(e["type"] == "cancelled" and e["eff"] is not None and e["eff"] < T for e in evs)
    pr = [e for e in evs if e["type"] in ("paused", "resumed")]
    paused = bool(pr) and pr[-1]["type"] == "paused"
    pl = [e for e in evs if e["type"] in ("started", "plan_changed")]
    plan = pl[-1]["plan"] if pl else None
    return dict(started=started, cancelled=cancelled, paused=paused, plan=plan,
                active=started and not cancelled and not paused)


def plan_price(ctx, plan, cur, d):
    hits = [p for (pl, c, p, vf, vt) in ctx.plan_prices if pl == plan and c == cur and vf <= d and (vt is None or d <= vt)]
    assert len(hits) == 1, (plan, cur, d, hits)
    return hits[0]


def load_clickstream(ctx, data):
    db = ctx.db
    events = []  # (src, eid, ts_ms, session_key, platform, device, event, sku, order_id, cid)
    web_ids = set()
    with open_text(os.path.join(data, "web_events.jsonl.gz")) as f:
        for line in f:
            if not line.strip():
                continue
            d = json.loads(line)
            eid = d["event_id"]
            if eid in web_ids:
                continue
            web_ids.add(eid)
            sku = nz(d.get("sku"))
            events.append(dict(src="web", eid=eid, ts=int(d["ts"]), session="w:" + d["session_id"], platform="web",
                               device="w:" + str(d.get("anonymous_id")), event=d["event"].strip().lower(),
                               sku=ctx.mapsku(sku) if sku else None, order=norm_oid(d.get("order_id")),
                               cid=norm_cid(d.get("customer_id")), ua=d.get("user_agent") or "",
                               ip=nz(d.get("ip"))))
    ctx.n_web_event_ids = len(web_ids)
    app_ids = set()
    app = []
    with open_text(os.path.join(data, "app_events.log.gz")) as f:
        for line in f:
            parts = line.rstrip("\n").split(" ")
            if len(parts) < 4 or parts[1] != "INFO":
                continue
            kv = {}
            for p in parts[3:]:
                if "=" in p:
                    k, v = p.split("=", 1)
                    kv[k] = v
            if not kv.get("dev") or not kv.get("evt") or not kv.get("eid"):
                continue
            if kv["eid"] in app_ids:
                continue
            app_ids.add(kv["eid"])
            ts = int(round(parse_offset(parts[0]) * 1000))
            platform = parts[2].split("/")[0].lower()
            uid = kv.get("uid")
            app.append(dict(src="app", eid=kv["eid"], ts=ts, session=None, platform=platform,
                            device="a:" + kv["dev"], event=kv["evt"].strip().lower(),
                            sku=ctx.mapsku(kv["sku"]) if kv.get("sku") else None, order=norm_oid(kv.get("order")),
                            cid=norm_cid(uid) if uid and uid != "-" else None, ua="", ip=None))
    ctx.n_app_event_ids = len(app_ids)
    # app sessionisation per device: new session when gap > 30 min
    by_dev = defaultdict(list)
    for e in app:
        by_dev[e["device"]].append(e)
    for dev, es in sorted(by_dev.items()):
        es.sort(key=lambda e: (e["ts"], e["eid"]))
        n = 0
        prev = None
        for e in es:
            if prev is not None and e["ts"] - prev > 30 * 60 * 1000:
                n += 1
            prev = e["ts"]
            e["session"] = f"{dev}#{n}"
    events.extend(app)
    # sessions
    sess = defaultdict(list)
    for e in events:
        sess[e["session"]].append(e)
    srows = []
    ctx.session_platform_conflicts = 0
    for sk, es in sess.items():
        es.sort(key=lambda e: e["ts"])
        bot = any(any(t in e["ua"].lower() for t in BOT_TOKENS) for e in es)
        office = any(e["ip"] and any(ipaddress.ip_address(e["ip"]) in n for n in OFFICE_NETS) for e in es)
        test = any(e["cid"] and person_of(ctx, e["cid"])[1] for e in es)
        plats = {e["platform"] for e in es}
        if len(plats) > 1:
            ctx.session_platform_conflicts += 1
        first, last = es[0]["ts"], es[-1]["ts"]
        lt = chi(first / 1000.0)
        srows.append((sk, es[0]["platform"], es[0]["src"], first, last, lt.date().isoformat(), lt.hour, len(es),
                      int(bot), int(office), int(test), int(bot or office or test)))
    db.execute("""CREATE TABLE sessions(skey TEXT PRIMARY KEY, platform TEXT, src TEXT, first_ms INT, last_ms INT,
        sdate TEXT, shour INT, n_events INT, bot INT, office INT, test INT, excluded INT)""")
    db.executemany(f"INSERT INTO sessions VALUES({','.join('?' * 12)})", srows)
    erows = []
    for e in events:
        lt = chi(e["ts"] / 1000.0)
        pid = person_of(ctx, e["cid"])[0] if e["cid"] else None
        erows.append((e["src"], e["eid"], e["ts"], lt.date().isoformat(), lt.strftime("%Y-%m-%d %H"), e["session"],
                      e["platform"], e["device"], e["event"], e["sku"], e["order"], e["cid"], pid))
    db.execute("""CREATE TABLE events(src TEXT, eid TEXT, ts INT, edate TEXT, ehour TEXT, skey TEXT, platform TEXT,
        device TEXT, event TEXT, sku TEXT, oid INT, cid TEXT, pid TEXT)""")
    db.executemany(f"INSERT INTO events VALUES({','.join('?' * 13)})", erows)
    db.execute("CREATE INDEX events_skey ON events(skey)")
    db.execute("""CREATE VIEW ev AS SELECT e.* FROM events e JOIN sessions s ON s.skey = e.skey
                  WHERE s.excluded = 0""")
    db.execute("CREATE VIEW ses AS SELECT * FROM sessions WHERE excluded = 0")


def parse_ticket_time(s):
    s = nz(s)
    if s is None:
        return None
    if "/" in s:
        naive = datetime.strptime(s, "%m/%d/%Y %H:%M")
    else:
        naive = datetime.strptime(s, "%Y-%m-%d %H:%M:%S")
    return local_to_epoch_checked(naive, NY, "ticket")


def load_tickets(ctx, data):
    raw = read_csv(os.path.join(data, "support_tickets.csv"))
    seen = set()
    rows = []
    ctx.ticket_noncust_testlike = 0
    for r in raw:
        key = tuple(r.values())
        if key in seen:
            continue
        seen.add(key)
        email = r["requester_email"].strip().lower()
        pid = ctx.email2pid.get(email)
        is_test = bool(pid and ctx.persons[pid]["is_test"])
        local, _, dom = email.rpartition("@")
        if pid is None and (dom in ("example.com", "example.net") or local.startswith("qa+")):
            ctx.ticket_noncust_testlike += 1
        created = parse_ticket_time(r["created_at"])
        fr = parse_ticket_time(r["first_response_at"])
        rs = parse_ticket_time(r["resolved_at"])
        csat = nz(r["csat_score"])
        rows.append((r["ticket_id"].strip(), created, rdate(created), email, pid, int(is_test),
                     r["channel"].strip().lower(), r["category"].strip().lower(), r["priority"].strip().lower(),
                     r["status"].strip().lower(), (fr - created) / 3600.0 if fr is not None else None,
                     (rs - created) / 3600.0 if rs is not None else None, float(csat) if csat else None))
    ctx.db.execute("""CREATE TABLE tickets_all(tid TEXT, created REAL, tdate TEXT, email TEXT, pid TEXT,
        is_test INT, channel TEXT, category TEXT, priority TEXT, status TEXT, frt REAL, res REAL, csat REAL)""")
    ctx.db.executemany(f"INSERT INTO tickets_all VALUES({','.join('?' * 13)})", rows)
    ctx.db.execute("CREATE VIEW tickets AS SELECT * FROM tickets_all WHERE category <> 'spam' AND is_test = 0")


def norm_month(s):
    s = s.strip()
    m = re.fullmatch(r"(\d{4})-(\d{1,2})", s)
    if m:
        return f"{int(m.group(1)):04d}-{int(m.group(2)):02d}"
    m = re.fullmatch(r"([A-Za-z]{3})[a-z]*\s+(\d{4})", s)
    if m:
        return f"{int(m.group(2)):04d}-{MONTHS[m.group(1).lower()]:02d}"
    raise ValueError(s)


def month_end(ym):
    y, m = map(int, ym.split("-"))
    nxt = date(y + (m == 12), m % 12 + 1, 1)
    return (nxt - timedelta(days=1)).isoformat()


def load_spend(ctx, data):
    best = {}
    for r in read_csv(os.path.join(data, "marketing_spend.csv")):
        key = (norm_month(r["month"]), norm_channel(r["channel"]), r["store"].strip().upper())
        ld = parse_utc(r["loaded_at"])
        if key not in best or ld > best[key][0]:
            best[key] = (ld, r)
    rows = []
    for (ym, ch, store), (_, r) in best.items():
        cur = r["currency"].strip().upper()
        sp = float(r["spend"])
        rows.append((ym, ch, store, cur, sp, to_usd(ctx, sp, cur, month_end(ym))))
    ctx.db.execute("CREATE TABLE spend(month TEXT, channel TEXT, store TEXT, currency TEXT, spend REAL, usd REAL)")
    ctx.db.executemany("INSERT INTO spend VALUES(?,?,?,?,?,?)", rows)


def build_person_orders(ctx):
    """first/second completed order per person (§10.2)."""
    db = ctx.db
    db.execute("""CREATE TABLE porders AS SELECT pid, oid, placed, odate,
        ROW_NUMBER() OVER (PARTITION BY pid ORDER BY placed, oid) AS rn
        FROM orders WHERE completed = 1""")
    db.execute("""CREATE TABLE first_order AS SELECT p1.pid, p1.oid, p1.odate AS first_date,
        p2.odate AS second_date FROM porders p1 LEFT JOIN porders p2 ON p2.pid = p1.pid AND p2.rn = 2
        WHERE p1.rn = 1""")


def load_all(ws):
    data = os.path.join(ws, "data")
    ctx = Ctx()
    ctx.db = sqlite3.connect(":memory:")
    ctx.unknown_cids = set()
    load_fx(ctx, data)
    ctx.db.create_function("usd", 3, lambda a, c, d: to_usd(ctx, a, c, d), deterministic=True)
    load_customers(ctx, data)
    load_skus(ctx, data)
    load_orders(ctx, data)
    load_refunds(ctx, data)
    load_subscriptions(ctx, data)
    load_clickstream(ctx, data)
    load_tickets(ctx, data)
    load_spend(ctx, data)
    build_person_orders(ctx)
    return ctx


# --------------------------------------------------------------------------------------------- questions
Q = {}


def q(*ids):
    def deco(fn):
        for i in ids:
            Q[i] = fn
        return fn
    return deco


def one(ctx, sql, *args):
    return ctx.db.execute(sql, args).fetchone()[0]


def allrows(ctx, sql, *args):
    return ctx.db.execute(sql, args).fetchall()


Y23 = ("2023-01-01", "2023-12-31")
Y24 = ("2024-01-01", "2024-12-31")
CO = "FROM orders WHERE completed = 1"


def gross_usd(ctx, d1, d2, extra=""):
    return one(ctx, f"SELECT COALESCE(SUM(gross_usd),0) {CO} AND odate BETWEEN ? AND ? {extra}", d1, d2)


def refunds_usd(ctx, d1, d2, extra=""):
    return one(ctx, f"""SELECT COALESCE(SUM(amount_usd),0) FROM refunds WHERE status='processed' AND is_test=0
                        AND rdate BETWEEN ? AND ? {extra}""", d1, d2)


def net_usd(ctx, d1, d2):
    return gross_usd(ctx, d1, d2) - refunds_usd(ctx, d1, d2)


# ---- data quality
@q("D01")
def _(ctx):
    return ctx.n_customer_ids_raw


@q("D02")
def _(ctx):
    return one(ctx, "SELECT COUNT(*) FROM customers WHERE test_acct = 1")


@q("D03")
def _(ctx):
    return one(ctx, "SELECT COUNT(*) FROM customers WHERE cid <> pid")


@q("D04")
def _(ctx):
    return one(ctx, "SELECT COUNT(*) FROM orders")


@q("D05")
def _(ctx):
    return one(ctx, "SELECT COUNT(*) FROM orders WHERE in_old = 1 AND in_new = 1")


@q("D06")
def _(ctx):
    return dict(allrows(ctx, "SELECT status, COUNT(*) FROM orders GROUP BY status"))


@q("D07")
def _(ctx):
    return one(ctx, f"SELECT COUNT(*) {CO} AND promo = 'SERVICE10'")


@q("D08")
def _(ctx):
    return one(ctx, "SELECT COUNT(*) FROM refunds WHERE status='processed' AND is_test=1")


@q("D09")
def _(ctx):
    return to_usd(ctx, 1000.0, "EUR", "2023-04-09")


@q("D10")
def _(ctx):
    return to_usd(ctx, 2500.0, "GBP", "2024-08-17")


@q("D11")
def _(ctx):
    return to_usd(ctx, 10000.0, "CAD", "2024-12-25")


@q("D12")
def _(ctx):
    return 1.0 / to_usd(ctx, 1.0, "AUD", "2024-07-01")


@q("D13")
def _(ctx):
    return len(ctx.raw_skus)


@q("D14")
def _(ctx):
    return ctx.n_web_event_ids


@q("D15")
def _(ctx):
    return ctx.n_app_event_ids


@q("D16")
def _(ctx):
    return len(ctx.subs_all)


# ---- customers
P = "FROM persons WHERE is_test = 0"


@q("C01")
def _(ctx):
    return one(ctx, f"SELECT COUNT(*) {P}")


@q("C02")
def _(ctx):
    return one(ctx, f"SELECT COUNT(*) {P} AND signup_date LIKE '2024-%'")


@q("C03")
def _(ctx):
    return one(ctx, f"SELECT COUNT(*) {P} AND signup_date LIKE '2023-%'")


@q("C04")
def _(ctx):
    return dict(allrows(ctx, f"SELECT country, COUNT(*) {P} AND signup_date LIKE '2024-%' GROUP BY country"))


@q("C05")
def _(ctx):
    return one(ctx, f"SELECT 100.0 * SUM(opt_in) / COUNT(*) {P}")


@q("C06")
def _(ctx):
    return dict(allrows(ctx, f"SELECT channel, COUNT(*) {P} AND signup_date LIKE '2024-%' GROUP BY channel"))


@q("C07")
def _(ctx):
    return one(ctx, f"SELECT COUNT(*) {P} AND pid NOT IN (SELECT pid {CO})")


@q("C08")
def _(ctx):
    return one(ctx, f"""SELECT COUNT(*) FROM (SELECT pid {CO} GROUP BY pid
        HAVING SUM(odate LIKE '2023-%') > 0 AND SUM(odate LIKE '2024-%') > 0)""")


@q("C09")
def _(ctx):
    return one(ctx, f"SELECT COUNT(*) {P} AND domain = 'thistlekettle.com'")


@q("C10")
def _(ctx):
    return one(ctx, f"SELECT pid {CO} GROUP BY pid ORDER BY COUNT(*) DESC, pid LIMIT 1")


@q("C11")
def _(ctx):
    return one(ctx, f"SELECT AVG(n) FROM (SELECT COUNT(*) n {CO} AND odate LIKE '2024-%' GROUP BY pid)")


@q("C12")
def _(ctx):
    return one(ctx, f"""SELECT COUNT(*) {P} AND channel = 'legacy_import'
        AND pid IN (SELECT pid {CO} AND odate LIKE '2023-%')""")


@q("C13")
def _(ctx):
    rows = allrows(ctx, """SELECT p.signup_date, f.first_date FROM persons p JOIN first_order f ON f.pid = p.pid
        WHERE p.is_test = 0 AND p.signup_date LIKE '2024-%'""")
    return statistics.fmean(days_between(a, b) for a, b in rows)


@q("C14")
def _(ctx):
    return one(ctx, f"SELECT COUNT(*) {P} AND n_ids > 1")


@q("C15")
def _(ctx):
    return one(ctx, f"""SELECT country {P} AND signup_date LIKE '2023-%' GROUP BY country HAVING COUNT(*) >= 100
        ORDER BY 1.0 * SUM(opt_in) / COUNT(*) DESC, country LIMIT 1""")


# ---- orders
@q("R01")
def _(ctx):
    return one(ctx, f"SELECT COUNT(*) {CO} AND odate LIKE '2023-%'")


@q("R02")
def _(ctx):
    return one(ctx, f"SELECT COUNT(*) {CO} AND odate LIKE '2024-%'")


@q("R03")
def _(ctx):
    return gross_usd(ctx, *Y23)


@q("R04")
def _(ctx):
    return gross_usd(ctx, *Y24)


def quarters(ctx, y):
    qs = {"Q1": ("01-01", "03-31"), "Q2": ("04-01", "06-30"), "Q3": ("07-01", "09-30"), "Q4": ("10-01", "12-31")}
    return {k: gross_usd(ctx, f"{y}-{a}", f"{y}-{b}") for k, (a, b) in qs.items()}


@q("R05")
def _(ctx):
    return quarters(ctx, 2024)


@q("R06")
def _(ctx):
    return quarters(ctx, 2023)


@q("R07")
def _(ctx):
    return net_usd(ctx, *Y24)


@q("R08")
def _(ctx):
    return net_usd(ctx, *Y23)


@q("R09")
def _(ctx):
    return one(ctx, f"SELECT SUM(gross_usd) / COUNT(*) {CO} AND odate LIKE '2024-%'")


@q("R10")
def _(ctx):
    return one(ctx, f"SELECT SUM(gross_usd) / COUNT(*) {CO} AND odate LIKE '2023-%' AND channel <> 'subscription'")


STORES = ["US", "CA", "UK", "EU", "AU"]


@q("R11")
def _(ctx):
    d = dict(allrows(ctx, f"SELECT store, SUM(gross) / 100.0 {CO} AND odate LIKE '2024-%' GROUP BY store"))
    return {s: d.get(s, 0.0) for s in STORES}


@q("R12")
def _(ctx):
    d = dict(allrows(ctx, f"SELECT store, SUM(gross_usd) {CO} AND odate LIKE '2024-%' GROUP BY store"))
    return {s: d.get(s, 0.0) for s in STORES}


@q("R13")
def _(ctx):
    return one(ctx, f"SELECT odate {CO} AND odate LIKE '2024-%' GROUP BY odate ORDER BY COUNT(*) DESC, odate LIMIT 1")


@q("R14")
def _(ctx):
    return one(ctx, f"""SELECT odate {CO} AND odate LIKE '2023-%' AND channel <> 'subscription'
        GROUP BY odate ORDER BY COUNT(*) DESC, odate LIMIT 1""")


@q("R15")
def _(ctx):
    return gross_usd(ctx, "2024-11-29", "2024-11-29")


@q("R16")
def _(ctx):
    return one(ctx, f"SELECT COUNT(*) {CO} AND odate = '2024-01-01'")


@q("R17")
def _(ctx):
    return one(ctx, f"SELECT COUNT(*) {CO} AND odate = '2023-12-31'")


@q("R18")
def _(ctx):
    return one(ctx, f"SELECT SUM(disc_usd) {CO} AND odate LIKE '2024-%'")


@q("R19")
def _(ctx):
    return [r[0] for r in allrows(ctx, f"""SELECT promo {CO} AND odate LIKE '2024-%' AND promo IS NOT NULL
        GROUP BY promo ORDER BY COUNT(*) DESC, promo LIMIT 5""")]


@q("R20")
def _(ctx):
    return one(ctx, f"SELECT COUNT(*) {CO} AND odate LIKE '2023-%' AND promo = 'WELCOME10'")


@q("R21")
def _(ctx):
    return one(ctx, f"SELECT COUNT(DISTINCT promo) {CO} AND odate LIKE '2024-%' AND promo LIKE 'REF-%'")


@q("R22")
def _(ctx):
    return one(ctx, f"SELECT 100.0 * SUM(promo IS NOT NULL) / COUNT(*) {CO} AND odate LIKE '2024-%'")


@q("R23")
def _(ctx):
    return one(ctx, """SELECT 100.0 * SUM(status = 'cancelled') / COUNT(*) FROM orders
        WHERE is_test = 0 AND odate LIKE '2024-%'""")


@q("R24")
def _(ctx):
    return one(ctx, "SELECT COUNT(*) FROM orders WHERE is_test = 0 AND odate LIKE '2024-%' AND status='payment_failed'")


@q("R25")
def _(ctx):
    return one(ctx, f"""SELECT 100.0 * SUM(CASE WHEN channel IN ('ios','android') THEN gross_usd ELSE 0 END)
        / SUM(gross_usd) {CO} AND odate LIKE '2024-%'""")


@q("R26")
def _(ctx):
    d = dict(allrows(ctx, f"SELECT channel, COUNT(*) {CO} AND odate LIKE '2024-%' GROUP BY channel"))
    return {k: d.get(k, 0) for k in ("web", "ios", "android", "subscription")}


@q("R27")
def _(ctx):
    return median(r[0] for r in allrows(ctx, f"""SELECT gross_usd {CO} AND odate LIKE '2024-%'
        AND channel <> 'subscription'"""))


@q("R28")
def _(ctx):
    return one(ctx, f"SELECT SUM(ship_usd) {CO} AND odate LIKE '2024-%'")


@q("R29")
def _(ctx):
    return one(ctx, f"SELECT AVG(units) {CO} AND odate LIKE '2023-%' AND channel <> 'subscription'")


@q("R30")
def _(ctx):
    return one(ctx, f"SELECT COUNT(*) {CO} AND odate LIKE '2024-%' AND channel <> 'subscription' AND shipping = 0")


@q("R31")
def _(ctx):
    return gross_usd(ctx, "2024-12-16", "2024-12-22")


@q("R32")
def _(ctx):
    return one(ctx, f"""SELECT ohour {CO} AND odate LIKE '2024-%' AND channel <> 'subscription'
        GROUP BY ohour ORDER BY COUNT(*) DESC, ohour LIMIT 1""")


@q("R33")
def _(ctx):
    return one(ctx, f"""SELECT weekday {CO} AND odate LIKE '2023-%' GROUP BY weekday
        ORDER BY SUM(gross_usd) DESC LIMIT 1""")


@q("R34")
def _(ctx):
    n, o = gross_usd(ctx, "2024-11-01", "2024-11-30"), gross_usd(ctx, "2024-10-01", "2024-10-31")
    return (n - o) / o * 100


@q("R35")
def _(ctx):
    a, b = gross_usd(ctx, *Y24), gross_usd(ctx, *Y23)
    return (a - b) / b * 100


@q("R36")
def _(ctx):
    return one(ctx, f"SELECT SUM(gross) / 100.0 {CO} AND store='UK' AND odate BETWEEN '2023-10-01' AND '2023-12-31'")


@q("R37")
def _(ctx):
    return one(ctx, f"SELECT SUM(tax_usd) {CO} AND store='US' AND odate LIKE '2024-%'")


@q("R38")
def _(ctx):
    return "TK-%d" % one(ctx, f"SELECT oid {CO} AND odate LIKE '2024-%' ORDER BY gross_usd DESC, oid LIMIT 1")


@q("R39")
def _(ctx):
    return one(ctx, f"""SELECT COUNT(*) FROM orders WHERE is_test = 1
        AND status IN ({','.join(repr(s) for s in sorted(COMPLETED))})""")


@q("R40")
def _(ctx):
    g = dict(allrows(ctx, f"SELECT store, SUM(gross_usd) {CO} AND odate LIKE '2024-%' GROUP BY store"))
    r = dict(allrows(ctx, """SELECT store, SUM(amount_usd) FROM refunds WHERE status='processed' AND is_test=0
        AND rdate LIKE '2024-%' GROUP BY store"""))
    return {s: g.get(s, 0.0) - r.get(s, 0.0) for s in STORES}


@q("R41")
def _(ctx):
    return gross_usd(ctx, "2024-11-01", "2024-11-30")


@q("R42")
def _(ctx):
    return gross_usd(ctx, "2023-02-01", "2023-02-28")


@q("R43")
def _(ctx):
    return gross_usd(ctx, "2024-07-01", "2024-07-31")


@q("R44")
def _(ctx):
    return one(ctx, f"SELECT COUNT(*) {CO} AND odate BETWEEN '2023-11-24' AND '2023-11-27' AND promo = 'BFCM25'")


@q("R45")
def _(ctx):
    return one(ctx, f"SELECT SUM(gross) / 100.0 {CO} AND store = 'AU' AND odate LIKE '2024-01-%'")


# ---- products
CL = "FROM lines l JOIN orders o ON o.oid = l.oid WHERE o.completed = 1"


def units(ctx, sku, d1, d2, extra=""):
    return one(ctx, f"SELECT COALESCE(SUM(l.qty),0) {CL} AND l.sku = ? AND o.odate BETWEEN ? AND ? {extra}",
               sku, d1, d2)


CATS = ["Coffee", "Tea", "Equipment", "Gifts", "Subscription"]


@q("P01")
def _(ctx):
    return [r[0] for r in allrows(ctx, f"""SELECT l.sku {CL} AND o.odate LIKE '2024-%' GROUP BY l.sku
        ORDER BY SUM(l.qty) DESC, l.sku LIMIT 10""")]


@q("P02")
def _(ctx):
    return units(ctx, "COF-HOUSE-BLEND-250", *Y23)


@q("P03")
def _(ctx):
    return units(ctx, "TEA-EARLGREY-100", *Y23)


@q("P04")
def _(ctx):
    return units(ctx, "EQ-KETTLE-GOOSE", "2023-01-01", "2024-12-31")


@q("P05")
def _(ctx):
    d = dict(allrows(ctx, f"SELECT l.category, SUM(l.line_usd) {CL} AND o.odate LIKE '2024-%' GROUP BY l.category"))
    return {c: d.get(c, 0.0) for c in CATS}


@q("P06")
def _(ctx):
    g = gross_usd(ctx, *Y24)
    cogs = one(ctx, f"SELECT SUM(l.cogs) {CL} AND o.odate LIKE '2024-%'")
    return (g - cogs) / g * 100


@q("P07")
def _(ctx):
    return one(ctx, f"SELECT SUM(l.cogs) {CL} AND o.odate LIKE '2023-%'")


@q("P08")
def _(ctx):
    return one(ctx, f"SELECT COUNT(DISTINCT l.sku) {CL} AND o.odate LIKE '2024-%'")


@q("P09")
def _(ctx):
    return one(ctx, f"""SELECT a.sku || '|' || b.sku FROM (SELECT DISTINCT l.oid, l.sku {CL}
          AND o.odate LIKE '2024-%' AND o.channel <> 'subscription') a
        JOIN (SELECT DISTINCT l.oid, l.sku {CL} AND o.odate LIKE '2024-%' AND o.channel <> 'subscription') b
          ON a.oid = b.oid AND a.sku < b.sku
        GROUP BY a.sku, b.sku ORDER BY COUNT(*) DESC, a.sku || '|' || b.sku LIMIT 1""")


@q("P10")
def _(ctx):
    return one(ctx, f"""SELECT COUNT(*) FROM (SELECT l.oid {CL} AND o.odate LIKE '2024-%'
        GROUP BY l.oid HAVING SUM(l.sku='EQ-DRIPPER-V60') > 0 AND SUM(l.sku='EQ-FILTERS-100') > 0)""")


@q("P11")
def _(ctx):
    launch = ctx.products["COF-HON-MAR-250"]["launch"]
    end = (date.fromisoformat(launch) + timedelta(days=29)).isoformat()
    return units(ctx, "COF-HON-MAR-250", launch, end)


@q("P12")
def _(ctx):
    return one(ctx, f"""SELECT l.sku {CL} AND o.odate BETWEEN '2024-10-01' AND '2024-12-31'
        AND l.category <> 'Subscription' GROUP BY l.sku ORDER BY SUM(l.line_usd) DESC, l.sku LIMIT 1""")


@q("P13")
def _(ctx):
    return one(ctx, f"""SELECT 100.0 * SUM(CASE WHEN l.category='Gifts' THEN l.line_usd ELSE 0 END) / SUM(l.line_usd)
        {CL} AND o.odate LIKE '2024-12-%'""")


@q("P14")
def _(ctx):
    return one(ctx, f"SELECT SUM(l.line_usd) / SUM(l.qty) {CL} AND o.odate LIKE '2024-%' AND l.sku='TEA-MATCHA-CER-30'")


@q("P15")
def _(ctx):
    return units(ctx, "COF-PER-CAJ-250", *Y24)


@q("P16")
def _(ctx):
    return one(ctx, f"SELECT COUNT(DISTINCT l.oid) {CL} AND o.odate LIKE '2024-%' AND l.category = 'Equipment'")


@q("P17")
def _(ctx):
    return dict(allrows(ctx, f"""SELECT l.category, SUM(l.qty) {CL} AND o.odate LIKE '2023-%' GROUP BY l.category
        HAVING SUM(l.qty) > 0"""))


@q("P18")
def _(ctx):
    return units(ctx, "COF-BLD-HOL-250", "2024-11-01", "2024-12-31")


@q("P19")
def _(ctx):
    d = {r[0]: (r[1] - r[2]) / r[1] * 100 for r in allrows(
        ctx, f"SELECT l.category, SUM(l.line_usd), SUM(l.cogs) {CL} AND o.odate LIKE '2024-%' GROUP BY l.category")}
    return {c: d.get(c) for c in CATS}


@q("P20")
def _(ctx):
    return units(ctx, "COF-BLD-ESP5-250", "2023-04-01", "2023-06-30", "AND o.channel <> 'subscription'")


@q("P21")
def _(ctx):
    return units(ctx, "GFT-DISCOVERY-BOX", *Y24)


# ---- refunds
PR = "FROM refunds WHERE status = 'processed' AND is_test = 0"


@q("F01")
def _(ctx):
    return refunds_usd(ctx, *Y24)


@q("F02")
def _(ctx):
    return refunds_usd(ctx, *Y23)


@q("F03")
def _(ctx):
    return one(ctx, f"SELECT COUNT(*) {PR} AND type = 'refund' AND rdate LIKE '2024-%'")


@q("F04")
def _(ctx):
    return one(ctx, f"SELECT COUNT(*) {PR} AND type = 'chargeback'")


@q("F05")
def _(ctx):
    return 15.0 * one(ctx, f"SELECT COUNT(*) {PR} AND type = 'chargeback' AND rdate LIKE '2024-%'")


@q("F06")
def _(ctx):
    return refunds_usd(ctx, *Y24) / gross_usd(ctx, *Y24) * 100


@q("F07")
def _(ctx):
    return one(ctx, f"SELECT reason {PR} AND type = 'refund' GROUP BY reason ORDER BY COUNT(*) DESC, reason LIMIT 1")


@q("F08")
def _(ctx):
    return dict(allrows(ctx, f"SELECT reason, SUM(amount_usd) {PR} AND rdate LIKE '2024-%' GROUP BY reason"))


@q("F09")
def _(ctx):
    return one(ctx, f"""SELECT COUNT(*) FROM orders o JOIN (SELECT oid, SUM(amount) amt {PR} GROUP BY oid) r
        ON r.oid = o.oid WHERE o.completed = 1 AND r.amt >= o.gross""")


@q("F10")
def _(ctx):
    rows = allrows(ctx, f"""SELECT o.odate, r.rdate FROM refunds r JOIN orders o ON o.oid = r.oid
        WHERE r.status='processed' AND r.is_test = 0 AND r.type='refund' AND r.rdate LIKE '2024-%'""")
    return median(days_between(a, b) for a, b in rows)


@q("F11")
def _(ctx):
    return one(ctx, "SELECT COUNT(*) FROM refunds WHERE status = 'pending' AND is_test = 0")


@q("F12")
def _(ctx):
    return one(ctx, "SELECT COUNT(*) FROM refunds WHERE status='reversed' AND type='chargeback' AND is_test = 0")


@q("F13")
def _(ctx):
    g = one(ctx, f"SELECT SUM(gross) / 100.0 {CO} AND store = 'CA' AND odate LIKE '2024-%'")
    r = one(ctx, f"SELECT COALESCE(SUM(amount),0) / 100.0 {PR} AND store = 'CA' AND rdate LIKE '2024-%'")
    return g - r


@q("F14")
def _(ctx):
    return one(ctx, f"""SELECT SUM(r.amount_usd) FROM refunds r JOIN orders o ON o.oid = r.oid
        WHERE r.status='processed' AND r.is_test=0 AND r.rdate LIKE '2024-%' AND o.odate LIKE '2023-%'""")


@q("F15")
def _(ctx):
    return one(ctx, "SELECT COUNT(*) FROM refunds WHERE status = 'failed' AND is_test = 0")


@q("F16")
def _(ctx):
    return net_usd(ctx, "2024-01-01", "2024-03-31")


@q("F17")
def _(ctx):
    return one(ctx, f"""SELECT 100.0 * SUM(oid IN (SELECT oid {PR} AND type='refund')) / COUNT(*) FROM
        (SELECT DISTINCT l.oid {CL} AND o.odate LIKE '2024-%' AND l.category = 'Equipment')""")


@q("F18")
def _(ctx):
    g = dict(allrows(ctx, f"SELECT store, SUM(gross_usd) {CO} AND odate LIKE '2024-%' GROUP BY store"))
    r = dict(allrows(ctx, f"SELECT store, SUM(amount_usd) {PR} AND rdate LIKE '2024-%' GROUP BY store"))
    return max(STORES, key=lambda s: r.get(s, 0.0) / g[s])


# ---- subscriptions
def active_at(ctx, d):
    T = end_of_day_epoch(d)
    return [(s, st) for s in ctx.subs.values() for st in [sub_state(s, T)] if st["active"]]


def mrr(ctx, d, currency=None, convert=True):
    tot = 0.0
    for s, st in active_at(ctx, d):
        if currency and s["currency"] != currency:
            continue
        price = plan_price(ctx, st["plan"], s["currency"], d)
        tot += to_usd(ctx, price, s["currency"], d) if convert else price
    return tot


def churn_events(ctx):
    """(sub, churn_date, effective_ts, cancel_event) for non-test subs."""
    out = []
    for s in ctx.subs.values():
        cs = [e for e in s["events"] if e["type"] == "cancelled" and e["eff"] is not None]
        if cs:
            e = min(cs, key=lambda e: e["eff"])
            out.append((s, rdate(e["eff"]), e["eff"], e))
    return out


@q("S01")
def _(ctx):
    return len(active_at(ctx, "2023-12-31"))


@q("S02")
def _(ctx):
    return len(active_at(ctx, "2024-12-31"))


@q("S03")
def _(ctx):
    return mrr(ctx, "2024-06-30")


@q("S04")
def _(ctx):
    return mrr(ctx, "2024-12-31")


@q("S05")
def _(ctx):
    return mrr(ctx, "2023-12-31")


@q("S06")
def _(ctx):
    T = end_of_day_epoch("2024-12-31")
    return sum(1 for s in ctx.subs.values() for st in [sub_state(s, T)]
               if st["started"] and not st["cancelled"] and st["paused"])


@q("S07")
def _(ctx):
    c = Counter(st["plan"] for _, st in active_at(ctx, "2024-12-31"))
    return {k: c.get(k, 0) for k in PLAN_RANK}


@q("S08")
def _(ctx):
    return sum(1 for s in ctx.subs.values() if s["started"] and rdate(s["started"]["ts"]).startswith("2024"))


@q("S09")
def _(ctx):
    return sum(1 for _, d, _, _ in churn_events(ctx) if d.startswith("2024"))


@q("S10")
def _(ctx):
    n = sum(1 for _, d, _, _ in churn_events(ctx) if d.startswith("2024-11"))
    return pct(n, len(active_at(ctx, "2024-10-31")))


def plan_changes(ctx):
    out = []
    for s in ctx.subs.values():
        for e in s["events"]:
            if e["type"] != "plan_changed":
                continue
            prev = [x for x in s["events"] if x["type"] in ("started", "plan_changed") and x["ts"] < e["ts"]]
            if not prev:
                continue
            out.append((rdate(e["ts"]), PLAN_RANK[e["plan"]] - PLAN_RANK[prev[-1]["plan"]]))
    return out


@q("S11")
def _(ctx):
    return sum(1 for d, diff in plan_changes(ctx) if d.startswith("2024") and diff > 0)


@q("S12")
def _(ctx):
    return sum(1 for d, diff in plan_changes(ctx) if d.startswith("2024") and diff < 0)


@q("S13")
def _(ctx):
    xs = [(eff - s["started"]["ts"]) / 86400.0 for s, d, eff, _ in churn_events(ctx) if d.startswith("2024")]
    return statistics.fmean(xs)


@q("S14")
def _(ctx):
    return gross_usd(ctx, *Y23, "AND channel = 'subscription'")


@q("S15")
def _(ctx):
    n = 0
    for s in ctx.subs.values():
        if any(e["type"] == "cancelled" and rdate(e["ts"]).startswith("2024") and e["eff"] is not None
               and rdate(e["eff"]) >= "2025-01-01" for e in s["events"]):
            n += 1
    return n


@q("S16")
def _(ctx):
    sub_pids = {s["pid"] for s in ctx.subs.values() if s["pid"]}
    buyers = {r[0] for r in allrows(ctx, f"SELECT DISTINCT pid {CO} AND odate LIKE '2024-%' AND channel <> 'subscription'")}
    return len(sub_pids & buyers)


@q("S17")
def _(ctx):
    return dict(Counter(s["currency"] for s, _ in active_at(ctx, "2024-12-31")))


@q("S18")
def _(ctx):
    return mrr(ctx, "2024-12-31", currency="CAD", convert=False)


@q("S19")
def _(ctx):
    started23 = [s for s in ctx.subs.values() if s["started"] and rdate(s["started"]["ts"]).startswith("2023")]
    T = end_of_day_epoch("2024-12-31")
    return pct(sum(1 for s in started23 if sub_state(s, T)["active"]), len(started23))


@q("S20")
def _(ctx):
    return sum(1 for s in ctx.subs.values()
               if any(e["type"] == "paused" and rdate(e["ts"]).startswith("2024") for e in s["events"]))


@q("S21")
def _(ctx):
    return mrr(ctx, "2024-03-31")


@q("S22")
def _(ctx):
    return len(active_at(ctx, "2024-04-30"))


@q("S23")
def _(ctx):
    return one(ctx, f"SELECT COUNT(*) {CO} AND odate LIKE '2024-%' AND channel = 'subscription'")


# ---- clickstream
NOV = "LIKE '2024-11-%'"
PLATS = ["web", "ios", "android"]


@q("W01")
def _(ctx):
    return one(ctx, f"SELECT COUNT(*) FROM ses WHERE sdate {NOV}")


@q("W02")
def _(ctx):
    d = dict(allrows(ctx, f"SELECT platform, COUNT(*) FROM ses WHERE sdate {NOV} GROUP BY platform"))
    return {p: d.get(p, 0) for p in PLATS}


def conv_sql(where=""):
    return f"""SELECT 100.0 * SUM(skey IN (SELECT skey FROM events WHERE event='purchase')) / COUNT(*)
        FROM ses WHERE sdate {NOV} {where}"""


@q("W03")
def _(ctx):
    return one(ctx, conv_sql())


@q("W04")
def _(ctx):
    return {p: one(ctx, conv_sql("AND platform = ?"), p) for p in PLATS}


@q("W05")
def _(ctx):
    return {st: one(ctx, f"""SELECT COUNT(*) FROM ses WHERE sdate {NOV}
        AND skey IN (SELECT skey FROM events WHERE event = ?)""", st)
            for st in ("product_view", "add_to_cart", "begin_checkout", "purchase")}


@q("W06")
def _(ctx):
    return one(ctx, f"SELECT COUNT(*) FROM sessions WHERE src='web' AND sdate {NOV} AND excluded = 1")


@q("W07")
def _(ctx):
    return one(ctx, f"SELECT COUNT(*) FROM sessions WHERE src='web' AND sdate {NOV} AND bot = 1")


@q("W08")
def _(ctx):
    return one(ctx, "SELECT COUNT(DISTINCT device) FROM ev WHERE edate = '2024-11-29'")


@q("W09")
def _(ctx):
    return one(ctx, "SELECT COUNT(*) FROM ev WHERE ehour = '2024-11-03 01'")


@q("W10")
def _(ctx):
    return one(ctx, f"SELECT COUNT(*) FROM ev WHERE edate {NOV}")


@q("W11")
def _(ctx):
    return one(ctx, f"""SELECT sku FROM ev WHERE edate {NOV} AND event='product_view' AND sku IS NOT NULL
        GROUP BY sku ORDER BY COUNT(*) DESC, sku LIMIT 1""")


@q("W12")
def _(ctx):
    return one(ctx, f"SELECT COUNT(*) FROM ev WHERE edate {NOV} AND event='product_view' AND sku='TEA-MATCHA-CER-30'")


@q("W13")
def _(ctx):
    return median((r[0] - r[1]) / 1000.0 for r in allrows(
        ctx, f"SELECT last_ms, first_ms FROM ses WHERE sdate {NOV} AND platform IN ('ios','android')"))


@q("W14")
def _(ctx):
    return one(ctx, f"SELECT AVG(n_events) FROM ses WHERE sdate {NOV}")


@q("W15")
def _(ctx):
    return one(ctx, f"SELECT COUNT(DISTINCT pid) FROM ev WHERE edate {NOV} AND pid IS NOT NULL")


@q("W16")
def _(ctx):
    return one(ctx, f"""SELECT COUNT(*) FROM ev WHERE edate {NOV} AND event='purchase'
        AND oid IN (SELECT oid FROM orders WHERE completed = 1)""")


@q("W17")
def _(ctx):
    return one(ctx, f"""SELECT 100.0 * SUM(oid IN (SELECT oid FROM ev WHERE event='purchase' AND oid IS NOT NULL))
        / COUNT(*) {CO} AND odate {NOV} AND channel IN ('web','ios','android')""")


@q("W18")
def _(ctx):
    return one(ctx, """SELECT shour FROM ses WHERE sdate = '2024-11-29' GROUP BY shour
        ORDER BY COUNT(*) DESC, shour LIMIT 1""")


@q("W19")
def _(ctx):
    return one(ctx, f"SELECT COUNT(*) FROM ev WHERE edate {NOV} AND event='add_to_cart' AND src='app'")


@q("W20")
def _(ctx):
    return one(ctx, "SELECT COUNT(*) FROM ses WHERE sdate = '2024-11-03'")


@q("W21")
def _(ctx):
    return one(ctx, f"SELECT AVG((last_ms - first_ms) / 60000.0) FROM ses WHERE sdate {NOV} AND platform='web'")


@q("W22")
def _(ctx):
    return one(ctx, f"""SELECT COUNT(DISTINCT e.device) FROM events e JOIN ses s ON s.skey = e.skey
        WHERE s.sdate {NOV} AND s.platform = 'web'""")


# ---- support
T24 = "FROM tickets WHERE tdate LIKE '2024-%'"


@q("T01")
def _(ctx):
    return one(ctx, f"SELECT COUNT(*) {T24}")


@q("T02")
def _(ctx):
    return one(ctx, "SELECT COUNT(*) FROM tickets WHERE tdate LIKE '2023-%'")


@q("T03")
def _(ctx):
    return {p: median(r[0] for r in allrows(ctx, f"SELECT frt {T24} AND priority = ? AND frt IS NOT NULL", p))
            for p in ("low", "normal", "high", "urgent")}


@q("T04")
def _(ctx):
    return one(ctx, "SELECT AVG(frt) FROM tickets WHERE tdate LIKE '2024-11-%' AND frt IS NOT NULL")


@q("T05")
def _(ctx):
    return one(ctx, f"SELECT 100.0 * SUM(res <= 24.0) / COUNT(*) {T24} AND res IS NOT NULL")


@q("T06")
def _(ctx):
    return {c: one(ctx, f"SELECT AVG(csat) {T24} AND channel = ? AND csat IS NOT NULL", c)
            for c in ("email", "chat", "web_form", "phone")}


@q("T07")
def _(ctx):
    return one(ctx, "SELECT AVG(csat) FROM tickets WHERE tdate LIKE '2023-%' AND csat IS NOT NULL")


@q("T08")
def _(ctx):
    return one(ctx, """SELECT COUNT(*) FROM (SELECT pid FROM tickets WHERE pid IS NOT NULL GROUP BY pid
        HAVING COUNT(*) >= 3)""")


@q("T09")
def _(ctx):
    return one(ctx, "SELECT COUNT(*) FROM tickets WHERE pid IS NULL")


@q("T10")
def _(ctx):
    return one(ctx, "SELECT COUNT(DISTINCT tid) FROM tickets_all WHERE category = 'spam'")


@q("T11")
def _(ctx):
    return one(ctx, f"SELECT COUNT(*) {T24}") / one(ctx, f"SELECT COUNT(*) {CO} AND odate LIKE '2024-%'") * 1000


@q("T12")
def _(ctx):
    return dict(allrows(ctx, f"SELECT category, COUNT(*) {T24} GROUP BY category"))


@q("T13")
def _(ctx):
    return one(ctx, "SELECT COUNT(*) FROM tickets WHERE frt IS NULL")


@q("T14")
def _(ctx):
    return one(ctx, f"SELECT AVG(res) {T24} AND priority = 'urgent' AND res IS NOT NULL")


@q("T15")
def _(ctx):
    return one(ctx, f"SELECT COUNT(DISTINCT pid) {T24} AND pid IS NOT NULL")


@q("T16")
def _(ctx):
    return one(ctx, f"""SELECT 100.0 * SUM(pid IN (SELECT pid {PR} AND type='refund' AND rdate LIKE '2024-%'
        AND pid IS NOT NULL)) / COUNT(*) FROM (SELECT DISTINCT pid {T24} AND pid IS NOT NULL)""")


@q("T17")
def _(ctx):
    return median(r[0] for r in allrows(ctx, """SELECT frt FROM tickets
        WHERE tdate IN ('2024-11-02','2024-11-03') AND frt IS NOT NULL"""))


@q("T18")
def _(ctx):
    return one(ctx, "SELECT COUNT(*) FROM tickets WHERE tdate = '2024-01-01'")


@q("T19")
def _(ctx):
    return median(r[0] for r in allrows(ctx, "SELECT frt FROM tickets WHERE tdate LIKE '2024-03-%' AND frt IS NOT NULL"))


# ---- marketing
PAID = ("paid_search", "paid_social", "affiliate", "email")


def spend(ctx, y, channel=None, extra=""):
    if channel:
        return one(ctx, f"SELECT COALESCE(SUM(usd),0) FROM spend WHERE month LIKE ? AND channel = ? {extra}",
                   f"{y}-%", channel)
    return one(ctx, f"SELECT COALESCE(SUM(usd),0) FROM spend WHERE month LIKE ? {extra}", f"{y}-%")


def new_customers(ctx, y, channel=None):
    sql = """SELECT COUNT(*) FROM first_order f JOIN persons p ON p.pid = f.pid
             WHERE p.is_test = 0 AND f.first_date LIKE ?"""
    if channel:
        return one(ctx, sql + " AND p.channel = ?", f"{y}-%", channel)
    return one(ctx, sql, f"{y}-%")


def cac(ctx, ch, y):
    return spend(ctx, y, ch) / new_customers(ctx, y, ch)


@q("M01")
def _(ctx):
    return spend(ctx, 2024)


@q("M02")
def _(ctx):
    return {c: spend(ctx, 2023, c) for c in PAID}


@q("M03")
def _(ctx):
    return new_customers(ctx, 2024)


@q("M04")
def _(ctx):
    return dict(allrows(ctx, """SELECT p.channel, COUNT(*) FROM first_order f JOIN persons p ON p.pid = f.pid
        WHERE p.is_test = 0 AND f.first_date LIKE '2024-%' GROUP BY p.channel"""))


@q("M05")
def _(ctx):
    return cac(ctx, "paid_search", 2024)


@q("M06")
def _(ctx):
    return cac(ctx, "paid_social", 2024)


@q("M07")
def _(ctx):
    return cac(ctx, "affiliate", 2023)


@q("M08")
def _(ctx):
    return cac(ctx, "email", 2024)


@q("M09")
def _(ctx):
    return cac(ctx, "paid_social", 2023)


@q("M10")
def _(ctx):
    return spend(ctx, 2024) / sum(new_customers(ctx, 2024, c) for c in PAID)


@q("M11")
def _(ctx):
    return one(ctx, f"SELECT 100.0 * SUM(n >= 2) / COUNT(*) FROM (SELECT COUNT(*) n {CO} AND odate LIKE '2024-%' GROUP BY pid)")


@q("M12")
def _(ctx):
    rows = allrows(ctx, "SELECT first_date, second_date FROM first_order WHERE first_date BETWEEN '2023-01-01' AND '2023-03-31'")
    return pct(sum(1 for a, b in rows if b is not None and days_between(a, b) <= 90), len(rows))


@q("M13")
def _(ctx):
    return one(ctx, f"""SELECT 100.0 * SUM(pid IN (SELECT pid {CO} AND odate LIKE '2024-%')) / COUNT(*)
        FROM first_order WHERE first_date LIKE '2023-%'""")


@q("M14")
def _(ctx):
    coh = "(SELECT pid FROM first_order WHERE first_date LIKE '2023-%')"
    n = one(ctx, f"SELECT COUNT(*) FROM {coh}")
    g = one(ctx, f"SELECT SUM(gross_usd) {CO} AND odate BETWEEN '2023-01-01' AND '2024-12-31' AND pid IN {coh}")
    r = one(ctx, f"SELECT COALESCE(SUM(amount_usd),0) {PR} AND pid IN {coh}")
    return (g - r) / n


@q("M15")
def _(ctx):
    return [r[0] for r in allrows(ctx, f"""SELECT pid {CO} AND odate LIKE '2024-%' GROUP BY pid
        ORDER BY SUM(gross_usd) DESC, pid LIMIT 10""")]


@q("M16")
def _(ctx):
    return one(ctx, f"SELECT COUNT(*) FROM (SELECT pid {CO} AND odate LIKE '2024-%' GROUP BY pid HAVING COUNT(*) >= 5)")


@q("M17")
def _(ctx):
    return one(ctx, f"""SELECT COUNT(*) FROM (SELECT pid {CO} GROUP BY pid
        HAVING COUNT(*) >= 2 AND MAX(odate) < '2024-07-01')""")


@q("M18")
def _(ctx):
    rows = allrows(ctx, "SELECT first_date, second_date FROM first_order WHERE second_date IS NOT NULL")
    return statistics.fmean(days_between(a, b) for a, b in rows)


@q("M19")
def _(ctx):
    new = gross_usd(ctx, *Y24, "AND pid IN (SELECT pid FROM first_order WHERE first_date LIKE '2024-%')")
    return new / gross_usd(ctx, *Y24) * 100


@q("M20")
def _(ctx):
    return one(ctx, f"""SELECT p.country FROM orders o JOIN persons p ON p.pid = o.pid
        WHERE o.completed = 1 AND o.odate LIKE '2024-%' AND o.channel <> 'subscription'
        GROUP BY p.country HAVING COUNT(*) >= 200 ORDER BY SUM(o.gross_usd) / COUNT(*) DESC LIMIT 1""")


@q("M21")
def _(ctx):
    return one(ctx, "SELECT SUM(usd) FROM spend WHERE store = 'UK' AND month BETWEEN '2024-10' AND '2024-12'")


# --------------------------------------------------------------------------------------------- output
def round_half_away(x, dp):
    """Round half away from zero on the shortest decimal repr of x (17.025 -> 17.03)."""
    q = Decimal(1).scaleb(-dp)
    return float(Decimal(repr(float(x))).quantize(q, rounding=ROUND_HALF_UP))


def fmt(f, v):
    t = f["type"]
    if v is None:
        return None
    if t == "int":
        return int(round(v))
    if t == "num":
        return round_half_away(float(v), f["dp"])
    if t == "str":
        return str(v)
    if t == "list":
        return [str(x) for x in v]
    if t == "table":
        return {str(k): fmt(f["value"], x) for k, x in sorted(v.items(), key=lambda kv: str(kv[0]))}
    raise ValueError(t)


def diagnostics(ctx):
    return dict(unknown_customer_ids=len(ctx.unknown_cids), order_tie_conflicts=ctx.order_tie_conflicts,
                refund_unknown_orders=ctx.refund_unknown_orders,
                refund_currency_mismatch=ctx.refund_currency_mismatch, unknown_skus=sorted(ctx.unknown_skus),
                gap_times=len(GAP_TIMES), session_platform_conflicts=ctx.session_platform_conflicts,
                noncustomer_tickets_with_test_like_email=ctx.ticket_noncust_testlike)


def main(argv):
    if len(argv) != 3:
        print(__doc__)
        return 2
    ws, out = argv[1], argv[2]
    questions = json.load(open(os.path.join(ws, "questions.json"), encoding="utf-8"))
    ctx = load_all(ws)
    answers = {}
    for qq in questions:
        qid = qq["id"]
        answers[qid] = fmt(qq["format"], Q[qid](ctx))
    with open(out, "w", encoding="utf-8") as f:
        json.dump(answers, f, indent=1, sort_keys=True)
    print(json.dumps(diagnostics(ctx)), file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
