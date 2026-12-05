# Data dictionary — Thistle & Kettle export (extract of 2025-01-01 00:00 America/Chicago)

Thistle & Kettle sells specialty coffee, tea and brewing equipment online through five regional stores and runs a
monthly subscription ("Kettle Club"). Files are raw exports from the systems that own them; read `POLICIES.md`
for how to clean and interpret them. All files are UTF-8; CSVs have a header row and use standard CSV quoting.

**Null encodings.** In CSV files a missing value may be written as any of: empty string, `NULL`, `null`, `N/A`,
`n/a`, `-`, `None`. In JSON files missing values are `null` or absent keys (or one of those strings).

**Stores.** Every order belongs to one store. Each store sells in one currency and its old-platform timestamps are
in the store's local time zone:

| store | currency | time zone            |
|-------|----------|----------------------|
| US    | USD      | America/Chicago      |
| CA    | CAD      | America/Toronto      |
| UK    | GBP      | Europe/London        |
| EU    | EUR      | Europe/Berlin        |
| AU    | AUD      | Australia/Sydney     |

## data/customers.csv  (customer master, all customers since 2020)
| column | meaning |
|---|---|
| customer_id | `CU-` + 6 digits (canonical form) |
| email | as typed by the customer (case/whitespace not normalised) |
| first_name, last_name | |
| country | ISO-3166 alpha-2 code, or an alias: `us`, `USA`, `United States`, `U.S.`, `united states` (US); `ca`, `Canada`, `CAN` (CA); `gb`, `UK`, `United Kingdom`, `Great Britain` (GB); `de`, `Germany`, `Deutschland` (DE); `fr`, `France` (FR); `nl`, `Netherlands`, `The Netherlands` (NL); `ie`, `Ireland` (IE); `au`, `Australia`, `AUS` (AU); `nz`, `New Zealand` (NZ) |
| signup_at | account creation time, UTC. Written as `2023-04-05T13:22:10Z`, `2023-04-05T13:22:10+00:00`, or (customers imported from the legacy store) `2020-06-19 14:55:41` — all UTC |
| acquisition_channel | `organic`, `paid_search`, `paid_social`, `referral`, `affiliate`, `email`, `legacy_import`, with spelling variants (case, `-`/space instead of `_`, `affiliates`, `e-mail`); may be null |
| marketing_opt_in | boolean, see POLICIES §2 |
| is_internal | boolean flag set by the platform team, see POLICIES §2 |
| updated_at | UTC time this row version was written |

The file contains one row per profile *version* (a later `updated_at` supersedes an earlier row with the same
customer_id) and some exact duplicate rows.

## data/orders_2023.csv + data/order_lines_2023.csv  (old order platform, rows written before 2024-01-02 06:00 UTC)
orders_2023.csv — one row per order *version* (every status change or correction wrote a new row; not every
intermediate version was captured):

| column | meaning |
|---|---|
| order_id | integer order number, e.g. `1003235` (same number as `TK-1003235` on the new platform) |
| customer_ref | customer id in one of the forms `CU-123456`, `cu-123456`, `CU123456`, `123456` (possibly padded with spaces) |
| store | store code |
| order_date | placement time, **naive local time of the store** (`YYYY-MM-DD HH:MM:SS`) |
| currency | ISO currency (case varies) |
| channel | `web`, `ios`, `android`, `subscription` (case varies) |
| promo_code | promo code as entered (case/whitespace vary) or null |
| subtotal, discount, shipping, tax, total | amounts in major units of `currency` (e.g. `37.50`); total = subtotal − discount + shipping + tax |
| status | order status as of this version (case/whitespace vary) |
| updated_at | UTC time this version was written (`...Z`) |

order_lines_2023.csv — line items of every order that has a row in orders_2023.csv: `order_id`, `line_no`,
`sku` (case/whitespace vary; may be an old code, see sku_renames.csv), `quantity`, `unit_price` (major units).
Line items never change between versions. Some rows are exact duplicates.

## data/orders_2024.jsonl.gz  (new order platform, gzip-compressed JSON lines)
One JSON object per order version, written from the migration (2024-01-02 06:00 UTC) onwards. At the migration,
every order that was placed on/after 2023-12-24 (UTC) or still had activity afterwards received a snapshot row
(`updated_at` = `2024-01-02T06:00:00Z`) carrying its state at that moment. Lines are roughly in `updated_at`
order but some arrive late; some lines are exact duplicates.

Rows written before 2024-07-01 00:00 UTC:
```
{"order_id": "TK-1028294", "customer_id": "CU-111716", "placed_at": "2024-03-05T20:22:05Z",
 "updated_at": "2024-03-07T09:12:44Z", "store": "US", "currency": "USD", "status": "shipped",
 "channel": "web", "promo_code": "SPRING15" | null,
 "items": [{"sku": "COF-ETH-YIR-250", "qty": 2, "unit_price_minor": 1850}, ...],
 "subtotal_minor": 3700, "discount_minor": 555, "shipping_minor": 695, "tax_minor": 307, "total_minor": 4147}
```
Rows written from 2024-07-01 00:00 UTC (`"schema_version": 2`):
```
{"schema_version": 2, "id": "TK-1031012", "customer": {"id": "CU-111716", "email": "..."},
 "placed_at": "2024-07-05T15:22:05-05:00", "updated_at": "2024-07-05T20:30:01Z", "store": "US",
 "currency": "USD", "status": "paid", "sales_channel": "ios",
 "discount": {"code": "SUMMER20" | null, "amount_minor": 500},
 "items": [{"sku": "...", "quantity": 1, "unit_price_minor": 2450}, ...],
 "shipping_minor": 0, "tax_minor": 416, "total_minor": 3616}
```
`*_minor` amounts are integers in minor units (cents/pence) of `currency`. `placed_at` always carries a UTC
offset. Schema-2 rows have no subtotal field (subtotal = Σ quantity × unit_price_minor). New-platform statuses
use the spelling `canceled`.

Order statuses: `pending_payment`, `payment_failed`, `paid`, `cancelled`/`canceled`, `shipped`, `delivered`,
`partially_refunded`, `refunded` (the last two exist only on the new platform).

## data/refunds.csv  (payments system)
One row per refund *version*: `refund_id`, `order_ref` (order number as `TK-1000123`, `tk-1000123`, `1000123` or
`#1000123`), `type` (`refund` | `chargeback`), `amount` (major units, order currency; merchandise only — never
includes shipping or tax), `currency`, `reason`, `status` (`pending`, `processed`, `failed`; chargebacks:
`pending`, `processed`, `reversed`), `created_at` (UTC; `2024-03-05T20:22:05Z` or `2024-03-05 20:22:05 UTC`),
`updated_at` (UTC time of this version). Some rows are exact duplicates.

## data/fx_rates.csv  (FX vendor, business days only)
`date`, `base`, `quote`, `rate`, `published_at`: on `date`, 1 unit of `base` = `rate` units of `quote`.
Until 2024-06-30 the vendor quoted USD→currency (`base` = USD); from 2024-07-01 it quotes currency→USD
(`quote` = USD). No rates are published on weekends and some holidays. Occasionally a preliminary rate was
published and later superseded by a row for the same date and pair with a later `published_at`.

## data/products.csv, data/sku_renames.csv  (catalogue)
products.csv lists every *current* SKU: `sku`, `product_name`, `category` (Coffee, Tea, Equipment, Gifts,
Subscription), `list_price_usd`, `unit_cost_usd` (landed unit cost in USD), `launch_date`, `discontinued_date`.
sku_renames.csv: `old_sku`, `new_sku`, `effective_date`. Renames can chain (A→B→C). Orders placed before a
rename carry the old code; some integrations kept sending old codes after the effective date.

## data/plans.csv  (Kettle Club price book)
`plan_id` (`starter`, `classic`, `connoisseur`), `currency`, `monthly_price` (major units), `valid_from`,
`valid_to` (inclusive reporting dates; empty = open-ended).

## data/subscription_events.jsonl  (subscription service, JSON lines, not in time order)
`event_id`, `subscription_id`, `customer_id` (any customer-id form), `type` (`started`, `plan_changed`,
`paused`, `resumed`, `cancelled`), `occurred_at`, plus `currency` (on `started`), `plan` (on `started` and
`plan_changed`: the plan from then on) and `effective_at` (on `cancelled`: when the cancellation takes effect,
usually the end of the paid period; equal to `occurred_at` when cancelled while paused). Before 2024-03-01 the
service wrote timestamps as integer epoch **milliseconds** and plan names as aliases (`Starter`, `STARTER`,
`kettle-club-starter`, likewise for classic and connoisseur); afterwards ISO-8601 UTC strings and plan ids.
Some events are duplicated (same `event_id`). A subscription renews monthly; each renewal (and the first
billing) creates an order with channel `subscription`.

## data/support_tickets.csv  (help desk)
`ticket_id`, `created_at`, `requester_email` (as received), `channel` (`email`, `chat`, `web_form`, `phone`),
`category`, `priority` (`low`, `normal`, `high`, `urgent`; case varies), `status` (`new`, `pending`, `solved`,
`closed`), `first_response_at`, `resolved_at`, `csat_score` (1–5 or null), `order_ref` (optional).
All timestamps are **naive America/New_York wall-clock times**: tickets created before 2024 use the old help-desk
format `MM/DD/YYYY HH:MM`; later ones `YYYY-MM-DD HH:MM:SS`. Some rows are exact duplicates.

## data/marketing_spend.csv  (finance)
`month` (`2023-01` style in 2023 rows, `Jan 2024` style in 2024 rows), `channel` (spelling varies as in
customers.csv), `store`, `currency`, `spend` (major units of `currency`), `loaded_at` (UTC). A month/channel/
store combination may appear more than once when finance restated it.

## data/web_events.jsonl.gz  (web analytics, roughly 2024-10-31 to 2024-12-01)
One JSON object per event: `event_id`, `ts` (epoch **milliseconds**, UTC), `session_id`, `anonymous_id`
(browser cookie), `customer_id` (set once the visitor is logged in; any customer-id form; else null), `event`
(`page_view`, `product_view`, `add_to_cart`, `begin_checkout`, `purchase`), `page`, `sku` (product events),
`order_id` (purchase events, `TK-...`), `user_agent`, `ip`. Some events are duplicated (same `event_id`).

## data/app_events.log.gz  (iOS/Android app telemetry, same period, plain-text log)
Lines look like
```
2024-11-03T01:30:12.123-05:00 INFO ios/5.3.1 dev=7f3a9c21d0e1 uid=CU-104233 evt=add_to_cart sku=COF-ETH-YIR-250 eid=9c1e0d2a33b4c5d6
```
Fields: event timestamp (ISO-8601 with the device's UTC offset, millisecond precision), log level,
`<platform>/<app version>`, then `key=value` pairs: `dev` (device id), `uid` (customer id, `-` when not logged
in), `evt` (`app_open`, `screen_view`, `product_view`, `add_to_cart`, `begin_checkout`, `purchase`), `sku`,
`order` (purchase events), `eid` (event id). Lines are in upload order, not event order. Besides events the log
contains `WARN` lines and some truncated lines. App version 5.1.4 still uses the product codes of December 2023;
app version 5.4.0 logs some events twice (same `eid`).
