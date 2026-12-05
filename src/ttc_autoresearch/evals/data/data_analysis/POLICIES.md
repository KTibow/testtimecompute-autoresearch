# Reporting policies (finance & analytics) — these definitions are binding for every question

## §1 Time
1. The **reporting time zone is America/Chicago**. The *reporting date* of any instant is its calendar date in
   America/Chicago; days, weeks, months, quarters, years, weekdays and hours of day in questions always refer to
   reporting dates/times, whatever time zone the source file uses. Q1 = Jan–Mar, etc.
2. "End of <day/month/year> D" means the instant immediately before 00:00 America/Chicago of the following day:
   everything that happened strictly before that midnight has happened. The extract was taken at
   2025-01-01 00:00 America/Chicago (= end of 2024); "current" status means status as of the extract.
3. Naive local timestamps are interpreted in the zone the data dictionary gives. A wall-clock time that occurs
   twice (DST fall-back) means the **first** occurrence (the earlier instant). Durations are real elapsed time.
4. "Days between" two events = difference of their reporting dates in whole days.

## §2 Customers
1. **Customer ids** are normalised to `CU-` + the 6 digits found in the reference (`cu-104233`, `CU104233`,
   ` 104233 ` → `CU-104233`).
2. customers.csv: for each customer_id use the row with the latest `updated_at` (exact duplicates are noise).
3. **Persons.** Emails are compared after trimming whitespace and lower-casing. All customer ids whose normalised
   emails are equal belong to the same *person*. The person's **canonical id** is the id with the earliest
   `signup_at` (ties: lowest number). All activity of any of the person's ids (orders, subscriptions, tickets,
   clickstream) belongs to the person. Person attributes (country, signup_at, acquisition_channel,
   marketing_opt_in) are those of the canonical id's row. "Customers" in questions means persons.
4. **Test accounts.** A customer id is a test account if its normalised email's domain is `example.com` or
   `example.net`, or the local part (before `@`) starts with `qa+`, or `is_internal` is true. A person is a test
   person if any of their ids is a test account. Test persons and everything they did (orders, refunds on their
   orders, subscriptions, tickets, clickstream sessions as defined in §8) are **excluded from every metric**
   unless a question explicitly says otherwise. Staff with `@thistlekettle.com` emails that are not `qa+...`
   are ordinary customers.
5. Booleans: `true`, `1`, `yes`, `y` (any case) are true; everything else (`false`, `0`, `no`, `n`, nulls) is false.
6. Countries are reported as ISO alpha-2 codes (aliases in the data dictionary). Acquisition channels are
   normalised to `organic`, `paid_search`, `paid_social`, `referral`, `affiliate`, `email`, `legacy_import`;
   a null channel is reported as `unknown`.

## §3 Orders
1. An order is identified by its number (`1003235` ≡ `TK-1003235`). Both order files contain one row per order
   version and the same order may appear in both. The **current state** of an order is its version with the
   latest `updated_at` across both files. Line items come from order_lines_2023.csv (one per order_id + line_no)
   for old-platform orders, otherwise from the items of the new-platform rows.
2. Statuses are compared case-insensitively after trimming; `canceled` = `cancelled`.
3. A **completed order** is an order whose current status is `paid`, `shipped`, `delivered`,
   `partially_refunded` or `refunded`, placed by a non-test person. Unless a question says otherwise, order
   counts and sales use completed orders only.
4. **Order date** = reporting date of the placement time (`order_date` in store-local time on the old platform,
   `placed_at` on the new one). When the current version is a new-platform row use its `placed_at`.
5. **Gross sales** of an order = subtotal − discount (merchandise after order-level discounts), in the order
   currency; shipping and tax are never sales. **Line sales** of a line = quantity × unit_price (before
   order-level discounts). Use the amounts of the current version (late corrections change discounts).
6. Channels: `web`, `ios`, `android`, `subscription` (case-insensitive; `channel` or `sales_channel`). *App*
   orders are ios + android. **One-off orders** are orders whose channel is not `subscription`.
7. Promo codes are compared after trimming and upper-casing; a null code means no promo.
8. **Net sales** for a period = gross sales of completed orders with order date in the period − processed
   refunds (§5) with refund date in the period. Both in USD unless stated.

## §4 Currency conversion
1. To convert an amount of currency C on reporting date D to USD, use the fx_rates.csv rate for C whose `date` is
   the latest date on or before D. Where one date has several rows for the same pair, the row with the latest
   `published_at` wins. A row means 1 `base` = `rate` `quote` (so before July 2024 divide by the rate, from July
   2024 multiply).
2. Which date is D: orders and order lines → order date; refunds → refund date; subscription prices (MRR) → the
   reporting date of the measurement instant; marketing spend → the last calendar day of the spend month.
3. Convert each transaction individually at full precision and round only the final reported figure. Amounts
   already in USD are not converted.

## §5 Refunds and chargebacks
1. refunds.csv: per `refund_id` use the version with the latest `updated_at`. Only refunds whose current status is
   `processed` count (for both types). Refund amounts are merchandise amounts in the order's currency.
2. **Refund date** = reporting date of `created_at`. Refunds count in the period of their refund date (not the
   order date) unless a question says otherwise. Refunds on orders of test persons are excluded.
3. Each processed chargeback costs a fee of **USD 15.00** (an expense; not part of net sales).
4. An order is **fully refunded** if the sum of its processed refunds and chargebacks ≥ its gross sales.

## §6 Products
1. SKUs are compared after trimming and upper-casing. Old codes are mapped to the current SKU through
   sku_renames.csv (follow chains to the end) regardless of the order date. Report products by current SKU.
2. **Units** = Σ quantity. **COGS** = units × unit_cost_usd of the current SKU (already USD; no FX).
3. Product and category sales use **line sales** (before order discounts) converted to USD at the order date.
   **Gross margin %** = (sales − COGS) / sales × 100, where "sales" is gross sales (order level) unless the
   question says line sales.

## §7 Subscriptions
1. subscription_events: deduplicate by `event_id`; timestamps are epoch milliseconds or ISO-8601 UTC; plan aliases
   map to `starter`, `classic`, `connoisseur`. A subscription belongs to the person of its `customer_id`; test
   persons' subscriptions are excluded.
2. State of a subscription at instant T (consider only events with timestamp strictly before T):
   - it has **started** if its `started` event occurred before T;
   - it is **cancelled** if it has a `cancelled` event whose `effective_at` is before T (a cancellation that is
     requested but not yet effective does not end it);
   - it is **paused** if its latest `paused`/`resumed` event before T is a `paused`;
   - its **plan** is the plan of its latest `started`/`plan_changed` event before T.
   It is **active** if started, not cancelled and not paused.
3. **MRR** at T = Σ over active subscriptions of the plans.csv monthly price for (plan, currency) valid on the
   reporting date of T, converted to USD at that date (§4).
4. A subscription **starts** on the reporting date of its `started` event and **churns** on the reporting date of
   its cancellation's `effective_at`. Monthly **churn rate** for month M = subscriptions churning in M ÷
   subscriptions active at the end of the previous month × 100.
5. Plan ranks: starter < classic < connoisseur. An **upgrade** is a `plan_changed` event whose new plan ranks
   above the plan in effect just before it; a **downgrade** ranks below.

## §8 Clickstream (web_events + app_events)
1. Deduplicate web events by `event_id` and app events by `eid`. An app log line is an event only if its level is
   `INFO` and it has `dev`, `evt` and `eid`; all other lines are ignored. App SKUs are mapped like §6.
2. **Sessions.** A web session is all web events with the same `session_id`. App sessions are built per device
   (`dev`): order the device's events by time; a new session starts when more than 30 minutes have passed since
   the device's previous event. A session's platform is `web`, `ios` or `android`.
3. **Exclusions** (whole sessions): a web session is excluded if any of its events has a bot user agent (contains,
   case-insensitively, `bot`, `crawler`, `spider`, `headless`, `python-requests` or `curl/`), an IP address in
   10.0.0.0/8 or 198.51.100.0/24 (office network), or a customer_id belonging to a test person. An app session
   is excluded if any of its events has a `uid` belonging to a test person. Events of excluded sessions are
   ignored by every clickstream metric unless a question asks about excluded sessions.
4. A session belongs to the reporting date (and month) of its **first** event. "Sessions in November 2024" are
   sessions whose first event's reporting date is in November 2024; event-level counts use each event's own
   reporting date. Session duration = last event time − first event time.
5. A session **reaches** a funnel stage if it contains at least one event of that type (`product_view`,
   `add_to_cart`, `begin_checkout`, `purchase`). It **converts** if it contains a `purchase`. Conversion rate =
   converting sessions ÷ sessions × 100.
6. A **device** is an `anonymous_id` (web) or `dev` (app). A logged-in visitor is identified through
   `customer_id`/`uid` → person (§2).

## §9 Support
1. Deduplicate exact duplicate rows (ticket_id is otherwise unique). Exclude tickets with category `spam` and
   tickets whose requester is a test person from every metric unless a question says otherwise.
2. The requester is matched to a person by normalised email (§2.3) against the emails of customers.csv (any of
   the person's ids). Tickets whose email matches no customer are *non-customer tickets*: they count in ticket
   totals but not in person-level statistics.
3. **Ticket date** = reporting date of `created_at` (America/New_York wall time converted to an instant, §1.3).
4. **First-response time** = first_response_at − created_at; **resolution time** = resolved_at − created_at; both
   in hours of real elapsed time. Tickets with a missing timestamp are left out of that statistic only.
5. CSAT: mean of non-null scores.

## §10 Marketing and cohorts
1. marketing_spend.csv: normalise month and channel; when a (month, channel, store) appears more than once use the
   row with the latest `loaded_at`. Convert with the rate of the last calendar day of the month (§4). A month/channel/
   store combination with no row had no spend.
2. A person's **first order** is their earliest completed order (by placement time). A **new customer** in a
   period is a person whose first order's order date falls in that period; the person's acquisition_channel
   attributes them to a channel.
3. **CAC** for a channel and period = spend (USD) of that channel in the period ÷ new customers of that channel in
   the period.

## §11 Conventions
Percentages are on a 0–100 scale. Medians of an even number of values are the mean of the two middle values.
"Average" means arithmetic mean. Unless a question says otherwise, include subscription orders in order metrics.
Round only the final answer, half away from zero is fine (answers within the tolerance in README are accepted).
