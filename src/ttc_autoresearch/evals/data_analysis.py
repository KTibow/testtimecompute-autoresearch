"""Task: data_analysis -- answer a leadership/finance/ops question list exactly from a messy company data export.

Why this task (2026-12-05): "here is our data export and a list of questions, answer all of them exactly" is
everyday work that people genuinely hand to a team: many independent questions sharing one cleaning pipeline,
lots of small policy rules that each break a cluster of answers when missed.

World: Thistle & Kettle, a mid-size DTC specialty coffee & tea retailer (US/CA/UK/EU/AU stores, five currencies)
with a monthly subscription club, 2023-01-01 .. 2024-12-31. A deterministic generator (seeded, pure stdlib) builds
the *true* world (customers, orders, refunds, subscriptions, clickstream, support tickets, marketing spend, FX)
and then an export layer writes it out with real-world dirt (two order-platform schemas with a migration overlap,
CDC order versions, duplicate rows, id/casing/whitespace drift, several null encodings, naive local timestamps
across DST, inverted FX quotes after a vendor change, SKU renames, test accounts, bots, malformed log lines).
Every dirt has a documented policy in DATA_DICTIONARY.md / POLICIES.md that undoes it.

Grading: the agent writes answers.json {question_id: answer}. Reference answers are computed on the host from the
generator's clean truth (never from the files); scripts/data_analysis_crosscheck.py independently re-derives
every answer from the raw files using only the documentation (cross-check, see tests). ~28% of questions are
public worked examples (answers shipped in the workspace); the score is the % of hidden questions answered
correctly. Hidden answers never enter the jail: the host just reads answers.json.
"""

from __future__ import annotations

import bisect
import csv
import gzip
import hashlib
import heapq
import io
import json
import math
import random
import statistics
import time
from collections import Counter, defaultdict
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable
from zoneinfo import ZoneInfo

from ttc_autoresearch.evals import EvalResult, ResearchTask
from ttc_autoresearch.jail import GitJail

DATA = Path(__file__).parent / "data" / "data_analysis"
SEED = 20261205
UTC = timezone.utc
RTZ = ZoneInfo("America/Chicago")  # reporting timezone
NYTZ = ZoneInfo("America/New_York")  # support desk timezone
D0, D1 = date(2023, 1, 1), date(2024, 12, 31)
SNAPSHOT = datetime(2025, 1, 1, 6, 0, 0, tzinfo=UTC)  # = 2025-01-01 00:00 America/Chicago; extract cut-off
MIGRATION = datetime(2024, 1, 2, 6, 0, 0, tzinfo=UTC)  # order platform migration (v1 csv -> v2 jsonl)
EV_START = datetime(2024, 11, 1, tzinfo=RTZ).astimezone(UTC)  # clickstream window (November 2024, Chicago)
EV_END = datetime(2024, 12, 1, tzinfo=RTZ).astimezone(UTC)

STORES = {
    "US": ("USD", "America/Chicago"),
    "CA": ("CAD", "America/Toronto"),
    "UK": ("GBP", "Europe/London"),
    "EU": ("EUR", "Europe/Berlin"),
    "AU": ("AUD", "Australia/Sydney"),
}
STORE_TZ = {s: ZoneInfo(tz) for s, (_, tz) in STORES.items()}
STORE_CUR = {s: c for s, (c, _) in STORES.items()}
COUNTRY_STORE = {"US": "US", "CA": "CA", "GB": "UK", "IE": "EU", "DE": "EU", "FR": "EU", "NL": "EU", "AU": "AU",
                 "NZ": "AU"}
COUNTRY_W = [("US", 56), ("CA", 10), ("GB", 13), ("DE", 5), ("FR", 3), ("NL", 2.5), ("IE", 2), ("AU", 7), ("NZ", 1.5)]
COUNTRY_ALIASES = {
    "US": ["US", "us", "USA", "United States", "U.S.", "united states"],
    "CA": ["CA", "ca", "Canada", "CAN"],
    "GB": ["GB", "gb", "UK", "United Kingdom", "Great Britain"],
    "DE": ["DE", "de", "Germany", "Deutschland"],
    "FR": ["FR", "fr", "France"],
    "NL": ["NL", "nl", "Netherlands", "The Netherlands"],
    "IE": ["IE", "ie", "Ireland"],
    "AU": ["AU", "au", "Australia", "AUS"],
    "NZ": ["NZ", "nz", "New Zealand"],
}
NULLS = ["", "NULL", "null", "N/A", "n/a", "-", "None"]
SHIP_FLAT = {"USD": 695, "CAD": 995, "GBP": 495, "EUR": 595, "AUD": 995}
SHIP_FREE_OVER = {"USD": 5000, "CAD": 6500, "GBP": 4000, "EUR": 4500, "AUD": 7000}
PRICE_FX = {"USD": 1.0, "CAD": 1.36, "GBP": 0.80, "EUR": 0.92, "AUD": 1.52}  # list-price conversion factors
CHANNELS_ACQ = [("organic", 30), ("paid_search", 22), ("paid_social", 19), ("referral", 8), ("affiliate", 7),
                ("email", 8), (None, 6)]
CHANNEL_ALIASES = {
    "organic": ["organic", "Organic", "ORGANIC", "organic "],
    "paid_search": ["paid_search", "Paid Search", "paid-search", "PAID_SEARCH"],
    "paid_social": ["paid_social", "Paid Social", "paid-social", "paid social"],
    "referral": ["referral", "Referral", "REFERRAL"],
    "affiliate": ["affiliate", "Affiliate", "affiliates"],
    "email": ["email", "Email", "e-mail", "EMAIL"],
    "legacy_import": ["legacy_import"],
}
PLANS = ["starter", "classic", "connoisseur"]
PLAN_SKU = {"starter": "SUB-STARTER", "classic": "SUB-CLASSIC", "connoisseur": "SUB-CONNOISSEUR"}
PLAN_ALIASES = {
    "starter": ["starter", "Starter", "kettle-club-starter", "STARTER"],
    "classic": ["classic", "Classic", "kettle-club-classic", "CLASSIC"],
    "connoisseur": ["connoisseur", "Connoisseur", "kettle-club-connoisseur", "CONNOISSEUR"],
}
PRICE_CHANGE = datetime(2024, 4, 1, tzinfo=RTZ).astimezone(UTC)
PLAN_PRICES = {  # minor units: (before 2024-04-01 00:00 Chicago, from then on)
    "USD": {"starter": (1900, 2100), "classic": (3400, 3600), "connoisseur": (4900, 5200)},
    "CAD": {"starter": (2500, 2800), "classic": (4500, 4800), "connoisseur": (6500, 6900)},
    "GBP": {"starter": (1600, 1700), "classic": (2800, 3000), "connoisseur": (4000, 4300)},
    "EUR": {"starter": (1800, 1900), "classic": (3200, 3400), "connoisseur": (4500, 4800)},
    "AUD": {"starter": (2900, 3200), "classic": (5200, 5500), "connoisseur": (7500, 7900)},
}
TAX_RATES = {"US": [0.0, 0.0, 0.04, 0.06, 0.0625, 0.07, 0.0725, 0.08, 0.0825, 0.0875, 0.09], "CA": [0.05, 0.13, 0.13],
             "GB": [0.20], "DE": [0.19], "FR": [0.20], "NL": [0.21], "IE": [0.23], "AU": [0.10], "NZ": [0.0]}
BOT_UA = [
    "Mozilla/5.0 (compatible; Googlebot/2.1; +http://www.google.com/bot.html)",
    "Mozilla/5.0 (compatible; bingbot/2.0; +http://www.bing.com/bingbot.htm)",
    "Mozilla/5.0 (compatible; AhrefsBot/7.0; +http://ahrefs.com/robot/)",
    "python-requests/2.31.0",
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) HeadlessChrome/119.0.0.0 Safari/537.36",
    "Mozilla/5.0 (compatible; SemrushBot/7~bl; +http://www.semrush.com/bot.html)",
    "curl/8.4.0",
    "Mozilla/5.0 (compatible; PetalBot;+https://webmaster.petalsearch.com/site/petalbot)",
]
HUMAN_UA = [
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/130.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/18.1 Safari/605.1.15",
    "Mozilla/5.0 (iPhone; CPU iPhone OS 18_1 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/18.1 Mobile/15E148 Safari/604.1",
    "Mozilla/5.0 (Linux; Android 14; Pixel 8) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/130.0.0.0 Mobile Safari/537.36",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:132.0) Gecko/20100101 Firefox/132.0",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/130.0.0.0 Safari/537.36",
    "Mozilla/5.0 (iPad; CPU OS 17_6 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.6 Mobile/15E148 Safari/604.1",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/130.0.0.0 Safari/537.36 Edg/130.0.0.0",
    "Mozilla/5.0 (Linux; Android 13; SM-S911B) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/129.0.0.0 Mobile Safari/537.36",
]
BOT_MARKERS = ["bot", "crawler", "spider", "headless", "python-requests", "curl/"]

FIRST = ("James Mary Robert Patricia John Jennifer Michael Linda David Elizabeth William Barbara Richard Susan Joseph "
         "Jessica Thomas Sarah Christopher Karen Daniel Lisa Matthew Nancy Anthony Betty Mark Sandra Donald Ashley "
         "Steven Emily Andrew Kimberly Paul Donna Joshua Michelle Kenneth Carol Kevin Amanda Brian Melissa Timothy "
         "Deborah Ronald Stephanie Jason Rebecca George Sharon Edward Laura Jeffrey Cynthia Ryan Amy Jacob Kathleen "
         "Gary Angela Nicholas Shirley Eric Brenda Jonathan Emma Stephen Anna Larry Pamela Justin Nicole Scott Samantha "
         "Brandon Katherine Benjamin Christine Samuel Debra Gregory Rachel Alexander Carolyn Patrick Janet Frank Maria "
         "Raymond Olivia Jack Heather Dennis Helen Jerry Catherine Tyler Diane Aaron Julie Jose Victoria Adam Joyce "
         "Nathan Lauren Henry Kelly Zachary Christina Douglas Ruth Peter Joan Kyle Virginia Noah Judith Ethan Evelyn "
         "Jeremy Hannah Walter Andrea Christian Megan Keith Cheryl Roger Jacqueline Terry Madison Austin Teresa Sean "
         "Abigail Gerald Sophia Carl Martha Harold Sara Dylan Gloria Arthur Janice Lawrence Kathryn Jordan Ann Jesse "
         "Isabella Bryan Judy Billy Charlotte Bruce Julia Gabriel Grace Logan Amber Alan Alice Juan Jean Wayne Denise "
         "Elijah Frances Randy Danielle Roy Marilyn Vincent Natalie Ralph Beverly Eugene Diana Russell Brittany Bobby "
         "Theresa Mason Kayla Philip Alexis Louis Doris Priya Wei Mei Arjun Aisha Omar Fatima Hiroshi Yuki Liam Chloe "
         "Oliver Amelia Harry Isla George Freya Lukas Lena Jonas Mia Felix Hanna Lucas Ines Hugo Camille Louis Manon "
         "Daan Sanne Sem Fleur Cian Aoife Conor Niamh Mateo Sofia Diego Lucia Ravi Anika Kai Leilani Tane Aroha")
LAST = ("Smith Johnson Williams Brown Jones Garcia Miller Davis Rodriguez Martinez Hernandez Lopez Gonzalez Wilson "
        "Anderson Thomas Taylor Moore Jackson Martin Lee Perez Thompson White Harris Sanchez Clark Ramirez Lewis "
        "Robinson Walker Young Allen King Wright Scott Torres Nguyen Hill Flores Green Adams Nelson Baker Hall Rivera "
        "Campbell Mitchell Carter Roberts Gomez Phillips Evans Turner Diaz Parker Cruz Edwards Collins Reyes Stewart "
        "Morris Morales Murphy Cook Rogers Gutierrez Ortiz Morgan Cooper Peterson Bailey Reed Kelly Howard Ramos Kim "
        "Cox Ward Richardson Watson Brooks Chavez Wood James Bennett Gray Mendoza Ruiz Hughes Price Alvarez Castillo "
        "Sanders Patel Myers Long Ross Foster Jimenez Powell Jenkins Perry Russell Sullivan Bell Coleman Butler "
        "Henderson Barnes Gonzales Fisher Vasquez Simmons Romero Jordan Patterson Alexander Hamilton Graham Reynolds "
        "Griffin Wallace Moreno West Cole Hayes Bryant Herrera Gibson Ellis Tran Medina Aguilar Stevens Murray Ford "
        "Castro Marshall Owens Harrison Fernandez McDonald Woods Washington Kennedy Wells Vargas Henry Chen Freeman "
        "Webb Tucker Guzman Burns Crawford Olson Simpson Porter Hunter Gordon Mendez Silva Shaw Snyder Mason Dixon "
        "Muller Schmidt Schneider Fischer Weber Meyer Wagner Becker Hoffmann Dubois Moreau Laurent Lefebvre Bernard "
        "deVries Jansen Bakker Visser OBrien Byrne Ryan Walsh Doyle McCarthy Singh Shah Wang Li Zhang Liu Tanaka Sato "
        "Suzuki Khan Ali Ahmed Okafor Mensah Novak Kowalski Rossi Russo Ferrari Costa Andersen Nielsen Larsen")
FIRST_NAMES, LAST_NAMES = FIRST.split(), LAST.split()
LAST_NAMES = [n.replace("deVries", "de Vries").replace("OBrien", "O'Brien") for n in LAST_NAMES]
EMAIL_DOMAINS = {
    "US": [("gmail.com", 46), ("yahoo.com", 9), ("outlook.com", 9), ("hotmail.com", 6), ("icloud.com", 14),
           ("aol.com", 3), ("comcast.net", 3), ("protonmail.com", 2), ("me.com", 3)],
    "CA": [("gmail.com", 45), ("hotmail.com", 10), ("outlook.com", 8), ("yahoo.ca", 8), ("shaw.ca", 6),
           ("rogers.com", 6), ("icloud.com", 10)],
    "GB": [("gmail.com", 40), ("hotmail.co.uk", 12), ("yahoo.co.uk", 8), ("btinternet.com", 8), ("outlook.com", 10),
           ("icloud.com", 10), ("sky.com", 4)],
    "DE": [("gmail.com", 30), ("gmx.de", 25), ("web.de", 25), ("t-online.de", 10), ("outlook.de", 6)],
    "FR": [("gmail.com", 40), ("orange.fr", 20), ("free.fr", 12), ("hotmail.fr", 14), ("laposte.net", 6)],
    "NL": [("gmail.com", 45), ("ziggo.nl", 15), ("kpnmail.nl", 10), ("hotmail.nl", 15), ("outlook.com", 10)],
    "IE": [("gmail.com", 50), ("eircom.net", 15), ("hotmail.com", 15), ("outlook.ie", 10)],
    "AU": [("gmail.com", 45), ("bigpond.com", 15), ("outlook.com", 10), ("hotmail.com", 10), ("icloud.com", 12),
           ("optusnet.com.au", 6)],
    "NZ": [("gmail.com", 50), ("xtra.co.nz", 25), ("outlook.com", 15)],
}

# (sku, name, category, list price USD, unit cost USD, popularity weight, launch date or None, discontinued date)
PRODUCTS_RAW = [
    ("COF-ETH-YIR-250", "Ethiopia Yirgacheffe Washed, Whole Bean 250g", "Coffee", 18.50, 7.10, 9, None, None),
    ("COF-ETH-YIR-1K", "Ethiopia Yirgacheffe Washed, Whole Bean 1kg", "Coffee", 62.00, 25.40, 2.2, None, None),
    ("COF-ETH-GUJ-250", "Ethiopia Guji Natural, Whole Bean 250g", "Coffee", 19.50, 7.70, 5.5, None, None),
    ("COF-KEN-NYE-250", "Kenya Nyeri AA, Whole Bean 250g", "Coffee", 21.00, 8.60, 4.2, None, None),
    ("COF-COL-HUI-250", "Colombia Huila, Whole Bean 250g", "Coffee", 17.00, 6.30, 8, None, None),
    ("COF-COL-HUI-1K", "Colombia Huila, Whole Bean 1kg", "Coffee", 56.00, 22.10, 2.5, None, None),
    ("COF-COL-DEC-250", "Colombia Swiss Water Decaf, 250g", "Coffee", 17.50, 6.90, 4.5, None, None),
    ("COF-GUA-ANT-250", "Guatemala Antigua, Whole Bean 250g", "Coffee", 17.50, 6.50, 4.8, None, None),
    ("COF-CRI-TAR-250", "Costa Rica Tarrazu Honey, Whole Bean 250g", "Coffee", 19.00, 7.60, 3.6, None, None),
    ("COF-BRA-CER-250", "Brazil Cerrado, Whole Bean 250g", "Coffee", 15.50, 5.40, 6.5, None, None),
    ("COF-BRA-CER-1K", "Brazil Cerrado, Whole Bean 1kg", "Coffee", 49.00, 18.90, 3.0, None, None),
    ("COF-SUM-MAN-250", "Sumatra Mandheling, Whole Bean 250g", "Coffee", 18.00, 7.00, 3.9, None, None),
    ("COF-RWA-HUY-250", "Rwanda Huye Mountain, Whole Bean 250g", "Coffee", 20.50, 8.40, 2.4, "2023-05-02", None),
    ("COF-PER-CAJ-250", "Peru Cajamarca Organic, Whole Bean 250g", "Coffee", 17.50, 6.80, 3.1, None, "2024-03-31"),
    ("COF-HON-MAR-250", "Honduras Marcala, Whole Bean 250g", "Coffee", 16.50, 6.20, 2.9, "2024-04-02", None),
    ("COF-PNG-SIG-250", "Papua New Guinea Sigri, Whole Bean 250g", "Coffee", 19.50, 7.90, 2.0, None, None),
    ("COF-MEX-CHI-250", "Mexico Chiapas Decaf, 250g", "Coffee", 17.00, 6.70, 1.6, None, None),
    ("COF-HOUSE-BLEND-250", "House Blend, Whole Bean 250g", "Coffee", 15.00, 5.10, 11, None, None),
    ("COF-HOUSE-BLEND-1K", "House Blend, Whole Bean 1kg", "Coffee", 46.00, 17.20, 4.5, None, None),
    ("COF-BLD-ESP5-250", "Espresso No.5 Blend, 250g", "Coffee", 16.50, 5.80, 8.5, None, None),
    ("COF-BLD-ESP5-1K", "Espresso No.5 Blend, 1kg", "Coffee", 52.00, 20.30, 4.0, None, None),
    ("COF-BLD-FOG-250", "Morning Fog Blend, 250g", "Coffee", 15.50, 5.30, 5.0, None, None),
    ("COF-BLD-OWL-250", "Night Owl Dark Roast, 250g", "Coffee", 15.50, 5.30, 4.6, None, None),
    ("COF-BLD-HOL-250", "Holiday Blend (seasonal), 250g", "Coffee", 17.50, 6.10, 0, None, None),
    ("COF-BLD-CB-500", "Cold Brew Coarse Blend, 500g", "Coffee", 24.00, 9.20, 0, None, None),
    ("COF-GRD-HOUSE-250", "House Blend, Ground 250g", "Coffee", 15.00, 5.20, 5.0, None, None),
    ("COF-GRD-DEC-250", "Decaf, Ground 250g", "Coffee", 17.50, 7.00, 2.2, None, None),
    ("TEA-EARLGREY-100", "Earl Grey Supreme, Loose Leaf 100g", "Tea", 14.00, 4.20, 7.5, None, None),
    ("TEA-ENGBRK-100", "English Breakfast, Loose Leaf 100g", "Tea", 12.50, 3.70, 7.0, None, None),
    ("TEA-ENGBRK-SACH20", "English Breakfast, 20 Sachets", "Tea", 9.50, 2.80, 5.0, None, None),
    ("TEA-DARJ-FF-100", "Darjeeling First Flush, 100g", "Tea", 22.00, 8.80, 2.3, None, None),
    ("TEA-SENCHA-100", "Japanese Sencha, 100g", "Tea", 16.00, 5.60, 3.6, None, None),
    ("TEA-GENMAI-100", "Genmaicha, 100g", "Tea", 13.00, 4.30, 2.4, None, None),
    ("TEA-JASMINE-PRL-50", "Jasmine Dragon Pearls, 50g", "Tea", 18.00, 6.90, 2.7, None, None),
    ("TEA-CHAMOMILE-50", "Egyptian Chamomile, 50g", "Tea", 10.50, 3.00, 3.8, None, None),
    ("TEA-PEPPERMINT-50", "Peppermint Leaf, 50g", "Tea", 9.50, 2.60, 3.5, None, None),
    ("TEA-ROOIBOS-VAN-100", "Vanilla Rooibos, 100g", "Tea", 12.00, 3.80, 3.2, None, None),
    ("TEA-CHAI-MASALA-100", "Masala Chai, 100g", "Tea", 13.50, 4.10, 4.4, None, None),
    ("TEA-OOLONG-TGY-50", "Tie Guan Yin Oolong, 50g", "Tea", 19.00, 7.40, 1.8, None, None),
    ("TEA-MATCHA-CER-30", "Ceremonial Matcha, 30g", "Tea", 29.00, 12.10, 4.0, None, None),
    ("TEA-HOJICHA-80", "Hojicha Roasted Green Tea, 80g", "Tea", 14.50, 4.90, 1.5, "2023-09-12", None),
    ("TEA-ICED-HIB-100", "Hibiscus Iced Tea Blend, 100g", "Tea", 11.00, 3.40, 0, None, None),
    ("EQ-GRINDER-MAN", "Hand Burr Grinder", "Equipment", 89.00, 41.00, 1.5, None, None),
    ("EQ-GRINDER-ELEC", "Electric Conical Burr Grinder", "Equipment", 179.00, 92.00, 0.9, None, None),
    ("EQ-KETTLE-GOOSE", "Stovetop Gooseneck Kettle", "Equipment", 69.00, 29.50, 1.2, None, None),
    ("EQ-KETTLE-ELEC", "Electric Gooseneck Kettle, Variable Temp", "Equipment", 129.00, 61.00, 1.1, None, None),
    ("EQ-DRIPPER-V60", "Ceramic Pour-Over Dripper", "Equipment", 29.00, 9.80, 2.2, None, None),
    ("EQ-FILTERS-100", "Paper Filters (100 ct)", "Equipment", 8.50, 2.10, 4.2, None, None),
    ("EQ-FRENCHPRESS-8", "French Press, 8 cup", "Equipment", 49.00, 19.50, 1.1, None, None),
    ("EQ-COLDBREW-JAR", "Cold Brew Jar, 1.5L", "Equipment", 39.00, 14.20, 0.5, None, None),
    ("EQ-TEAPOT-GLASS", "Glass Teapot with Infuser", "Equipment", 45.00, 17.60, 0.9, None, None),
    ("EQ-INFUSER", "Stainless Tea Infuser", "Equipment", 14.00, 3.90, 2.0, None, None),
    ("EQ-SCALE-DIGI", "Digital Brew Scale", "Equipment", 39.00, 15.80, 1.0, None, None),
    ("EQ-MUG-CERAMIC", "Stoneware Mug", "Equipment", 18.00, 6.10, 2.5, None, None),
    ("EQ-TRAVEL-MUG", "Insulated Travel Mug", "Equipment", 28.00, 10.40, 1.5, None, None),
    ("GFT-DISCOVERY-BOX", "Coffee Discovery Box (4 x 100g)", "Gifts", 59.00, 24.00, 1.6, None, None),
    ("GFT-TEA-SAMPLER", "Tea Sampler (6 tins)", "Gifts", 45.00, 17.00, 1.4, None, None),
    ("GFT-HOLIDAY-SET", "Holiday Gift Set", "Gifts", 89.00, 37.00, 0, None, None),
    ("GFT-BREW-STARTER", "Pour-Over Starter Kit", "Gifts", 79.00, 33.50, 0.8, None, None),
    ("SUB-STARTER", "Kettle Club Starter (monthly)", "Subscription", 19.00, 7.20, 0, None, None),
    ("SUB-CLASSIC", "Kettle Club Classic (monthly)", "Subscription", 34.00, 13.50, 0, None, None),
    ("SUB-CONNOISSEUR", "Kettle Club Connoisseur (monthly)", "Subscription", 49.00, 20.60, 0, None, None),
]
SEASONAL = {"COF-BLD-HOL-250": ((11, 1), (12, 31), 9), "GFT-HOLIDAY-SET": ((11, 10), (12, 22), 4.5),
            "COF-BLD-CB-500": ((5, 15), (8, 31), 4), "TEA-ICED-HIB-100": ((5, 20), (8, 31), 3.5)}
# (old sku, new sku, effective date). Lines placed before the effective date carry the old code.
SKU_RENAMES = [
    ("COF-HOUSE-250", "COF-BLD-HOUSE-250", "2023-06-01"),
    ("COF-BLD-HOUSE-250", "COF-HOUSE-BLEND-250", "2024-05-15"),
    ("COF-HOUSE-1K", "COF-HOUSE-BLEND-1K", "2024-05-15"),
    ("TEA-EG-100", "TEA-EARLGREY-100", "2023-09-01"),
    ("EQ-KETTLE-GN", "EQ-KETTLE-GOOSE", "2024-02-01"),
    ("COF-ESP5-250", "COF-BLD-ESP5-250", "2023-06-01"),
    ("COF-ESP5-1K", "COF-BLD-ESP5-1K", "2023-06-01"),
    ("TEA-CHAI-100", "TEA-CHAI-MASALA-100", "2024-02-20"),
    ("TEA-MATCHA-30", "TEA-MATCHA-CER-30", "2024-08-05"),
    ("EQ-V60-CER", "EQ-DRIPPER-V60", "2023-11-01"),
    ("COF-FOG-250", "COF-BLD-FOG-250", "2023-06-01"),
    ("COF-OWL-250", "COF-BLD-OWL-250", "2023-06-01"),
    ("GFT-DISC-BOX", "GFT-DISCOVERY-BOX", "2024-09-01"),
]
REFUND_REASONS = ["damaged_in_transit", "wrong_item", "late_delivery", "not_as_described", "changed_mind",
                  "quality_issue", "missing_item"]
TICKET_CATS = ["shipping_delay", "damaged_item", "wrong_item", "billing", "subscription", "product_question",
               "account", "return_request"]
PROMOS = {  # code: (kind, value, start, end)  kind pct uses value %, fixed uses minor units in order currency
    "WELCOME10": ("pct", 10, None, None),
    "SPRING15": ("pct", 15, (3, 15), (4, 15)),
    "SUMMER20": ("pct", 20, (7, 1), (7, 31)),
    "BFCM25": ("pct", 25, None, None),
    "HOLIDAY15": ("pct", 15, (12, 3), (12, 18)),
    "KETTLE5": ("fixed", 500, None, None),
    "STAFF30": ("pct", 30, None, None),
}
BFCM = {2023: (date(2023, 11, 24), date(2023, 11, 27)), 2024: (date(2024, 11, 29), date(2024, 12, 2))}
OFFICE_NETS = ["10.", "198.51.100."]
FX_INVERT = date(2024, 7, 1)
PAID_CHANNELS = ["paid_search", "paid_social", "affiliate", "email"]


# ----------------------------------------------------------------------------------------------- helpers
def wchoice(rng: random.Random, pairs):
    tot = 0.0
    cum = []
    for _, w in pairs:
        tot += w
        cum.append(tot)
    i = bisect.bisect_right(cum, rng.random() * tot)
    return pairs[min(i, len(pairs) - 1)][0]


class WTable:
    """Precomputed weighted choice."""

    def __init__(self, pairs):
        self.vals = [v for v, _ in pairs]
        self.cum, tot = [], 0.0
        for _, w in pairs:
            tot += w
            self.cum.append(tot)
        self.tot = tot

    def pick(self, rng: random.Random):
        return self.vals[min(bisect.bisect_right(self.cum, rng.random() * self.tot), len(self.vals) - 1)]


def poisson(rng: random.Random, lam: float) -> int:
    if lam > 40:
        return max(0, int(round(rng.gauss(lam, math.sqrt(lam)))))
    l_, k, p = math.exp(-lam), 0, 1.0
    while True:
        p *= rng.random()
        if p <= l_:
            return k
        k += 1


def rdate(t: datetime) -> date:
    return t.astimezone(RTZ).date()


def fold0(t: datetime, tz: ZoneInfo) -> datetime:
    """Re-interpret an instant through its naive local wall time with fold=0 (the documented policy)."""
    naive = t.astimezone(tz).replace(tzinfo=None)
    return naive.replace(tzinfo=tz).astimezone(UTC)


def money(minor: int) -> str:
    return f"{minor / 100:.2f}" if minor >= 0 else f"-{-minor / 100:.2f}"


def round_half_up(x: float) -> int:
    return int(math.floor(x + 0.5 + 1e-9))


def local_price(usd: float, cur: str) -> int:
    """List price in a store currency, in minor units, rounded to a retail-looking price."""
    if cur == "USD":
        return int(round(usd * 100))
    v = usd * PRICE_FX[cur] * (1.04 if cur in ("GBP", "EUR", "AUD") else 1.0)
    whole = math.floor(v)
    frac = v - whole
    cents = 0 if frac < 0.25 else (50 if frac < 0.7 else 95)
    return whole * 100 + cents


def add_months(t: datetime, k: int, anchor_day: int) -> datetime:
    m = t.month - 1 + k
    y, m = t.year + m // 12, m % 12 + 1
    last = (date(y + (m == 12), m % 12 + 1, 1) - timedelta(days=1)).day
    return t.replace(year=y, month=m, day=min(anchor_day, last))


def hexid(rng: random.Random, n: int) -> str:
    return format(rng.getrandbits(4 * n), f"0{n}x")


HOUR_W = [0.25, 0.12, 0.07, 0.05, 0.05, 0.1, 0.35, 0.7, 0.95, 1.0, 1.0, 1.05, 1.25, 1.2, 1.0, 0.95, 0.95, 1.0, 1.15,
          1.4, 1.55, 1.45, 1.05, 0.55]
HOUR_TABLE = WTable(list(enumerate(HOUR_W)))
DOW_W = [1.04, 0.98, 0.97, 0.98, 0.93, 0.98, 1.12]  # Mon..Sun
MONTH_W = [0.82, 0.84, 0.95, 0.96, 1.02, 0.9, 0.86, 0.87, 0.96, 1.05, 1.2, 1.32]


def season(d: date) -> float:
    w = MONTH_W[d.month - 1] * DOW_W[d.weekday()]
    if d.month == 5 and 5 <= d.day <= 12:
        w *= 1.25  # Mother's Day gifting
    if d.month == 12 and d.day >= 19:
        w *= 0.55 if d.day < 26 else 0.75  # after holiday shipping cut-off
    if d.month == 2 and 7 <= d.day <= 13:
        w *= 1.12
    for a, b in BFCM.values():
        if a <= d <= b:
            w *= 2.6 if d == a else (2.1 if d == b else 1.7)
    return w


def local_instant(rng: random.Random, d: date, tz: ZoneInfo) -> datetime:
    """A realistic local time of day on local date d, returned as an aware UTC instant (whole seconds)."""
    h = HOUR_TABLE.pick(rng)
    naive = datetime(d.year, d.month, d.day, h, rng.randrange(60), rng.randrange(60))
    t = naive.replace(tzinfo=tz).astimezone(UTC)
    # nonexistent local times (spring-forward gap) round-trip to a different wall time; shift by an hour
    if t.astimezone(tz).replace(tzinfo=None) != naive:
        t = (naive + timedelta(hours=1)).replace(tzinfo=tz).astimezone(UTC)
    return t


# ------------------------------------------------------------------------------------------- truth model
class Cust:
    __slots__ = ("num", "cid", "email", "first", "last", "country", "store", "signup", "channel", "opt_in", "is_test",
                 "internal", "canon", "tax", "legacy", "employee", "anon", "dev", "app_os", "p_repeat", "gap",
                 "dup_of", "ref_code", "alias_num")

    def __init__(self, **kw):
        for k in self.__slots__:
            setattr(self, k, kw.get(k))


class Order:
    __slots__ = ("oid", "num", "cust", "canon", "store", "cur", "placed", "channel", "promo", "lines", "subtotal",
                 "discount", "shipping", "tax", "total", "status", "history", "is_test", "sub", "tracked",
                 "correction", "rdate")

    def __init__(self, **kw):
        for k in self.__slots__:
            setattr(self, k, kw.get(k))

    @property
    def merch(self) -> int:
        return self.subtotal - self.discount


class World:
    """The true world. Built deterministically from SEED; reference answers are computed from these objects."""

    def __init__(self, seed: int = SEED):
        self.seed = seed
        self.products = {p[0]: {"sku": p[0], "name": p[1], "category": p[2], "price": p[3], "cost": p[4],
                                "w": p[5], "launch": date.fromisoformat(p[6]) if p[6] else None,
                                "disc": date.fromisoformat(p[7]) if p[7] else None} for p in PRODUCTS_RAW}
        self.rename_to = {o: n for o, n, _ in SKU_RENAMES}
        self._avail_cache: dict[tuple[date, str], WTable] = {}
        self._gen_fx()
        self._gen_customers_orders()
        self._gen_subscriptions()
        self._finalize_orders()
        self._gen_refunds()
        self._gen_tickets()
        self._gen_events()
        self._gen_spend()
        self._gen_profile_updates()

    # ---------------------------------------------------------------- catalogue helpers
    def current_sku(self, sku: str) -> str:
        while sku in self.rename_to:
            sku = self.rename_to[sku]
        return sku

    def sku_at(self, cur_sku: str, d: date) -> str:
        """The code a current SKU carried on date d (walk the rename chain backwards)."""
        code = cur_sku
        while True:
            prev = [(o, e) for o, n, e in SKU_RENAMES if n == code and d < date.fromisoformat(e)]
            if not prev:
                return code
            code = prev[0][0]

    # ---------------------------------------------------------------- FX
    def _gen_fx(self):
        rng = random.Random(f"{self.seed}-fx")
        start = {"CAD": 1.3540, "GBP": 0.8270, "EUR": 0.9360, "AUD": 1.4720}
        mean = {"CAD": 1.355, "GBP": 0.80, "EUR": 0.925, "AUD": 1.50}
        hol = {date(2023, 1, 2), date(2023, 4, 7), date(2023, 4, 10), date(2023, 5, 1), date(2023, 12, 25),
               date(2023, 12, 26), date(2024, 1, 1), date(2024, 3, 29), date(2024, 4, 1), date(2024, 5, 1),
               date(2024, 12, 25), date(2024, 12, 26)}
        self.fx: dict[str, dict[date, float]] = {c: {} for c in start}
        lvl = dict(start)
        d = date(2022, 12, 1)
        while d <= D1:
            for c in start:
                lvl[c] = lvl[c] * math.exp(rng.gauss(0, 0.0042)) + 0.02 * (mean[c] - lvl[c])
            if d.weekday() < 5 and d not in hol and not (rng.random() < 0.012 and d.month != 12):
                for c in start:
                    self.fx[c][d] = round(lvl[c], 4)
            d += timedelta(days=1)
        self.fx_dates = {c: sorted(v) for c, v in self.fx.items()}
        # from 2024-07-01 the vendor publishes <currency>->USD (USD per unit), 6 decimals
        self.fx_inv = {c: {d: round(1.0 / r, 6) for d, r in v.items() if d >= FX_INVERT} for c, v in self.fx.items()}
        self.fx_corrections = []  # (currency, date, superseded preliminary value)
        for _ in range(14):
            c = rng.choice(sorted(start))
            d = rng.choice(self.fx_dates[c])
            if d >= FX_INVERT:
                self.fx_corrections.append((c, d, round(self.fx_inv[c][d] * rng.uniform(0.97, 1.03), 6)))
            else:
                self.fx_corrections.append((c, d, round(self.fx[c][d] * rng.uniform(0.97, 1.03), 4)))

    def usd(self, minor: int, cur: str, d: date) -> float:
        """Convert minor units of `cur` on reporting date d to USD (latest published rate on or before d)."""
        if cur == "USD":
            return minor / 100.0
        ds = self.fx_dates[cur]
        dd = ds[bisect.bisect_right(ds, d) - 1]
        if dd >= FX_INVERT:
            return minor / 100.0 * self.fx_inv[cur][dd]
        return minor / 100.0 / self.fx[cur][dd]

    # ---------------------------------------------------------------- customers + one-off orders
    def _new_customer(self, rng, signup: datetime, country: str | None = None, channel="?", legacy=False,
                      is_test=False, employee=False, email=None, first=None, last=None) -> Cust:
        country = country or wchoice(rng, COUNTRY_W)
        first = first or rng.choice(FIRST_NAMES)
        last = last or rng.choice(LAST_NAMES)
        if email is None:
            for attempt in range(50):
                f, la = first.lower(), last.lower().replace(" ", "").replace("'", "")
                pat = rng.random()
                if pat < 0.35:
                    local = f"{f}.{la}"
                elif pat < 0.55:
                    local = f"{f}{la}"
                elif pat < 0.7:
                    local = f"{f[0]}{la}"
                elif pat < 0.8:
                    local = f"{f}_{la}"
                else:
                    local = f"{f}.{la}{rng.randrange(1, 99)}" if rng.random() < 0.5 else f"{f}{rng.randrange(1950, 2006)}"
                if attempt > 2:
                    local += str(rng.randrange(10, 9999))
                email = f"{local}@{wchoice(rng, EMAIL_DOMAINS[country])}"
                if email not in self.emails:
                    break
        self.emails.add(email)
        if channel == "?":
            channel = wchoice(rng, CHANNELS_ACQ)
        num = 100001 + len(self.customers)
        c = Cust(num=num, cid=f"CU-{num}", email=email, first=first, last=last, country=country,
                 store=COUNTRY_STORE[country], signup=signup, channel=channel, opt_in=rng.random() < 0.58,
                 is_test=is_test, internal=False, canon=num, tax=rng.choice(TAX_RATES[country]), legacy=legacy,
                 employee=employee, anon="a-" + hexid(rng, 16), dev=hexid(rng, 12),
                 app_os="ios" if rng.random() < 0.66 else "android",
                 p_repeat=min(0.88, max(0.15, rng.gauss(0.56, 0.17))), gap=math.exp(rng.gauss(math.log(52), 0.55)),
                 dup_of=None, ref_code=None, alias_num=None)
        self.customers[num] = c
        return c

    def _avail(self, d: date, store: str) -> "WTable":
        key = (d, store)
        if key in self._avail_cache:
            return self._avail_cache[key]
        avail = []
        for sku, p in self.products.items():
            if p["category"] == "Subscription":
                continue
            if p["launch"] and d < p["launch"]:
                continue
            if p["disc"] and d > p["disc"]:
                continue
            w = p["w"]
            if sku in SEASONAL:
                (m0, d0), (m1, d1_), sw = SEASONAL[sku]
                w = sw if date(d.year, m0, d0) <= d <= date(d.year, m1, d1_) else 0
            if p["category"] == "Gifts" and d.month in (11, 12):
                w *= 2.2
            if p["category"] == "Tea" and store in ("UK", "EU"):
                w *= 1.6
            if p["launch"] and (d - p["launch"]).days < 45:
                w *= 1.8
            if w > 0:
                avail.append((sku, w))
        self._avail_cache[key] = WTable(avail)
        return self._avail_cache[key]

    def _pick_lines(self, rng, t: datetime, store: str, n: int):
        d = rdate(t)
        avail = self._avail(d, store)
        chosen: list[str] = []
        companions = {"EQ-DRIPPER-V60": ("EQ-FILTERS-100", 0.55), "EQ-GRINDER-MAN": ("COF-ETH-YIR-250", 0.35),
                      "EQ-FRENCHPRESS-8": ("COF-BRA-CER-250", 0.3), "EQ-TEAPOT-GLASS": ("TEA-EARLGREY-100", 0.3),
                      "EQ-INFUSER": ("TEA-ENGBRK-100", 0.3), "TEA-MATCHA-CER-30": ("TEA-SENCHA-100", 0.18),
                      "GFT-BREW-STARTER": ("COF-HOUSE-BLEND-250", 0.3)}
        while len(chosen) < n:
            s = avail.pick(rng)
            if s in chosen:
                if rng.random() < 0.5:
                    break
                continue
            chosen.append(s)
            comp = companions.get(s)
            if comp and rng.random() < comp[1] and comp[0] not in chosen:
                chosen.append(comp[0])
        lines = []
        for s in chosen:
            p = self.products[s]
            q = 1 if p["category"] in ("Equipment", "Gifts") and rng.random() < 0.93 else wchoice(
                rng, [(1, 78), (2, 16), (3, 4), (4, 1.4), (6, 0.6)])
            price_usd = p["price"] * (1.06 if p["category"] == "Coffee" and t >= datetime(2024, 3, 1, tzinfo=UTC) else 1.0)
            unit = local_price(round(price_usd, 2), STORE_CUR[store])
            raw = self.sku_at(s, d)
            if raw != s and rng.random() < 0.0:
                raw = s
            lines.append([s, raw, q, unit])
        # stale integrations keep sending an old code for a while after a rename
        for ln in lines:
            if ln[1] == ln[0]:
                olds = [o for o, nn, e in SKU_RENAMES if self.current_sku(nn) == ln[0]
                        and 0 <= (d - date.fromisoformat(e)).days < 75]
                if olds and rng.random() < 0.08:
                    ln[1] = olds[0]
        return lines

    def _make_order(self, rng, c: Cust, t: datetime, first: bool, channel: str | None = None, sub=None,
                    lines=None, promo=None) -> Order:
        store, cur = c.store, STORE_CUR[c.store]
        t = t.replace(microsecond=0)
        if lines is None:
            n = wchoice(rng, [(1, 47), (2, 30), (3, 14), (4, 6), (5, 3)])
            lines = self._pick_lines(rng, t, store, n)
        subtotal = sum(q * u for _, _, q, u in lines)
        d = rdate(t)
        local_d = t.astimezone(STORE_TZ[store]).date()
        if sub is None and promo is None:
            r = rng.random()
            bf = any(a <= local_d <= b for a, b in BFCM.values())
            if c.employee and r < 0.7:
                promo = "STAFF30"
            elif first and c.channel == "referral" and c.ref_code is None and r < 0.6 and self._referrers:
                promo = rng.choice(self._referrers[-400:])
            elif first and r < 0.26:
                promo = "WELCOME10"
            elif bf and r < 0.5:
                promo = "BFCM25"
            elif (date(local_d.year, 3, 15) <= local_d <= date(local_d.year, 4, 15)) and r < 0.16:
                promo = "SPRING15"
            elif local_d.month == 7 and r < 0.13:
                promo = "SUMMER20"
            elif date(local_d.year, 12, 3) <= local_d <= date(local_d.year, 12, 18) and r < 0.2:
                promo = "HOLIDAY15"
            elif r > 0.978:
                promo = "KETTLE5"
        discount = 0
        if promo:
            if promo.startswith("REF-"):
                discount = round_half_up(subtotal * 0.15)
            elif PROMOS[promo][0] == "pct":
                discount = round_half_up(subtotal * PROMOS[promo][1] / 100)
            else:
                discount = min(subtotal, PROMOS[promo][1])
        merch = subtotal - discount
        shipping = 0 if (sub or merch >= SHIP_FREE_OVER[cur]) else SHIP_FLAT[cur]
        tax = round_half_up((merch + shipping) * c.tax)
        if channel is None:
            channel = wchoice(rng, [("web", 72), ("ios", 18), ("android", 10)] if first else
                              [("web", 55), ("ios", 29), ("android", 16)])
        o = Order(oid=None, cust=c.num, canon=c.canon, store=store, cur=cur, placed=t, channel=channel, promo=promo,
                  lines=lines, subtotal=subtotal, discount=discount, shipping=shipping, tax=tax,
                  total=merch + shipping + tax, status=None, history=None, is_test=c.is_test, sub=sub,
                  tracked=rng.random() < 0.88, correction=None, rdate=d)
        self.orders.append(o)
        return o

    def _gen_customers_orders(self):
        rng = random.Random(f"{self.seed}-co")
        self.customers: dict[int, Cust] = {}
        self.emails: set[str] = set()
        self.orders: list[Order] = []
        self._referrers: list[str] = []
        self._order_count: dict[int, int] = {}
        self._sub_starts: list[tuple[datetime, int]] = []
        sched: list[tuple[datetime, int, int]] = []  # (time, seq, customer num) of next one-off order
        seq = 0

        def schedule(c: Cust, after: datetime, first=False):
            nonlocal seq
            if first:
                gap = 0.0
            else:
                if rng.random() > c.p_repeat:
                    return
                gap = c.gap * math.exp(rng.gauss(0, 0.45))
            d = (after + timedelta(days=max(2.0, gap))).astimezone(STORE_TZ[c.store]).date()
            for _ in range(60):  # seasonal thinning: busy periods pull purchases forward
                if rng.random() < season(d) / 1.6:
                    break
                d += timedelta(days=rng.randrange(1, 6))
            if d > D1 + timedelta(days=1):
                return
            t = local_instant(rng, d, STORE_TZ[c.store])
            seq += 1
            heapq.heappush(sched, (t, seq, c.num))

        # legacy customers imported from the old store (their legacy orders are not in the export)
        legacy = []
        days = sorted(date(2020, 6, 1) + timedelta(days=int(945 * math.sqrt(rng.random()))) for _ in range(2600))
        for day in days:  # the import assigned ids in signup order
            legacy.append(self._new_customer(rng, local_instant(rng, day, RTZ), channel="legacy_import", legacy=True))
        for c in legacy:
            if rng.random() < 0.55:
                d0 = D0 + timedelta(days=rng.randrange(0, 365))
                seq += 1
                heapq.heappush(sched, (local_instant(rng, d0, STORE_TZ[c.store]), seq, c.num))
        # employees and test accounts
        self.test_accounts: list[Cust] = []
        for i in range(24):
            f, la = rng.choice(FIRST_NAMES), rng.choice(LAST_NAMES)
            em = f"{f.lower()}.{la.lower().replace(' ', '').replace(chr(39), '')}@thistlekettle.com"
            if em in self.emails:
                em = em.replace("@", f"{i}@")
            c = self._new_customer(rng, local_instant(rng, D0 + timedelta(days=rng.randrange(0, 500)), RTZ),
                                   country="US", channel="organic", employee=True, email=em, first=f, last=la)
            c.gap, c.p_repeat = 35.0, 0.8
            seq += 1
            heapq.heappush(sched, (c.signup + timedelta(minutes=rng.randrange(5, 600)), seq, c.num))
        test_specs = ([("qa", i) for i in range(18)] + [("example", i) for i in range(12)] +
                      [("flag", i) for i in range(10)] + [("examplenet", i) for i in range(5)])
        for kind, i in test_specs:
            day = D0 + timedelta(days=rng.randrange(-60, 700))
            if kind == "qa":
                em = f"qa+{rng.choice(['checkout', 'sub', 'promo', 'app', 'ios', 'refund', 'tax'])}{i}@thistlekettle.com"
                f, la = "QA", f"Tester{i}"
            elif kind == "example":
                em = f"test.user{i}@example.com"
                f, la = "Test", f"User {i}"
            elif kind == "examplenet":
                em = f"loadtest{i}@example.net"
                f, la = "Load", "Test"
            else:
                f, la = rng.choice(FIRST_NAMES), rng.choice(LAST_NAMES)
                em = f"{f.lower()}.{la.lower().replace(' ', '').replace(chr(39), '')}.ops{i}@gmail.com"
            country = rng.choice(["US", "US", "US", "CA", "GB", "DE", "AU"])
            c = self._new_customer(rng, local_instant(rng, day, RTZ), country=country, channel=None, is_test=True,
                                   email=em, first=f, last=la)
            c.internal = kind == "flag" or rng.random() < 0.3
            self.test_accounts.append(c)

        dup_plan: list[tuple[datetime, Cust]] = []
        d = D0
        while d <= D1:
            tyr = (d - D0).days / 365.0
            lam = 10.4 * (1 + 0.42 * tyr) * season(d)
            for _ in range(poisson(rng, lam)):
                country = wchoice(rng, COUNTRY_W)
                t = local_instant(rng, d, STORE_TZ[COUNTRY_STORE[country]])
                c = self._new_customer(rng, t, country=country)
                r = rng.random()
                if r < 0.78:
                    first_t = t + timedelta(seconds=rng.randrange(90, 1500))
                    o = self._make_order(rng, c, first_t, True)
                    self._after_order(rng, c, o, schedule)
                elif r < 0.9:
                    seq += 1
                    t2 = t + timedelta(days=rng.uniform(1, 90))
                    if t2 < datetime(2025, 1, 1, tzinfo=UTC):
                        heapq.heappush(sched, (local_instant(rng, t2.astimezone(STORE_TZ[c.store]).date(),
                                                         STORE_TZ[c.store]), seq, c.num))
                if c.channel == "referral" or rng.random() < 0.06:
                    c.ref_code = f"REF-{c.first.upper()[:6]}{rng.randrange(10, 99)}"
                    self._referrers.append(c.ref_code)
                if rng.random() < 0.028:
                    dup_plan.append((t + timedelta(days=rng.uniform(20, 420)), c))
            # BFCM win-back: dormant customers return for the sale
            for y, (a, b) in BFCM.items():
                if d == a:
                    pool = [c for c in self.customers.values() if not c.is_test and c.signup < datetime(
                        y, 11, 1, tzinfo=UTC) and not c.dup_of]
                    for c in rng.sample(pool, min(len(pool), 260 if y == 2023 else 420)):
                        dd = a + timedelta(days=rng.randrange(0, 4))
                        seq += 1
                        heapq.heappush(sched, (local_instant(rng, dd, STORE_TZ[c.store]), seq, c.num))
            # duplicate accounts get created (same person, email typed differently)
            while dup_plan and min(x[0] for x in dup_plan) < datetime(d.year, d.month, d.day, tzinfo=UTC) + timedelta(days=1):
                dup_plan.sort(key=lambda x: x[0])
                t, orig = dup_plan.pop(0)
                if t.date() > D1:
                    continue
                e = orig.email
                local, dom = e.split("@")
                variant = rng.choice([e.upper(), local.capitalize() + "@" + dom, local + "@" + dom.capitalize(),
                                      " " + e, e + " ", local.title() + "@" + dom.upper()])
                if variant == e:
                    variant = " " + e
                t = t.replace(microsecond=0)
                dc = self._new_customer(rng, t, country=orig.country, channel=wchoice(rng, CHANNELS_ACQ),
                                        email=variant, first=orig.first if rng.random() < 0.8 else orig.first[:3],
                                        last=orig.last)
                self.emails.discard(variant)
                dc.dup_of, dc.canon = orig.num, orig.num
                dc.store, dc.tax, dc.anon = orig.store, orig.tax, orig.anon
                dc.p_repeat, dc.gap = orig.p_repeat, orig.gap
                orig.alias_num = dc.num
                if rng.random() < 0.5:
                    seq += 1
                    heapq.heappush(sched, (t + timedelta(minutes=rng.randrange(2, 30)), seq, dc.num))
            # scheduled one-off orders whose (local) day has arrived
            end_of_day = datetime(d.year, d.month, d.day, tzinfo=UTC) + timedelta(days=1)
            while sched and sched[0][0] < end_of_day:
                t, _, num = heapq.heappop(sched)
                if t >= SNAPSHOT:
                    continue
                c = self.customers[num]
                buyer = c
                if c.alias_num and rng.random() < 0.5:  # the person sometimes logs into the duplicate account
                    buyer = self.customers[c.alias_num]
                first = self._order_count.get(c.canon, 0) == 0 and not self.customers[c.canon].legacy
                o = self._make_order(rng, buyer, t, first=first)
                self._after_order(rng, self.customers[c.canon], o, schedule)
            d += timedelta(days=1)
        # test-account orders (QA runs; some even reach paid/shipped)
        for c in self.test_accounts:
            for _ in range(rng.randrange(3, 16)):
                t = local_instant(rng, D0 + timedelta(days=rng.randrange(0, 731)), RTZ)
                if t < c.signup:
                    t = c.signup + timedelta(hours=rng.randrange(1, 300))
                if t >= SNAPSHOT:
                    continue
                n = rng.randrange(1, 3)
                self._make_order(rng, c, t, False, lines=self._pick_lines(rng, t, c.store, n))

    def _after_order(self, rng, canon_c: Cust, o: Order, schedule):
        self._order_count[canon_c.num] = self._order_count.get(canon_c.num, 0) + 1
        schedule(canon_c, o.placed)
        if self._order_count[canon_c.num] == 1 and not canon_c.is_test:
            p = 0.09 if not canon_c.employee else 0.3
            if rng.random() < p:
                self._sub_starts.append((o.placed + timedelta(days=rng.uniform(0, 40), seconds=rng.randrange(3600)),
                                         canon_c.num if rng.random() < 0.85 or not canon_c.alias_num else canon_c.alias_num))

    # ---------------------------------------------------------------- subscriptions (+ renewal orders)
    def _gen_subscriptions(self):
        rng = random.Random(f"{self.seed}-sub")
        starts = list(self._sub_starts)
        legacy = [c for c in self.customers.values() if c.legacy]
        for c in rng.sample(legacy, 150):
            starts.append((local_instant(rng, date(2022, 2, 1) + timedelta(days=rng.randrange(0, 330)), RTZ), c.num))
        for c in rng.sample(self.test_accounts, 9):
            starts.append((max(c.signup, datetime(2023, 1, 5, tzinfo=UTC)) + timedelta(days=rng.randrange(0, 500)),
                           c.num))
        starts = [s for s in starts if s[0] < SNAPSHOT - timedelta(days=1)]
        starts.sort()
        self.subs: list[dict[str, Any]] = []
        for i, (t0, num) in enumerate(starts):
            t0 = t0.replace(microsecond=0)
            c = self.customers[num]
            cur = STORE_CUR[c.store]
            sid = f"SUB-{20001 + i}"
            plan = wchoice(rng, [("starter", 34), ("classic", 46), ("connoisseur", 20)])
            ev: list[tuple[str, datetime, str | None, datetime | None]] = [("started", t0, plan, None)]
            anchor = t0.day
            k, bill_t, paused, resume_at = 0, t0, False, None
            while bill_t < SNAPSHOT:
                if not paused and bill_t >= datetime(2023, 1, 1, tzinfo=RTZ):
                    price = PLAN_PRICES[cur][plan][0 if bill_t < PRICE_CHANGE else 1]
                    sku = PLAN_SKU[plan]
                    self._make_order(rng, c, bill_t, False, channel="subscription", sub=sid,
                                     lines=[[sku, sku, 1, price]])
                nxt = add_months(t0, k + 1, anchor)
                if paused:
                    if resume_at < nxt:
                        ev.append(("resumed", resume_at, None, None))
                        paused = False
                    elif rng.random() < 0.12:
                        tc = bill_t + (nxt - bill_t) * rng.random()
                        ev.append(("cancelled", tc, None, tc))
                        break
                else:
                    u = rng.random()
                    hz = 0.052 if (bill_t - t0).days > 60 else 0.085
                    if u < hz:
                        tc = bill_t + (nxt - bill_t) * rng.uniform(0.05, 0.95)
                        ev.append(("cancelled", tc, None, nxt))
                        break
                    elif u < hz + 0.024:
                        tp = bill_t + (nxt - bill_t) * rng.uniform(0.05, 0.95)
                        ev.append(("paused", tp, None, None))
                        paused = True
                        resume_at = tp + timedelta(days=rng.uniform(22, 100), seconds=rng.randrange(3600))
                    elif u < hz + 0.024 + 0.032:
                        tp = bill_t + (nxt - bill_t) * rng.uniform(0.05, 0.95)
                        up = {"starter": ["classic", "connoisseur"], "classic": ["connoisseur"], "connoisseur": []}[plan]
                        down = {"starter": [], "classic": ["starter"], "connoisseur": ["classic", "starter"]}[plan]
                        choices = (up if (rng.random() < 0.62 and up) or not down else down)
                        new = rng.choice(choices)
                        ev.append(("plan_changed", tp, new, None))
                        plan = new
                k += 1
                bill_t = nxt
            ev = [(a, b.replace(microsecond=0), p_, e.replace(microsecond=0) if e else None) for a, b, p_, e in ev]
            ev = [e for e in ev if e[1] < SNAPSHOT]
            self.subs.append({"sid": sid, "cust": num, "canon": c.canon, "cur": cur, "events": ev,
                              "is_test": c.is_test, "anchor": anchor})

    # ---------------------------------------------------------------- order ids + lifecycle versions
    def _finalize_orders(self):
        rng = random.Random(f"{self.seed}-life")
        early = datetime(2023, 12, 24, tzinfo=UTC)
        for o in self.orders:  # old-platform rows carry naive store-local times: ambiguous ones mean fold=0
            if o.placed < early:
                o.placed = fold0(o.placed, STORE_TZ[o.store])
                o.rdate = rdate(o.placed)
        self.orders = [o for o in self.orders if datetime(2023, 1, 1, tzinfo=RTZ) <= o.placed < SNAPSHOT]
        self.orders.sort(key=lambda o: (o.placed, o.cust))
        for i, o in enumerate(self.orders):
            o.oid = 1000001 + i
            t = o.placed
            h = [{"status": "pending_payment", "t": t}]
            u = rng.random()
            if o.sub:
                fail = u < 0.02
            else:
                fail = u < 0.016
            stuck = (not o.sub) and 0.016 <= u < 0.020
            if stuck:
                pass
            elif fail:
                h.append({"status": "payment_failed", "t": t + timedelta(seconds=rng.randrange(20, 400))})
            else:
                tp = t + timedelta(seconds=rng.randrange(15, 600))
                h.append({"status": "paid", "t": tp})
                if (not o.sub) and rng.random() < 0.026:
                    h.append({"status": "cancelled", "t": tp + timedelta(minutes=rng.randrange(20, 2400))})
                else:
                    ts = tp + timedelta(hours=rng.uniform(16, 70))
                    h.append({"status": "shipped", "t": ts})
                    h.append({"status": "delivered", "t": ts + timedelta(hours=rng.uniform(40, 190))})
            for x in h:
                x["t"] = x["t"].replace(microsecond=0)
            h = [x for x in h if x["t"] < SNAPSHOT]
            o.history = h
            o.status = h[-1]["status"]
            if (o.status in ("shipped", "delivered") and not o.sub and not o.promo and rng.random() < 0.013):
                tc = h[-1]["t"] + timedelta(hours=rng.uniform(5, 260))
                if tc < SNAPSHOT:
                    new_disc = round_half_up(o.subtotal * 0.10)
                    tc = tc.replace(microsecond=0)
                    o.correction = {"t": tc, "old_discount": o.discount}
                    o.discount, o.promo = new_disc, "SERVICE10"
                    c = self.customers[o.cust]
                    o.tax = round_half_up((o.subtotal - o.discount + o.shipping) * c.tax)
                    o.total = o.subtotal - o.discount + o.shipping + o.tax
                    h.append({"status": o.status, "t": tc, "correction": True})
        self.order_by_id = {o.oid: o for o in self.orders}

    def is_valid(self, o: Order) -> bool:
        return self.is_valid_status(o.status) and not o.is_test

    # ---------------------------------------------------------------- refunds + chargebacks
    def _gen_refunds(self):
        rng = random.Random(f"{self.seed}-ref")
        out = []
        for o in self.orders:
            if o.status not in ("shipped", "delivered"):
                continue
            base_t = o.history[-1]["t"]
            has_eq = any(self.products[s]["category"] == "Equipment" for s, *_ in o.lines)
            p = 0.026 + (0.03 if has_eq else 0) + (0.012 if o.sub else 0) + (0.05 if o.is_test else 0)
            if rng.random() < p:
                t = (base_t + timedelta(hours=rng.uniform(20, 26 * 24))).replace(microsecond=0)
                if t >= SNAPSHOT:
                    continue
                if rng.random() < 0.42 or len(o.lines) == 1 and rng.random() < 0.5:
                    amt = o.merch
                else:
                    ln = rng.choice(o.lines)
                    amt = round_half_up(ln[2] * ln[3] * (1 - o.discount / o.subtotal))
                    if ln[2] > 1 and rng.random() < 0.5:
                        amt = round_half_up(ln[3] * (1 - o.discount / o.subtotal))
                reason = rng.choice(REFUND_REASONS)
                r = rng.random()
                tp = (t + timedelta(hours=rng.uniform(2, 100))).replace(microsecond=0)
                if r < 0.03:
                    vers = [("pending", t), ("failed", tp)]
                elif tp >= SNAPSHOT or r > 0.985:
                    vers = [("pending", t)]
                else:
                    vers = [("pending", t), ("processed", tp)]
                vers = [v for v in vers if v[1] < SNAPSHOT]
                out.append({"order": o.oid, "type": "refund", "amount": amt, "cur": o.cur, "reason": reason,
                            "created": t, "versions": vers})
                if vers[-1][0] == "processed" and vers[-1][1] >= MIGRATION:
                    o.history.append({"status": "refunded" if amt >= o.merch else "partially_refunded",
                                      "t": vers[-1][1] + timedelta(seconds=rng.randrange(1, 90))})
                    assert o.history[-1]["t"] > o.history[-2]["t"]
                    o.history = [x for x in o.history if x["t"] < SNAPSHOT]
                    o.status = o.history[-1]["status"]
            elif rng.random() < 0.0035 and not o.sub:
                t = (o.placed + timedelta(days=rng.uniform(18, 75))).replace(microsecond=0)
                if t >= SNAPSHOT:
                    continue
                tp = (t + timedelta(days=rng.uniform(5, 40))).replace(microsecond=0)
                fin = "processed" if rng.random() < 0.78 else "reversed"
                vers = [("pending", t)] + ([(fin, tp)] if tp < SNAPSHOT else [])
                out.append({"order": o.oid, "type": "chargeback", "amount": o.merch, "cur": o.cur,
                            "reason": rng.choice(["fraudulent", "product_not_received", "unrecognized"]),
                            "created": t, "versions": vers})
        out.sort(key=lambda r: (r["created"], r["order"]))
        for i, r in enumerate(out):
            r["rid"] = f"RF-{300001 + i}"
            r["status"] = r["versions"][-1][0]
        self.refunds = out

    def is_valid_status(self, s: str) -> bool:
        return s in ("paid", "shipped", "delivered", "refunded", "partially_refunded")

    # ---------------------------------------------------------------- support tickets
    def _gen_tickets(self):
        rng = random.Random(f"{self.seed}-tix")
        raw: list[dict[str, Any]] = []
        refund_orders = {r["order"]: r for r in self.refunds if r["type"] == "refund"}
        for o in self.orders:
            c = self.customers[o.cust]
            if o.oid in refund_orders and rng.random() < 0.55:
                r = refund_orders[o.oid]
                t = r["created"] - timedelta(hours=rng.uniform(3, 90))
                if t <= o.placed:
                    t = o.placed + timedelta(hours=rng.uniform(1, 10))
                cat = {"damaged_in_transit": "damaged_item", "wrong_item": "wrong_item", "missing_item": "wrong_item",
                       "late_delivery": "shipping_delay"}.get(r["reason"], "return_request")
                raw.append({"t": t, "cust": c, "cat": cat, "order": o.oid})
            elif self.is_valid_status(o.status) and rng.random() < (0.042 if not o.sub else 0.02):
                t = o.placed + timedelta(hours=rng.uniform(2, 14 * 24))
                cat = wchoice(rng, [("shipping_delay", 34), ("product_question", 14), ("billing", 9),
                                    ("wrong_item", 6), ("damaged_item", 9), ("account", 5),
                                    ("subscription", 18 if o.sub else 1), ("return_request", 8)])
                raw.append({"t": t, "cust": c, "cat": cat, "order": o.oid})
        reals = [c for c in self.customers.values() if not c.is_test]
        for _ in range(950):
            c = rng.choice(reals)
            t = max(c.signup, datetime(2023, 1, 1, tzinfo=RTZ)) + timedelta(hours=rng.uniform(1, 9000))
            raw.append({"t": t, "cust": c, "cat": wchoice(rng, [("account", 30), ("product_question", 40),
                                                                 ("billing", 10), ("subscription", 10)]), "order": None})
        for i in range(400):
            f, la = rng.choice(FIRST_NAMES).lower(), rng.choice(LAST_NAMES).lower().replace(" ", "").replace("'", "")
            em = f"{f}.{la}{rng.randrange(1, 999)}@{rng.choice(['gmail.com', 'yahoo.com', 'outlook.com', 'icloud.com'])}"
            if em in self.emails:
                continue
            t = datetime(2023, 1, 1, tzinfo=RTZ) + timedelta(hours=rng.uniform(1, 17500))
            raw.append({"t": t, "cust": None, "email": em, "cat": rng.choice(["product_question", "shipping_delay",
                                                                               "account", "billing"]), "order": None})
        for i in range(150):
            em = rng.choice(["seo", "growth", "promo", "win", "crypto", "info", "deals"]) + str(rng.randrange(100, 9999)) \
                 + "@" + rng.choice(["mailer-pro.biz", "bestseo.top", "fastloans.click", "gmail.com", "outreachly.io"])
            t = datetime(2023, 1, 1, tzinfo=RTZ) + timedelta(hours=rng.uniform(1, 17500))
            raw.append({"t": t, "cust": None, "email": em, "cat": "spam", "order": None})
        for c in self.test_accounts:
            for _ in range(rng.randrange(0, 3)):
                t = max(c.signup, datetime(2023, 1, 1, tzinfo=RTZ)) + timedelta(hours=rng.uniform(1, 12000))
                raw.append({"t": t, "cust": c, "cat": rng.choice(TICKET_CATS), "order": None})
        raw = [x for x in raw if datetime(2023, 1, 1, tzinfo=RTZ) <= x["t"] < SNAPSHOT]
        raw.sort(key=lambda x: x["t"])

        def biz(t: datetime, urgent: bool) -> datetime:
            loc = t.astimezone(NYTZ)
            if urgent and rng.random() < 0.7:
                return t
            if loc.hour < 8 or loc.hour >= 20 or (loc.weekday() >= 5 and rng.random() < 0.8):
                d = loc.date() + timedelta(days=1 if loc.hour >= 20 else 0)
                while d.weekday() >= 5 and rng.random() < 0.8:
                    d += timedelta(days=1)
                return datetime(d.year, d.month, d.day, 8, 0, tzinfo=NYTZ).astimezone(UTC) + timedelta(
                    minutes=rng.uniform(1, 150))
            return t

        self.tickets = []
        for i, x in enumerate(raw):
            t = fold0(x["t"].replace(microsecond=0) - timedelta(seconds=x["t"].second), NYTZ)
            if x["cat"] == "spam":
                pri, ch = "low", wchoice(rng, [("email", 80), ("web_form", 20)])
            else:
                pri = wchoice(rng, [("urgent", 4), ("high", 16), ("normal", 62), ("low", 18)])
                ch = wchoice(rng, [("email", 48), ("chat", 27), ("web_form", 15), ("phone", 10)])
            med = {"urgent": 0.6, "high": 2.5, "normal": 7.0, "low": 16.0}[pri]
            if ch == "chat":
                med *= 0.15
            if ch == "phone":
                med = 0.02
            fr = None
            if not (x["cat"] == "spam" and rng.random() < 0.85) and rng.random() > 0.035:
                fr = t + timedelta(hours=med * math.exp(rng.gauss(0, 0.8)))
                if ch != "phone":
                    fr = biz(fr, pri == "urgent")
                fr = fold0(fr.replace(microsecond=0) - timedelta(seconds=fr.second), NYTZ)
                if fr <= t:
                    fr = t + timedelta(minutes=1)
            res = None
            if fr is not None:
                res = fr + timedelta(hours=math.exp(rng.gauss(math.log(9 if x["cat"] != "spam" else 0.5), 1.1)))
                res = fold0(res.replace(microsecond=0) - timedelta(seconds=res.second), NYTZ)
                if res <= fr:
                    res = fr + timedelta(minutes=2)
                if res >= SNAPSHOT or rng.random() < 0.02:
                    res = None
            if fr is not None and fr >= SNAPSHOT:
                fr, res = None, None
            status = ("closed" if rng.random() < 0.6 else "solved") if res else ("pending" if fr else "new")
            csat = None
            if res and x["cat"] != "spam" and rng.random() < 0.37:
                hrs = (res - t).total_seconds() / 3600
                base = 4.6 - 0.018 * hrs - (0.6 if x["cat"] in ("damaged_item", "wrong_item") else 0)
                csat = max(1, min(5, int(round(base + rng.gauss(0, 0.9)))))
            c = x["cust"]
            email = c.email if c else x["email"]
            self.tickets.append({
                "tid": f"ZD-{48001 + i}", "created": t, "first_response": fr, "resolved": res, "status": status,
                "priority": pri, "channel": ch, "category": x["cat"], "csat": csat, "email": email,
                "cust": c.num if c else None, "canon": c.canon if c else None, "is_test": bool(c and c.is_test),
                "order": x["order"]})

    # ---------------------------------------------------------------- clickstream (November 2024)
    def _gen_events(self):
        rng = random.Random(f"{self.seed}-ev")
        lo, hi = EV_START - timedelta(hours=3), EV_END + timedelta(hours=3)
        catalog = [(s, p["w"] + 0.3) for s, p in self.products.items() if p["category"] not in ("Subscription",)
                   and not (p["disc"] and p["disc"] < date(2024, 11, 1)) and s not in ("COF-BLD-CB-500", "TEA-ICED-HIB-100")]
        catalog.append(("COF-BLD-HOL-250", 7))
        dev_ver: dict[str, tuple[str, datetime | None]] = {}
        busy: dict[str, list[tuple[datetime, datetime]]] = defaultdict(list)
        sessions: list[dict[str, Any]] = []

        def app_version(dev: str) -> tuple[str, datetime | None]:
            if dev not in dev_ver:
                base = wchoice(rng, [("5.1.4", 9), ("5.2.3", 29), ("5.3.1", 62)])
                up = (datetime(2024, 11, 18, 15, tzinfo=UTC) + timedelta(hours=rng.uniform(0, 400))
                      if rng.random() < 0.7 else None)
                dev_ver[dev] = (base, up)
            return dev_ver[dev]

        def gap(med=35.0):
            return timedelta(milliseconds=int(1000 * min(900.0, max(2.0, med * math.exp(rng.gauss(0, 0.9))))))

        def page_for(sku):
            return "/products/" + sku.lower()

        def build(start: datetime, platform: str, steps: list[tuple[str, str | None, int | None]]):
            evs, t = [], start
            for typ, sku, oid in steps:
                evs.append([t, typ, sku, oid])
                t = t + gap()
            return evs

        def free_slot(key: str, start: datetime, dur: timedelta) -> datetime | None:
            for _ in range(8):
                ok = all(start > b + timedelta(minutes=31) or start + dur < a - timedelta(minutes=31)
                         for a, b in busy[key])
                if ok:
                    busy[key].append((start, start + dur))
                    return start
                start += timedelta(hours=rng.uniform(2, 9))
            return None

        def browse_steps(platform: str, n_prod: int, atc: bool, checkout: bool):
            st = [("page_view" if platform == "web" else "app_open", None, None)]
            for _ in range(int(rng.random() * 2.2)):
                st.append(("page_view" if platform == "web" else "screen_view", None, None))
            prods = [wchoice(rng, catalog) for _ in range(n_prod)]
            for s in prods:
                st.append(("product_view", s, None))
            if atc and prods:
                for s in prods[: 1 + int(rng.random() * 1.6)]:
                    st.append(("add_to_cart", s, None))
                if checkout:
                    st.append(("begin_checkout", None, None))
            return st

        # 1) sessions that end in a purchase (tracked web/app orders)
        for o in self.orders:
            if not (lo <= o.placed < hi) or o.sub or not o.tracked:
                continue
            c = self.customers[o.cust]
            plat = o.channel
            skus = [ln[0] for ln in o.lines]
            st = [("page_view" if plat == "web" else "app_open", None, None)]
            extra = [wchoice(rng, catalog) for _ in range(int(rng.random() * 3))]
            for s in skus + extra:
                st.append(("product_view", s, None))
            for s in skus:
                st.append(("add_to_cart", s, None))
            st += [("begin_checkout", None, None), ("purchase", None, o.oid)]
            evs = build(o.placed, plat, st)
            shift = evs[-1][0] - o.placed
            for e in evs:
                e[0] -= shift
            key = c.anon if plat == "web" else (c.dev if plat == c.app_os else c.dev[::-1])
            if plat != "web":
                busy[key].append((evs[0][0], evs[-1][0]))
            login_at = 0 if plat != "web" else (len(evs) if rng.random() < 0.18 else rng.randrange(0, len(evs) - 1))
            sessions.append({"platform": plat, "key": key, "cust": c.num, "login_at": login_at, "events": evs,
                             "ua": rng.choice(HUMAN_UA), "ip": None, "kind": "test" if c.is_test else "human",
                             "internal_ip": c.is_test and rng.random() < 0.5})
        n_purchase = len(sessions)
        # 2) browsing sessions without a purchase
        reals = [c for c in self.customers.values() if not c.is_test and not c.dup_of and c.signup < EV_START]
        anon_pool = ["a-" + hexid(rng, 16) for _ in range(16000)]
        anon_dev = {"ios": [hexid(rng, 12) for _ in range(2300)], "android": [hexid(rng, 12) for _ in range(1200)]}
        n_browse = int(n_purchase * 15)
        days = [(EV_START + timedelta(days=i)) for i in range(-1, 31)]
        dayw = [season(rdate(d) + timedelta(days=0)) for d in days]
        for _ in range(n_browse):
            d = days[wchoice(rng, list(enumerate(dayw)))]
            t = local_instant(rng, rdate(d), RTZ) + timedelta(milliseconds=rng.randrange(1000))
            if not (lo <= t < hi):
                continue
            known = rng.random() < 0.38
            c = rng.choice(reals) if known else None
            if known:
                plat = "web" if rng.random() < 0.58 else c.app_os
                key = c.anon if plat == "web" else c.dev
            else:
                plat = wchoice(rng, [("web", 82), ("ios", 12), ("android", 6)])
                key = rng.choice(anon_pool[: int(len(anon_pool) * math.sqrt(rng.random())) + 1]) if plat == "web" \
                    else rng.choice(anon_dev[plat])
            n_prod = wchoice(rng, [(0, 30), (1, 30), (2, 18), (3, 11), (4, 6), (6, 5)])
            atc = rng.random() < 0.16
            chk = atc and rng.random() < 0.33
            st = browse_steps(plat, n_prod, atc, chk)
            evs = build(t, plat, st)
            if plat != "web":
                t2 = free_slot(key, t, evs[-1][0] - evs[0][0])
                if t2 is None:
                    continue
                sh = t2 - t
                for e in evs:
                    e[0] += sh
            login_at = (rng.randrange(0, len(evs)) if (known and plat == "web" and rng.random() < 0.55) else
                        (0 if known and plat != "web" and rng.random() < 0.85 else len(evs)))
            sessions.append({"platform": plat, "key": key, "cust": c.num if c else None, "login_at": login_at,
                             "events": evs, "ua": rng.choice(HUMAN_UA), "ip": None, "kind": "human",
                             "internal_ip": False})
        # 3) bots (web only)
        for _ in range(int(n_purchase * 1.1)):
            d = days[rng.randrange(len(days))]
            t = d + timedelta(seconds=rng.uniform(0, 86400))
            if not (lo <= t < hi):
                continue
            st = []
            for _ in range(rng.randrange(3, 40)):
                st.append(("product_view", wchoice(rng, catalog), None) if rng.random() < 0.6 else ("page_view", None, None))
            evs, tt = [], t
            for typ, s, oid in st:
                evs.append([tt, typ, s, oid])
                tt += timedelta(milliseconds=rng.randrange(300, 4000))
            sessions.append({"platform": "web", "key": "a-" + hexid(rng, 16), "cust": None, "login_at": len(evs),
                             "events": evs, "ua": rng.choice(BOT_UA), "ip": None, "kind": "bot", "internal_ip": False})
        # 4) staff browsing from the office network
        staff = [c for c in self.customers.values() if c.employee]
        for _ in range(int(n_purchase * 0.25)):
            d = days[rng.randrange(1, len(days) - 1)]
            t = local_instant(rng, rdate(d), RTZ)
            c = rng.choice(staff)
            evs = build(t, "web", browse_steps("web", rng.randrange(0, 5), rng.random() < 0.3, False))
            sessions.append({"platform": "web", "key": c.anon, "cust": c.num if rng.random() < 0.6 else None,
                             "login_at": 0, "events": evs, "ua": rng.choice(HUMAN_UA), "ip": None,
                             "kind": "internal", "internal_ip": True})
        # finalize ids, ips, app versions, dedupe-bug duplicates
        sessions.sort(key=lambda s: s["events"][0][0])
        for s in sessions:
            s["sid"] = "s_" + hexid(rng, 16)
            if s["platform"] != "web":
                app_version(s["key"])
            if s["internal_ip"]:
                s["ip"] = (f"10.20.{rng.randrange(0, 40)}.{rng.randrange(1, 254)}" if rng.random() < 0.6 else
                           f"198.51.100.{rng.randrange(1, 254)}")
            elif s["kind"] == "bot":
                s["ip"] = f"{rng.choice([34, 35, 52, 54, 66, 157, 207])}.{rng.randrange(256)}.{rng.randrange(256)}.{rng.randrange(1, 255)}"
            else:
                s["ip"] = f"{rng.choice([24, 47, 67, 71, 73, 76, 81, 86, 92, 98, 101, 108, 142, 174, 203])}." \
                          f"{rng.randrange(256)}.{rng.randrange(256)}.{rng.randrange(1, 255)}"
            for e in s["events"]:
                e.append(hexid(rng, 20) if s["platform"] == "web" else hexid(rng, 16))
                e[0] = e[0].replace(microsecond=(e[0].microsecond // 1000) * 1000)
        self.sessions = sessions
        self.dev_ver = dev_ver

    def app_ver_at(self, dev: str, t: datetime) -> str:
        base, up = self.dev_ver[dev]
        return "5.4.0" if (up is not None and t >= up) else base

    def _gen_profile_updates(self):
        rng = random.Random(f"{self.seed}-prof")
        self.opt_updates: dict[int, datetime] = {}
        for c in self.customers.values():
            if rng.random() < 0.07:
                t = max(c.signup, datetime(2023, 1, 1, tzinfo=UTC)) + timedelta(days=rng.uniform(1, 600))
                if t < SNAPSHOT:
                    self.opt_updates[c.num] = t.replace(microsecond=0)
                    c.opt_in = (not c.opt_in) if rng.random() < 0.8 else c.opt_in

    # ---------------------------------------------------------------- marketing spend
    def _gen_spend(self):
        rng = random.Random(f"{self.seed}-mkt")
        newc: Counter = Counter()
        for c in self.customers.values():
            if c.is_test or c.dup_of or c.channel not in PAID_CHANNELS:
                continue
            m = c.signup.astimezone(RTZ).strftime("%Y-%m")
            newc[(m, c.channel, c.store)] += 1
        cac = {"paid_search": 41.0, "paid_social": 57.0, "affiliate": 23.0, "email": 8.5}
        self.spend = []
        for y in (2023, 2024):
            for mth in range(1, 13):
                m = f"{y}-{mth:02d}"
                for ch in PAID_CHANNELS:
                    for st in STORES:
                        n = newc[(m, ch, st)]
                        if n == 0 and rng.random() < 0.7:
                            continue
                        base = cac[ch] * (n + rng.uniform(0.5, 3)) * math.exp(rng.gauss(0, 0.18))
                        amt = round(base * PRICE_FX[STORE_CUR[st]], 2)
                        self.spend.append({"month": m, "channel": ch, "store": st, "cur": STORE_CUR[st],
                                           "amount": amt})


# ------------------------------------------------------------------------------------------- export layer
EPOCH = datetime(1970, 1, 1, tzinfo=UTC)


def epoch_ms(t: datetime) -> int:
    return (t - EPOCH) // timedelta(milliseconds=1)


def _iso_z(t: datetime) -> str:
    return t.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _csv(header: list[str], rows: list[list[Any]]) -> bytes:
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(header)
    for r in rows:
        w.writerow(["" if v is None else v for v in r])
    return buf.getvalue().encode()


def _gz(text: str) -> bytes:
    return gzip.compress(text.encode(), compresslevel=6, mtime=0)


def export(w: World) -> tuple[dict[str, bytes], dict[str, Any]]:
    """Write the world out as messy export files. Returns ({path: bytes}, metadata about the dirt)."""
    rng = random.Random(f"{w.seed}-export")
    files: dict[str, bytes] = {}
    meta: dict[str, Any] = {}

    def nullish():
        return rng.choice(NULLS)

    def cust_ref(num: int, style=None) -> str:
        r = rng.random() if style is None else style
        if r < 0.6:
            return f"CU-{num}"
        if r < 0.7:
            return f"cu-{num}"
        if r < 0.8:
            return f"CU{num}"
        if r < 0.95:
            return str(num)
        return f" CU-{num} "

    # ---- customers.csv
    rows = []
    for c in w.customers.values():
        email = c.email
        if not c.dup_of and rng.random() < 0.06:
            loc, dom = email.split("@")
            email = loc.title() + "@" + dom
        country = c.country if rng.random() < 0.8 else rng.choice(COUNTRY_ALIASES[c.country])
        if c.legacy:
            signup = c.signup.astimezone(UTC).strftime("%Y-%m-%d %H:%M:%S")
        else:
            signup = _iso_z(c.signup) if rng.random() < 0.75 else c.signup.astimezone(UTC).isoformat()
        ch = nullish() if c.channel is None else (c.channel if rng.random() < 0.8 else rng.choice(CHANNEL_ALIASES[c.channel]))
        internal = (rng.choice(["true", "TRUE", "1", "yes", "Y"]) if c.internal else
                    rng.choice(["false", "false", "0", "no", "", "", "NULL", "N"]))
        upd = c.num in w.opt_updates
        opt0 = (not c.opt_in) if upd else c.opt_in

        def optstr(v):
            if rng.random() < 0.04:
                return nullish() if not v else "true"
            return rng.choice(["true", "1", "yes", "Y", "TRUE"] if v else ["false", "0", "no", "N", "FALSE"])
        base = [c.cid, email, c.first, c.last, country, signup, ch, optstr(opt0), internal,
                _iso_z(c.signup + timedelta(seconds=rng.randrange(0, 5)))]
        rows.append(base)
        if upd:
            r2 = list(base)
            r2[7] = optstr(c.opt_in) if c.opt_in else rng.choice(["false", "0", "no", "N", "FALSE"])
            r2[9] = _iso_z(w.opt_updates[c.num])
            rows.append(r2)
    # profile-update rows sit in a later export batch at the end of the file; a few exact duplicates
    seen_ids: set[str] = set()
    main, late = [], []
    for r in rows:
        (late if r[0] in seen_ids else main).append(r)
        seen_ids.add(r[0])
    late.sort(key=lambda r: r[9])
    allr = main + late
    dups = [list(r) for r in allr if rng.random() < 0.012]
    meta["customers_exact_dup_rows"] = len(dups)
    for r in dups:
        allr.insert(rng.randrange(len(allr)), r)
    files["data/customers.csv"] = _csv(["customer_id", "email", "first_name", "last_name", "country", "signup_at",
                                        "acquisition_channel", "marketing_opt_in", "is_internal", "updated_at"], allr)

    # ---- orders (two platforms)
    def amounts_at(o: Order, ver: dict) -> tuple[int, int, int, int, str | None]:
        """(discount, tax, total, shipping, promo) as of a version (before a correction the old values applied)."""
        if o.correction and ver["t"] < o.correction["t"]:
            disc = o.correction["old_discount"]
            tax = round_half_up((o.subtotal - disc + o.shipping) * w.customers[o.cust].tax)
            return disc, tax, o.subtotal - disc + o.shipping + tax, o.shipping, None
        return o.discount, o.tax, o.total, o.shipping, o.promo

    def promo_str(p):
        if p is None:
            return nullish()
        r = rng.random()
        return p if r < 0.85 else (p.lower() if r < 0.93 else f" {p} ")

    def status_v1(s):
        r = rng.random()
        return s if r < 0.8 else (s.capitalize() if r < 0.9 else s.upper() + (" " if rng.random() < 0.3 else ""))

    v1_rows, v1_lines, v2_rows = [], [], []
    v1_orders, v2_orders = set(), set()
    early = datetime(2023, 12, 24, tzinfo=UTC)
    for o in w.orders:
        h = o.history
        pre = [v for v in h if v["t"] < MIGRATION]
        post = [v for v in h if v["t"] >= MIGRATION]
        if pre:
            v1_orders.add(o.oid)
            keep = [v for i, v in enumerate(pre) if i == len(pre) - 1 or rng.random() < 0.55]
            cref = cust_ref(o.cust)
            store_tz = STORE_TZ[o.store]
            for v in keep:
                disc, tax, tot, ship, promo = amounts_at(o, v)
                cur = o.cur if rng.random() > 0.03 else o.cur.lower()
                ch = o.channel if rng.random() > 0.05 else {"web": "Web", "ios": "iOS", "android": "Android",
                                                            "subscription": "Subscription"}[o.channel]
                v1_rows.append([str(o.oid), cref if rng.random() < 0.9 else cust_ref(o.cust), o.store,
                                o.placed.astimezone(store_tz).strftime("%Y-%m-%d %H:%M:%S"), cur, ch, promo_str(promo),
                                money(o.subtotal), money(disc), money(ship), money(tax), money(tot),
                                status_v1(v["status"]), _iso_z(v["t"])])
            for i, (sku_cur, raw, q, u) in enumerate(o.lines):
                sku = raw
                r = rng.random()
                if r < 0.04:
                    sku = sku.lower()
                elif r < 0.07:
                    sku = sku + " "
                v1_lines.append([str(o.oid), i + 1, sku, q, money(u)])
        if post or (pre and o.placed >= early):
            v2_orders.add(o.oid)
            vers = []
            if pre:
                vers.append(dict(pre[-1], t=MIGRATION, migrated=True))
            keep = [v for i, v in enumerate(post) if i == len(post) - 1 or rng.random() < 0.55]
            vers += keep
            for v in vers:
                disc, tax, tot, ship, promo = amounts_at(o, v)
                st = "canceled" if v["status"] == "cancelled" else v["status"]
                if v["t"] < datetime(2024, 7, 1, tzinfo=UTC):
                    rec = {"order_id": f"TK-{o.oid}", "customer_id": cust_ref(o.cust, 0.0 if rng.random() < 0.9 else None),
                           "placed_at": _iso_z(o.placed), "updated_at": _iso_z(v["t"]), "store": o.store,
                           "currency": o.cur, "status": st, "channel": o.channel,
                           "promo_code": (promo if promo is None or rng.random() < 0.92 else promo.lower()),
                           "items": [{"sku": raw, "qty": q, "unit_price_minor": u} for _, raw, q, u in o.lines],
                           "subtotal_minor": o.subtotal, "discount_minor": disc, "shipping_minor": ship,
                           "tax_minor": tax, "total_minor": tot}
                else:
                    loc = o.placed.astimezone(STORE_TZ[o.store]) if rng.random() < 0.7 else o.placed.astimezone(UTC)
                    rec = {"schema_version": 2, "id": f"TK-{o.oid}",
                           "customer": {"id": cust_ref(o.cust, 0.0 if rng.random() < 0.9 else None),
                                        "email": w.customers[o.cust].email.strip().lower()},
                           "placed_at": loc.isoformat(), "updated_at": _iso_z(v["t"]), "store": o.store,
                           "currency": o.cur, "status": st, "sales_channel": o.channel,
                           "discount": {"code": promo, "amount_minor": disc},
                           "items": [{"sku": raw, "quantity": q, "unit_price_minor": u} for _, raw, q, u in o.lines],
                           "shipping_minor": ship, "tax_minor": tax, "total_minor": tot}
                v2_rows.append((v["t"], json.dumps(rec, separators=(",", ":"))))
    meta["v1_orders"], meta["v2_orders"] = len(v1_orders), len(v2_orders)
    meta["orders_in_both_files"] = len(v1_orders & v2_orders)
    meta["v1_rows_before_dups"], meta["v2_rows_before_dups"] = len(v1_rows), len(v2_rows)
    v1_rows.sort(key=lambda r: (r[13], int(r[0])))
    d1 = [list(r) for r in v1_rows if rng.random() < 0.01]
    for r in d1:
        v1_rows.insert(rng.randrange(len(v1_rows)), r)
    d2 = [list(r) for r in v1_lines if rng.random() < 0.008]
    for r in d2:
        v1_lines.insert(rng.randrange(len(v1_lines)), r)
    files["data/orders_2023.csv"] = _csv(["order_id", "customer_ref", "store", "order_date", "currency", "channel",
                                          "promo_code", "subtotal", "discount", "shipping", "tax", "total", "status",
                                          "updated_at"], v1_rows)
    files["data/order_lines_2023.csv"] = _csv(["order_id", "line_no", "sku", "quantity", "unit_price"], v1_lines)
    v2_rows.sort(key=lambda x: x[0])
    v2_lines = [x[1] for x in v2_rows]
    late = [i for i in range(len(v2_lines)) if rng.random() < 0.02]
    moved = [v2_lines[i] for i in late]
    for i in reversed(late):
        v2_lines.pop(i)
    v2_lines += moved
    d3 = [x for x in v2_lines if rng.random() < 0.01]
    for x in d3:
        v2_lines.insert(rng.randrange(len(v2_lines)), x)
    meta["v1_dup_rows"], meta["v1_dup_lines"], meta["v2_dup_rows"] = len(d1), len(d2), len(d3)
    files["data/orders_2024.jsonl.gz"] = _gz("\n".join(v2_lines) + "\n")

    # ---- refunds.csv
    rows = []
    for r in w.refunds:
        oref = rng.choice([f"TK-{r['order']}", f"TK-{r['order']}", str(r["order"]), f"tk-{r['order']}", f"#{r['order']}"])
        cur = r["cur"] if rng.random() > 0.05 else r["cur"].lower()
        vers = [v for i, v in enumerate(r["versions"]) if i == len(r["versions"]) - 1 or rng.random() < 0.6]
        for st, t in vers:
            created = _iso_z(r["created"]) if rng.random() < 0.7 else r["created"].strftime("%Y-%m-%d %H:%M:%S UTC")
            rows.append([r["rid"], oref, r["type"], money(r["amount"]), cur, r["reason"], st, created, _iso_z(t)])
    rows.sort(key=lambda x: x[8])
    d4 = [list(x) for x in rows if rng.random() < 0.015]
    for x in d4:
        rows.insert(rng.randrange(len(rows)), x)
    meta["refund_dup_rows"] = len(d4)
    files["data/refunds.csv"] = _csv(["refund_id", "order_ref", "type", "amount", "currency", "reason", "status",
                                      "created_at", "updated_at"], rows)

    # ---- fx_rates.csv (vendor switch on 2024-07-01: quotes become <currency>->USD)
    rows = []
    
    for cur in ("CAD", "GBP", "EUR", "AUD"):
        for d in w.fx_dates[cur]:
            r = w.fx[cur][d]
            pub = datetime(d.year, d.month, d.day, 16, 0, tzinfo=UTC) + timedelta(minutes=rng.randrange(0, 50))
            if d < FX_INVERT:
                rows.append([d.isoformat(), "USD", cur, f"{r:.4f}", _iso_z(pub)])
            else:
                rows.append([d.isoformat(), cur, "USD", f"{w.fx_inv[cur][d]:.6f}", _iso_z(pub)])
    for cur, d, bad in w.fx_corrections:
        pub = datetime(d.year, d.month, d.day, 15, 0, tzinfo=UTC)
        if d < FX_INVERT:
            rows.append([d.isoformat(), "USD", cur, f"{bad:.4f}", _iso_z(pub)])
        else:
            rows.append([d.isoformat(), cur, "USD", f"{bad:.6f}", _iso_z(pub)])
    rows.sort(key=lambda x: (x[0], x[1] + x[2]))
    files["data/fx_rates.csv"] = _csv(["date", "base", "quote", "rate", "published_at"], rows)

    # ---- catalogue
    rows = [[p["sku"], p["name"], p["category"], f"{p['price']:.2f}", f"{p['cost']:.2f}",
             p["launch"].isoformat() if p["launch"] else "", p["disc"].isoformat() if p["disc"] else ""]
            for p in w.products.values()]
    files["data/products.csv"] = _csv(["sku", "product_name", "category", "list_price_usd", "unit_cost_usd",
                                       "launch_date", "discontinued_date"], rows)
    files["data/sku_renames.csv"] = _csv(["old_sku", "new_sku", "effective_date"], [list(x) for x in SKU_RENAMES])
    rows = []
    for plan in PLANS:
        for cur in ("USD", "CAD", "GBP", "EUR", "AUD"):
            a, b = PLAN_PRICES[cur][plan]
            rows.append([plan, cur, money(a), "2022-01-01", "2024-03-31"])
            rows.append([plan, cur, money(b), "2024-04-01", ""])
    files["data/plans.csv"] = _csv(["plan_id", "currency", "monthly_price", "valid_from", "valid_to"], rows)

    # ---- subscription_events.jsonl (epoch-millisecond timestamps + plan aliases before 2024-03-01)
    recs = []
    switch = datetime(2024, 3, 1, tzinfo=UTC)
    for sub in w.subs:
        for typ, t, plan, eff in sub["events"]:
            old = t < switch

            def ts(x):
                return epoch_ms(x) if old else _iso_z(x)
            rec = {"event_id": "sev_" + hexid(rng, 12), "subscription_id": sub["sid"],
                   "customer_id": cust_ref(sub["cust"], 0.0 if rng.random() < 0.85 else None), "type": typ,
                   "occurred_at": ts(t)}
            if typ == "started":
                rec["currency"] = sub["cur"]
            if plan:
                rec["plan"] = plan if not old else rng.choice(PLAN_ALIASES[plan])
            if typ == "cancelled":
                rec["effective_at"] = ts(eff)
            recs.append((t, json.dumps(rec, separators=(",", ":"))))
    recs.sort(key=lambda x: x[0])
    lines = [x[1] for x in recs]
    for _ in range(len(lines) // 25):
        i, j = rng.randrange(len(lines)), rng.randrange(len(lines))
        lines[i], lines[j] = lines[j], lines[i]
    d5 = [x for x in lines if rng.random() < 0.02]
    for x in d5:
        lines.insert(rng.randrange(len(lines)), x)
    meta["sub_event_dups"] = len(d5)
    files["data/subscription_events.jsonl"] = ("\n".join(lines) + "\n").encode()

    # ---- support_tickets.csv (old helpdesk format before 2024; all times naive America/New_York)
    rows = []
    for tk in w.tickets:
        old = tk["created"].astimezone(NYTZ).year < 2024

        def ny(x):
            if x is None:
                return rng.choice(["", "", "NULL", "N/A"])
            loc = x.astimezone(NYTZ)
            return loc.strftime("%m/%d/%Y %H:%M") if old else loc.strftime("%Y-%m-%d %H:%M:%S")
        em = tk["email"]
        r = rng.random()
        if r < 0.08:
            em = em.upper()
        elif r < 0.14:
            em = " " + em
        pri = tk["priority"] if rng.random() < 0.85 else tk["priority"].capitalize()
        csat = str(tk["csat"]) if tk["csat"] is not None else rng.choice(["", "", "NULL", "n/a", "-"])
        oref = (f"#{tk['order']}" if rng.random() < 0.5 else f"TK-{tk['order']}") if tk["order"] else ""
        rows.append([tk["tid"], ny(tk["created"]), em, tk["channel"], tk["category"], pri, tk["status"],
                     ny(tk["first_response"]), ny(tk["resolved"]), csat, oref])
    d6 = [list(x) for x in rows if rng.random() < 0.015]
    for x in d6:
        rows.insert(rng.randrange(len(rows)), x)
    meta["ticket_dup_rows"] = len(d6)
    files["data/support_tickets.csv"] = _csv(["ticket_id", "created_at", "requester_email", "channel", "category",
                                              "priority", "status", "first_response_at", "resolved_at", "csat_score",
                                              "order_ref"], rows)

    # ---- marketing_spend.csv
    rows = []
    restate = set(rng.sample(range(len(w.spend)), 12))
    for i, sp in enumerate(w.spend):
        y, m = sp["month"].split("-")
        month = sp["month"] if y == "2023" else datetime(int(y), int(m), 1).strftime("%b %Y")
        ch = sp["channel"] if rng.random() < 0.75 else rng.choice(CHANNEL_ALIASES[sp["channel"]])
        ld = datetime(int(y), int(m), 1, tzinfo=UTC) + timedelta(days=rng.randrange(32, 40))
        if i in restate:
            rows.append([month, ch, sp["store"], sp["cur"], f"{round(sp['amount'] * rng.uniform(0.7, 0.95), 2):.2f}",
                         _iso_z(ld)])
            ld = ld + timedelta(days=rng.randrange(20, 60))
        rows.append([month, ch, sp["store"], sp["cur"], f"{sp['amount']:.2f}", _iso_z(ld)])
    files["data/marketing_spend.csv"] = _csv(["month", "channel", "store", "currency", "spend", "loaded_at"], rows)

    # ---- clickstream: web_events.jsonl.gz + app_events.log.gz
    web, app = [], []
    for s in w.sessions:
        if s["platform"] == "web":
            for i, (t, typ, sku, oid, eid) in enumerate(s["events"]):
                cid = None
                if s["cust"] and i >= s["login_at"]:
                    cid = cust_ref(s["cust"], 0.0 if rng.random() < 0.8 else None).strip()
                rec = {"event_id": eid, "ts": epoch_ms(t), "session_id": s["sid"],
                       "anonymous_id": s["key"], "customer_id": cid, "event": typ}
                if typ == "page_view":
                    rec["page"] = ("/" if i == 0 and rng.random() < 0.5 else
                                   rng.choice(["/collections/coffee", "/collections/tea", "/collections/equipment",
                                               "/collections/gifts", "/pages/kettle-club", "/blog/brew-guide", "/"]))
                if sku:
                    rec["sku"] = sku
                    if typ == "product_view":
                        rec["page"] = "/products/" + sku.lower()
                if oid:
                    rec["order_id"] = f"TK-{oid}"
                rec["user_agent"] = s["ua"]
                rec["ip"] = s["ip"]
                web.append((t, json.dumps(rec, separators=(",", ":"))))
        else:
            c = w.customers[s["cust"]] if s["cust"] else None
            tz = STORE_TZ[c.store] if c else ZoneInfo(rng.choice(["America/New_York", "America/Chicago",
                                                                   "America/Los_Angeles", "America/Denver"]))
            for i, (t, typ, sku, oid, eid) in enumerate(s["events"]):
                ver = w.app_ver_at(s["key"], t)
                uid = (cust_ref(s["cust"], 0.0 if rng.random() < 0.85 else None).strip()
                       if (s["cust"] and i >= s["login_at"]) else "-")
                code = w.sku_at(sku, date(2023, 12, 15)) if (sku and ver == "5.1.4") else sku  # stale app catalogue
                ts = t.astimezone(tz).isoformat(timespec="milliseconds")
                parts = [ts, "INFO", f"{s['platform']}/{ver}", f"dev={s['key']}", f"uid={uid}", f"evt={typ}"]
                if code:
                    parts.append(f"sku={code}")
                if oid:
                    parts.append(f"order=TK-{oid}")
                parts.append(f"eid={eid}")
                line = " ".join(parts)
                upload = t + (timedelta(hours=rng.uniform(0.2, 30)) if rng.random() < 0.07 else timedelta(seconds=rng.uniform(1, 90)))
                app.append((upload, line))
                if ver == "5.4.0" and typ == "add_to_cart":
                    app.append((upload + timedelta(milliseconds=rng.randrange(5, 400)), line))
                if rng.random() < 0.004:
                    app.append((upload + timedelta(seconds=1), line[: rng.randrange(30, len(line) - 25)]))
                if rng.random() < 0.006:
                    app.append((upload, f"{ts} WARN {s['platform']}/{ver} dev={s['key']} msg=\"upload retry {rng.randrange(1, 4)}\""))
    web.sort(key=lambda x: x[0])
    wl = [x[1] for x in web]
    for _ in range(len(wl) // 40):
        i = rng.randrange(len(wl) - 3)
        wl[i], wl[i + 2] = wl[i + 2], wl[i]
    d7 = [x for x in wl if rng.random() < 0.003]
    for x in d7:
        wl.insert(rng.randrange(len(wl)), x)
    app.sort(key=lambda x: x[0])
    files["data/web_events.jsonl.gz"] = _gz("\n".join(wl) + "\n")
    files["data/app_events.log.gz"] = _gz("\n".join(x[1] for x in app) + "\n")
    meta["web_dup_lines"] = len(d7)
    return files, meta


# ------------------------------------------------------------------------------------- reference (truth side)
PLAN_RANK = {"starter": 0, "classic": 1, "connoisseur": 2}


def _q(d: date) -> str:
    return f"Q{(d.month - 1) // 3 + 1}"


def _end_of(d: date) -> datetime:
    """'End of day d' = 00:00 Chicago of the next day (as a UTC instant); state includes everything before it."""
    n = d + timedelta(days=1)
    return datetime(n.year, n.month, n.day, tzinfo=RTZ).astimezone(UTC)


def _month_end(y: int, m: int) -> date:
    return date(y + (m == 12), m % 12 + 1, 1) - timedelta(days=1)


class Ref:
    """Indexes over the true world used by the reference answer functions."""

    def __init__(self, w: World, meta: dict[str, Any]):
        self.w, self.meta = w, meta
        cs = w.customers
        self.test_canon = {c.canon for c in cs.values() if c.is_test}
        self.persons = {n: c for n, c in cs.items() if c.canon == n and n not in self.test_canon}
        self.CO = [o for o in w.orders if w.is_valid(o)]
        assert all(o.canon not in self.test_canon for o in self.CO)
        self.gs = {o.oid: w.usd(o.merch, o.cur, o.rdate) for o in self.CO}
        self.co_by_person: dict[int, list[Order]] = defaultdict(list)
        for o in sorted(self.CO, key=lambda o: (o.placed, o.oid)):
            self.co_by_person[o.canon].append(o)
        self.first = {p: os_[0] for p, os_ in self.co_by_person.items()}
        self.RF = []
        for r in w.refunds:
            o = w.order_by_id[r["order"]]
            if r["status"] != "processed" or o.is_test:
                continue
            assert w.is_valid(o)
            d = rdate(r["created"])
            self.RF.append(dict(r, date=d, usd=w.usd(r["amount"], r["cur"], d), o=o))
        self.subs = [s for s in w.subs if s["canon"] not in self.test_canon]
        self.tickets = [t for t in w.tickets if t["category"] != "spam" and not t["is_test"]]
        for t in self.tickets:
            t["date"] = rdate(t["created"])
        self._build_sessions()

    # ---- orders
    def co(self, a: date, b: date, one_off: bool = False) -> list[Order]:
        return [o for o in self.CO if a <= o.rdate <= b and not (one_off and o.sub)]

    def gross(self, orders) -> float:
        return sum(self.gs[o.oid] for o in orders)

    def refunds(self, a: date, b: date) -> float:
        return sum(r["usd"] for r in self.RF if a <= r["date"] <= b)

    def lines(self, orders):
        for o in orders:
            for cur_sku, raw, q, u in o.lines:
                yield o, cur_sku, q, u

    def line_usd(self, o: Order, q: int, u: int) -> float:
        return self.w.usd(q * u, o.cur, o.rdate)

    # ---- subscriptions
    def sub_state(self, s, T: datetime):
        started = cancelled = paused = False
        plan = None
        for typ, t, p, eff in sorted(s["events"], key=lambda e: e[1]):
            if t >= T:
                continue
            if typ == "started":
                started, plan = True, p
            elif typ == "plan_changed":
                plan = p
            elif typ == "paused":
                paused = True
            elif typ == "resumed":
                paused = False
            elif typ == "cancelled" and eff < T:
                cancelled = True
        return started, cancelled, paused, plan

    def active_subs(self, d: date):
        T = _end_of(d)
        out = []
        for s in self.subs:
            st, ca, pa, plan = self.sub_state(s, T)
            if st and not ca and not pa:
                out.append((s, plan))
        return out

    def mrr(self, d: date) -> float:
        tot = 0.0
        for s, plan in self.active_subs(d):
            price = PLAN_PRICES[s["cur"]][plan][0 if d < date(2024, 4, 1) else 1]
            tot += self.w.usd(price, s["cur"], d)
        return tot

    # ---- clickstream
    def _build_sessions(self):
        w = self.w
        out = []
        app_events: dict[str, list] = defaultdict(list)
        for s in w.sessions:
            if s["platform"] == "web":
                excl = any(m in s["ua"].lower() for m in BOT_MARKERS) or s["ip"].startswith(("10.", "198.51.100."))
                if s["cust"] and s["login_at"] < len(s["events"]) and w.customers[s["cust"]].canon in self.test_canon:
                    excl = True
                evs = [(e[0], e[1], e[2], e[3], s["cust"] if i >= s["login_at"] else None)
                       for i, e in enumerate(s["events"])]
                out.append({"platform": "web", "key": s["key"], "events": evs, "excluded": excl,
                            "bot": any(m in s["ua"].lower() for m in BOT_MARKERS)})
            else:
                for i, e in enumerate(s["events"]):
                    app_events[s["key"]].append((e[0], e[1], e[2], e[3], s["cust"] if i >= s["login_at"] else None,
                                                 s["platform"]))
        for dev, evs in app_events.items():
            evs.sort(key=lambda e: e[0])
            cur: list = []
            for e in evs:
                if cur and e[0] - cur[-1][0] > timedelta(minutes=30):
                    out.append(self._app_session(dev, cur))
                    cur = []
                cur.append(e)
            out.append(self._app_session(dev, cur))
        for s in out:
            s["start"] = s["events"][0][0]
            s["date"] = rdate(s["start"])
        self.sessions_all = out
        self.sessions = [s for s in out if not s["excluded"]]

    def _app_session(self, dev, evs):
        plats = {e[5] for e in evs}
        assert len(plats) == 1
        excl = any(e[4] and self.w.customers[e[4]].canon in self.test_canon for e in evs)
        return {"platform": evs[0][5], "key": dev, "events": [e[:5] for e in evs], "excluded": excl, "bot": False}

    def nov_sessions(self):
        return [s for s in self.sessions if date(2024, 11, 1) <= s["date"] <= date(2024, 11, 30)]

    # ---- people
    def person_of(self, cust_num: int | None) -> int | None:
        return None if cust_num is None else self.w.customers[cust_num].canon


QUESTIONS: list[dict[str, Any]] = []


def question(qid: str, area: str, diff: str, fmt: dict[str, Any], text: str):
    def deco(fn):
        QUESTIONS.append({"id": qid, "area": area, "difficulty": diff, "format": fmt, "text": text, "fn": fn})
        return fn
    return deco


INT = {"type": "int"}


def USD(dp=2):
    return {"type": "num", "dp": dp, "unit": "USD"}


def NUM(dp, unit):
    return {"type": "num", "dp": dp, "unit": unit}


def PCT(dp=2):
    return {"type": "num", "dp": dp, "unit": "percent (0-100 scale)"}


STR = {"type": "str"}


def TABLE(value, keys: str):
    return {"type": "table", "value": value, "keys": keys}


def LIST(ordered=True):
    return {"type": "list", "ordered": ordered}


Y23, Y24 = (date(2023, 1, 1), date(2023, 12, 31)), (date(2024, 1, 1), date(2024, 12, 31))


# ================================================================================ questions: data / raw
@question("D01", "data_quality", "easy", INT,
          "How many distinct customer ids exist in customers.csv (all of them, including test and duplicate accounts)?")
def _(R):
    return len(R.w.customers)


@question("D02", "data_quality", "easy", INT, "How many customer ids are test accounts under POLICIES §2.4?")
def _(R):
    return sum(c.is_test for c in R.w.customers.values())


@question("D03", "data_quality", "medium", INT,
          "How many customer ids are duplicate accounts, i.e. belong to a person (§2.3) but are not that person's "
          "canonical id? Count over all customers, including test accounts.")
def _(R):
    return sum(1 for c in R.w.customers.values() if c.canon != c.num)


@question("D04", "data_quality", "easy", INT,
          "How many distinct orders exist across both order exports, regardless of status or customer?")
def _(R):
    return len(R.w.orders)


@question("D05", "data_quality", "medium", INT,
          "How many distinct orders appear in both orders_2023.csv and orders_2024.jsonl.gz?")
def _(R):
    return R.meta["orders_in_both_files"]


@question("D06", "data_quality", "medium", TABLE(INT, "every current order status that occurs, using the canonical "
                                                         "lower-case spelling (`cancelled`, not `canceled`)"),
          "Count all orders (every customer, including test accounts) by current status.")
def _(R):
    return dict(Counter(o.status for o in R.w.orders))


@question("D07", "data_quality", "hard", INT,
          "How many completed orders carry the promo code SERVICE10 in their current version? (Customer service "
          "applied it retroactively, so earlier versions of these orders show no code.)")
def _(R):
    return sum(1 for o in R.CO if o.promo == "SERVICE10")


@question("D08", "data_quality", "medium", INT,
          "How many refund ids have current status `processed` and belong to orders of test persons?")
def _(R):
    return sum(1 for r in R.w.refunds if r["status"] == "processed" and R.w.order_by_id[r["order"]].is_test)


@question("D09", "data_quality", "medium", USD(),
          "Under §4, what is the USD value of EUR 1,000.00 converted on reporting date 2023-04-09 (Easter Sunday)?")
def _(R):
    return R.w.usd(100000, "EUR", date(2023, 4, 9))


@question("D10", "data_quality", "medium", USD(),
          "Under §4, what is the USD value of GBP 2,500.00 converted on reporting date 2024-08-17?")
def _(R):
    return R.w.usd(250000, "GBP", date(2024, 8, 17))


@question("D11", "data_quality", "medium", USD(),
          "Under §4, what is the USD value of CAD 10,000.00 converted on reporting date 2024-12-25?")
def _(R):
    return R.w.usd(1000000, "CAD", date(2024, 12, 25))


@question("D12", "data_quality", "hard", NUM(4, "AUD per USD"),
          "What AUD-per-USD rate applies on reporting date 2024-07-01 under §4? Give AUD per 1 USD "
          "(i.e. 1 / the published AUD→USD rate if the vendor quoted it that way).")
def _(R):
    return R.w.usd(100, "USD", date(2024, 7, 1)) / R.w.usd(100, "AUD", date(2024, 7, 1))


@question("D13", "data_quality", "medium", INT,
          "How many distinct SKU codes appear in order line items across both order exports after trimming and "
          "upper-casing, but BEFORE mapping old codes through sku_renames.csv?")
def _(R):
    return len({raw for o in R.w.orders for _, raw, _, _ in o.lines})


@question("D14", "data_quality", "easy", INT,
          "How many distinct web event ids are in web_events.jsonl.gz (all events, including bots and excluded "
          "sessions, any date)?")
def _(R):
    return sum(len(s["events"]) for s in R.w.sessions if s["platform"] == "web")


@question("D15", "data_quality", "medium", INT,
          "How many distinct app events (distinct `eid` among lines that are events under §8.1) are in "
          "app_events.log.gz (any date, including excluded sessions)?")
def _(R):
    return sum(len(s["events"]) for s in R.w.sessions if s["platform"] != "web")


@question("D16", "data_quality", "easy", INT,
          "How many distinct subscription ids appear in subscription_events.jsonl (including test persons')?")
def _(R):
    return len(R.w.subs)


# ================================================================================ questions: customers
@question("C01", "customers", "medium", INT, "How many persons (non-test, §2.3) are there in total?")
def _(R):
    return len(R.persons)


@question("C02", "customers", "medium", INT,
          "How many persons signed up in 2024 (reporting date of the canonical id's signup_at)?")
def _(R):
    return sum(1 for c in R.persons.values() if rdate(c.signup).year == 2024)


@question("C03", "customers", "medium", INT, "How many persons signed up in 2023?")
def _(R):
    return sum(1 for c in R.persons.values() if rdate(c.signup).year == 2023)


@question("C04", "customers", "medium", TABLE(INT, "ISO alpha-2 country codes with at least one person"),
          "For persons who signed up in 2024, count persons by country.")
def _(R):
    return dict(Counter(c.country for c in R.persons.values() if rdate(c.signup).year == 2024))


@question("C05", "customers", "medium", PCT(),
          "What percentage of all persons currently have marketing_opt_in = true?")
def _(R):
    return 100.0 * sum(c.opt_in for c in R.persons.values()) / len(R.persons)


@question("C06", "customers", "medium", TABLE(INT, "normalised acquisition channels (including `unknown`) with at "
                                                  "least one person"),
          "For persons who signed up in 2024, count persons by acquisition channel.")
def _(R):
    return dict(Counter(c.channel or "unknown" for c in R.persons.values() if rdate(c.signup).year == 2024))


@question("C07", "customers", "medium", INT,
          "How many persons have never placed a completed order (in the exported period)?")
def _(R):
    return sum(1 for p in R.persons if p not in R.co_by_person)


@question("C08", "customers", "medium", INT,
          "How many persons placed at least one completed order in 2023 and at least one in 2024?")
def _(R):
    a = {o.canon for o in R.co(*Y23)}
    b = {o.canon for o in R.co(*Y24)}
    return len(a & b)


@question("C09", "customers", "easy", INT,
          "How many persons have an email at the domain thistlekettle.com (staff) and are not test accounts?")
def _(R):
    return sum(1 for c in R.persons.values() if c.email.strip().lower().endswith("@thistlekettle.com"))


@question("C10", "customers", "hard", STR,
          "Which person has the most completed orders over the whole period? Answer with the canonical customer id "
          "(`CU-123456`); ties go to the lowest id.")
def _(R):
    best = max(R.co_by_person.items(), key=lambda kv: (len(kv[1]), -kv[0]))
    return f"CU-{best[0]}"


@question("C11", "customers", "medium", NUM(3, "orders per person"),
          "Among persons with at least one completed order in 2024, what is the average number of completed orders "
          "they placed in 2024?")
def _(R):
    cnt = Counter(o.canon for o in R.co(*Y24))
    return sum(cnt.values()) / len(cnt)


@question("C12", "customers", "medium", INT,
          "How many persons with acquisition channel `legacy_import` placed at least one completed order in 2023?")
def _(R):
    return len({o.canon for o in R.co(*Y23) if R.persons[o.canon].channel == "legacy_import"})


@question("C13", "customers", "hard", NUM(2, "days"),
          "For persons who signed up in 2024 and have a completed order, what is the average number of days (§1.4) "
          "from signup to first order (§10.2)?")
def _(R):
    vals = [(R.first[p].rdate - rdate(c.signup)).days for p, c in R.persons.items()
            if rdate(c.signup).year == 2024 and p in R.first]
    return sum(vals) / len(vals)


@question("C14", "customers", "medium", INT,
          "How many persons consist of more than one customer id?")
def _(R):
    return len({c.canon for c in R.w.customers.values() if c.canon != c.num and c.canon in R.persons})


@question("C15", "customers", "hard", STR,
          "Which country (ISO alpha-2) has the highest share of persons with marketing_opt_in = true among persons "
          "who signed up in 2023? Consider only countries with at least 100 such persons.")
def _(R):
    by = defaultdict(list)
    for c in R.persons.values():
        if rdate(c.signup).year == 2023:
            by[c.country].append(c.opt_in)
    return max((sum(v) / len(v), k) for k, v in by.items() if len(v) >= 100)[1]


# ================================================================================ questions: orders & revenue
@question("R01", "orders", "medium", INT, "How many completed orders were placed in 2023?")
def _(R):
    return len(R.co(*Y23))


@question("R02", "orders", "medium", INT, "How many completed orders were placed in 2024?")
def _(R):
    return len(R.co(*Y24))


@question("R03", "orders", "hard", USD(), "What were total gross sales (§3.5) in USD for 2023?")
def _(R):
    return R.gross(R.co(*Y23))


@question("R04", "orders", "hard", USD(), "What were total gross sales in USD for 2024?")
def _(R):
    return R.gross(R.co(*Y24))


@question("R05", "orders", "hard", TABLE(USD(), "`Q1`, `Q2`, `Q3`, `Q4`"), "Gross sales in USD by quarter of 2024.")
def _(R):
    out: dict[str, float] = defaultdict(float)
    for o in R.co(*Y24):
        out[_q(o.rdate)] += R.gs[o.oid]
    return dict(out)


@question("R06", "orders", "hard", TABLE(USD(), "`Q1`, `Q2`, `Q3`, `Q4`"), "Gross sales in USD by quarter of 2023.")
def _(R):
    out: dict[str, float] = defaultdict(float)
    for o in R.co(*Y23):
        out[_q(o.rdate)] += R.gs[o.oid]
    return dict(out)


@question("R07", "orders", "hard", USD(), "What were net sales (§3.8) in USD for 2024?")
def _(R):
    return R.gross(R.co(*Y24)) - R.refunds(*Y24)


@question("R08", "orders", "hard", USD(), "What were net sales in USD for 2023?")
def _(R):
    return R.gross(R.co(*Y23)) - R.refunds(*Y23)


@question("R09", "orders", "hard", USD(),
          "What was the average order value in 2024 (gross sales in USD ÷ number of completed orders, all channels)?")
def _(R):
    os_ = R.co(*Y24)
    return R.gross(os_) / len(os_)


@question("R10", "orders", "hard", USD(),
          "What was the average order value of one-off (non-subscription) completed orders placed in 2023, in USD?")
def _(R):
    os_ = R.co(*Y23, one_off=True)
    return R.gross(os_) / len(os_)


@question("R11", "orders", "medium", TABLE(NUM(2, "store currency"), "store codes `US`, `CA`, `UK`, `EU`, `AU`"),
          "For each store, 2024 gross sales in the store's own currency (no conversion).")
def _(R):
    out: dict[str, int] = defaultdict(int)
    for o in R.co(*Y24):
        out[o.store] += o.merch
    return {k: v / 100 for k, v in out.items()}


@question("R12", "orders", "hard", TABLE(USD(), "store codes `US`, `CA`, `UK`, `EU`, `AU`"),
          "For each store, 2024 gross sales in USD.")
def _(R):
    out: dict[str, float] = defaultdict(float)
    for o in R.co(*Y24):
        out[o.store] += R.gs[o.oid]
    return dict(out)


@question("R13", "orders", "medium", STR,
          "On which reporting date in 2024 were the most completed orders placed? Answer `YYYY-MM-DD`.")
def _(R):
    c = Counter(o.rdate for o in R.co(*Y24))
    return max(c.items(), key=lambda kv: (kv[1], -kv[0].toordinal()))[0].isoformat()


@question("R14", "orders", "medium", STR,
          "On which reporting date in 2023 were the most completed one-off orders placed? Answer `YYYY-MM-DD`.")
def _(R):
    c = Counter(o.rdate for o in R.co(*Y23, one_off=True))
    return max(c.items(), key=lambda kv: (kv[1], -kv[0].toordinal()))[0].isoformat()


@question("R15", "orders", "hard", USD(), "What were gross sales in USD on Black Friday, 2024-11-29?")
def _(R):
    d = date(2024, 11, 29)
    return R.gross(R.co(d, d))


@question("R16", "orders", "medium", INT, "How many completed orders have order date 2024-01-01?")
def _(R):
    d = date(2024, 1, 1)
    return len(R.co(d, d))


@question("R17", "orders", "medium", INT, "How many completed orders have order date 2023-12-31?")
def _(R):
    d = date(2023, 12, 31)
    return len(R.co(d, d))


@question("R18", "orders", "hard", USD(), "What was the total order-level discount in USD on completed orders placed "
                                          "in 2024?")
def _(R):
    return sum(R.w.usd(o.discount, o.cur, o.rdate) for o in R.co(*Y24))


@question("R19", "orders", "medium", LIST(True),
          "List the 5 promo codes used on the most completed orders placed in 2024, most-used first (ties: "
          "alphabetical). Codes in upper case.")
def _(R):
    c = Counter(o.promo for o in R.co(*Y24) if o.promo)
    return [k for k, _ in sorted(c.items(), key=lambda kv: (-kv[1], kv[0]))[:5]]


@question("R20", "orders", "easy", INT, "How many completed orders placed in 2023 used the code WELCOME10?")
def _(R):
    return sum(1 for o in R.co(*Y23) if o.promo == "WELCOME10")


@question("R21", "orders", "medium", INT,
          "How many distinct referral codes (codes starting with `REF-`) were used on completed orders placed in 2024?")
def _(R):
    return len({o.promo for o in R.co(*Y24) if o.promo and o.promo.startswith("REF-")})


@question("R22", "orders", "medium", PCT(),
          "What percentage of completed orders placed in 2024 used any promo code?")
def _(R):
    os_ = R.co(*Y24)
    return 100.0 * sum(1 for o in os_ if o.promo) / len(os_)


@question("R23", "orders", "hard", PCT(),
          "Cancellation rate 2024: orders of non-test persons placed in 2024 whose current status is cancelled, as a "
          "percentage of all orders of non-test persons placed in 2024 (any status).")
def _(R):
    os_ = [o for o in R.w.orders if not o.is_test and o.rdate.year == 2024]
    return 100.0 * sum(o.status == "cancelled" for o in os_) / len(os_)


@question("R24", "orders", "medium", INT,
          "How many orders of non-test persons placed in 2024 have current status payment_failed?")
def _(R):
    return sum(1 for o in R.w.orders if not o.is_test and o.rdate.year == 2024 and o.status == "payment_failed")


@question("R25", "orders", "hard", PCT(), "What share (%) of 2024 gross sales in USD came from app orders (ios + "
                                          "android)?")
def _(R):
    os_ = R.co(*Y24)
    return 100.0 * R.gross([o for o in os_ if o.channel in ("ios", "android")]) / R.gross(os_)


@question("R26", "orders", "medium", TABLE(INT, "`web`, `ios`, `android`, `subscription`"),
          "Number of completed orders placed in 2024 by channel.")
def _(R):
    return dict(Counter(o.channel for o in R.co(*Y24)))


@question("R27", "orders", "hard", USD(),
          "What is the median gross sales value in USD of one-off completed orders placed in 2024?")
def _(R):
    return statistics.median(R.gs[o.oid] for o in R.co(*Y24, one_off=True))


@question("R28", "orders", "medium", USD(),
          "How much shipping was charged in total (USD) on completed orders placed in 2024? (Shipping is not sales, "
          "but finance wants the figure.)")
def _(R):
    return sum(R.w.usd(o.shipping, o.cur, o.rdate) for o in R.co(*Y24))


@question("R29", "orders", "medium", NUM(3, "units per order"),
          "Average number of units (Σ quantity) per one-off completed order placed in 2023.")
def _(R):
    os_ = R.co(*Y23, one_off=True)
    return sum(q for _, _, q, _ in R.lines(os_)) / len(os_)


@question("R30", "orders", "medium", INT,
          "How many one-off completed orders placed in 2024 were charged no shipping (shipping = 0)?")
def _(R):
    return sum(1 for o in R.co(*Y24, one_off=True) if o.shipping == 0)


@question("R31", "orders", "hard", USD(),
          "Gross sales in USD for the week Monday 2024-12-16 to Sunday 2024-12-22 (inclusive).")
def _(R):
    return R.gross(R.co(date(2024, 12, 16), date(2024, 12, 22)))


@question("R32", "orders", "medium", INT,
          "Which hour of day (0–23, reporting time) had the most completed one-off orders placed in 2024? (ties: "
          "the earlier hour)")
def _(R):
    c = Counter(o.placed.astimezone(RTZ).hour for o in R.co(*Y24, one_off=True))
    return max(c.items(), key=lambda kv: (kv[1], -kv[0]))[0]


@question("R33", "orders", "hard", STR,
          "Which weekday had the highest total gross sales (USD) in 2023? Answer the English weekday name, e.g. "
          "`Monday`.")
def _(R):
    out: dict[int, float] = defaultdict(float)
    for o in R.co(*Y23):
        out[o.rdate.weekday()] += R.gs[o.oid]
    return ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"][max(out, key=out.get)]


@question("R34", "orders", "hard", PCT(),
          "Month-over-month growth of gross sales (USD): November 2024 vs October 2024, in percent "
          "((Nov − Oct) / Oct × 100).")
def _(R):
    a = R.gross(R.co(date(2024, 10, 1), date(2024, 10, 31)))
    b = R.gross(R.co(date(2024, 11, 1), date(2024, 11, 30)))
    return 100.0 * (b - a) / a


@question("R35", "orders", "hard", PCT(), "Year-over-year growth of gross sales (USD), 2024 vs 2023, in percent.")
def _(R):
    a, b = R.gross(R.co(*Y23)), R.gross(R.co(*Y24))
    return 100.0 * (b - a) / a


@question("R36", "orders", "medium", NUM(2, "GBP"),
          "Gross sales of the UK store in GBP (no conversion) for Q4 2023.")
def _(R):
    return sum(o.merch for o in R.co(date(2023, 10, 1), date(2023, 12, 31)) if o.store == "UK") / 100


@question("R37", "orders", "medium", USD(), "Total tax (USD) on completed orders of the US store placed in 2024.")
def _(R):
    return sum(o.tax for o in R.co(*Y24) if o.store == "US") / 100


@question("R38", "orders", "hard", STR,
          "Which completed order placed in 2024 had the highest gross sales in USD? Answer the order id as "
          "`TK-1234567`.")
def _(R):
    o = max(R.co(*Y24), key=lambda o: (R.gs[o.oid], -o.oid))
    return f"TK-{o.oid}"


@question("R39", "orders", "medium", INT,
          "How many orders placed by test persons have a completed-type current status (paid, shipped, delivered, "
          "partially_refunded or refunded)? (These are excluded from all metrics; this is a data-quality count.)")
def _(R):
    return sum(1 for o in R.w.orders if o.is_test and R.w.is_valid_status(o.status))


@question("R40", "orders", "hard", TABLE(USD(), "store codes `US`, `CA`, `UK`, `EU`, `AU`"),
          "Net sales in USD by store for 2024 (refunds attributed to the store of the refunded order).")
def _(R):
    out: dict[str, float] = defaultdict(float)
    for o in R.co(*Y24):
        out[o.store] += R.gs[o.oid]
    for r in R.RF:
        if r["date"].year == 2024:
            out[r["o"].store] -= r["usd"]
    return dict(out)


@question("R41", "orders", "hard", USD(), "Gross sales in USD for November 2024.")
def _(R):
    return R.gross(R.co(date(2024, 11, 1), date(2024, 11, 30)))


@question("R42", "orders", "hard", USD(), "Gross sales in USD for February 2023.")
def _(R):
    return R.gross(R.co(date(2023, 2, 1), date(2023, 2, 28)))


@question("R43", "orders", "hard", USD(), "Gross sales in USD for July 2024.")
def _(R):
    return R.gross(R.co(date(2024, 7, 1), date(2024, 7, 31)))


@question("R44", "orders", "medium", INT,
          "How many completed orders placed in the Black Friday–Cyber Monday window 2023 (2023-11-24 to 2023-11-27 "
          "inclusive) used BFCM25?")
def _(R):
    return sum(1 for o in R.co(date(2023, 11, 24), date(2023, 11, 27)) if o.promo == "BFCM25")


@question("R45", "orders", "hard", NUM(2, "AUD"),
          "Gross sales of the AU store in AUD (no conversion) for orders with order date in January 2024.")
def _(R):
    return sum(o.merch for o in R.co(date(2024, 1, 1), date(2024, 1, 31)) if o.store == "AU") / 100


# ================================================================================ questions: products
def _units(R, a, b, sku=None, one_off=False):
    c: Counter = Counter()
    for o, s, q, u in R.lines(R.co(a, b, one_off)):
        c[s] += q
    return c[sku] if sku else c


@question("P01", "products", "hard", LIST(True),
          "List the 10 current SKUs with the most units sold on completed orders placed in 2024, highest first "
          "(ties: alphabetical SKU). Include subscription SKUs if they qualify.")
def _(R):
    c = _units(R, *Y24)
    return [k for k, _ in sorted(c.items(), key=lambda kv: (-kv[1], kv[0]))[:10]]


@question("P02", "products", "hard", INT, "Units of COF-HOUSE-BLEND-250 sold on completed orders placed in 2023.")
def _(R):
    return _units(R, *Y23, "COF-HOUSE-BLEND-250")


@question("P03", "products", "hard", INT, "Units of TEA-EARLGREY-100 sold on completed orders placed in 2023.")
def _(R):
    return _units(R, *Y23, "TEA-EARLGREY-100")


@question("P04", "products", "medium", INT,
          "Units of EQ-KETTLE-GOOSE sold on completed orders over the whole period (2023–2024).")
def _(R):
    return _units(R, D0, D1, "EQ-KETTLE-GOOSE")


@question("P05", "products", "hard", TABLE(USD(), "categories `Coffee`, `Tea`, `Equipment`, `Gifts`, `Subscription`"),
          "Line sales (§3.5, before order discounts) in USD by product category for completed orders placed in 2024.")
def _(R):
    out: dict[str, float] = defaultdict(float)
    for o, s, q, u in R.lines(R.co(*Y24)):
        out[R.w.products[s]["category"]] += R.line_usd(o, q, u)
    return dict(out)


@question("P06", "products", "hard", PCT(),
          "Gross margin % for 2024: (gross sales USD − COGS) / gross sales USD × 100, over completed orders placed "
          "in 2024 (§6).")
def _(R):
    os_ = R.co(*Y24)
    cogs = sum(q * R.w.products[s]["cost"] for o, s, q, u in R.lines(os_))
    g = R.gross(os_)
    return 100.0 * (g - cogs) / g


@question("P07", "products", "medium", USD(), "Total COGS (USD) of completed orders placed in 2023.")
def _(R):
    return sum(q * R.w.products[s]["cost"] for o, s, q, u in R.lines(R.co(*Y23)))


@question("P08", "products", "medium", INT, "How many distinct current SKUs were sold on completed orders placed in "
                                            "2024?")
def _(R):
    return len(_units(R, *Y24))


@question("P09", "products", "hard", STR,
          "Which pair of distinct current SKUs appears together on the most completed one-off orders placed in 2024? "
          "Answer `SKU1|SKU2` with the two SKUs in alphabetical order (ties: alphabetical by that string).")
def _(R):
    c: Counter = Counter()
    for o in R.co(*Y24, one_off=True):
        skus = sorted({s for s, *_ in o.lines})
        for i in range(len(skus)):
            for j in range(i + 1, len(skus)):
                c[f"{skus[i]}|{skus[j]}"] += 1
    return sorted(c.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]


@question("P10", "products", "medium", INT,
          "How many completed orders placed in 2024 contain both EQ-DRIPPER-V60 and EQ-FILTERS-100?")
def _(R):
    return sum(1 for o in R.co(*Y24) if {"EQ-DRIPPER-V60", "EQ-FILTERS-100"} <= {s for s, *_ in o.lines})


@question("P11", "products", "medium", INT,
          "Units of COF-HON-MAR-250 sold on completed orders in its first 30 days on sale: order dates from its "
          "launch_date through launch_date + 29 days inclusive.")
def _(R):
    a = R.w.products["COF-HON-MAR-250"]["launch"]
    return _units(R, a, a + timedelta(days=29), "COF-HON-MAR-250")


@question("P12", "products", "hard", STR,
          "Excluding the Subscription category, which current SKU had the highest line sales in USD on completed "
          "orders placed in Q4 2024?")
def _(R):
    out: dict[str, float] = defaultdict(float)
    for o, s, q, u in R.lines(R.co(date(2024, 10, 1), date(2024, 12, 31))):
        if R.w.products[s]["category"] != "Subscription":
            out[s] += R.line_usd(o, q, u)
    return max(out, key=out.get)


@question("P13", "products", "hard", PCT(),
          "What share (%) of December 2024 line sales (USD, completed orders) came from the Gifts category?")
def _(R):
    tot = g = 0.0
    for o, s, q, u in R.lines(R.co(date(2024, 12, 1), date(2024, 12, 31))):
        v = R.line_usd(o, q, u)
        tot += v
        if R.w.products[s]["category"] == "Gifts":
            g += v
    return 100.0 * g / tot


@question("P14", "products", "hard", USD(),
          "Average realised unit price in USD of TEA-MATCHA-CER-30 on completed orders placed in 2024 "
          "(its line sales USD ÷ its units).")
def _(R):
    v = n = 0.0
    for o, s, q, u in R.lines(R.co(*Y24)):
        if s == "TEA-MATCHA-CER-30":
            v += R.line_usd(o, q, u)
            n += q
    return v / n


@question("P15", "products", "medium", INT,
          "Units of COF-PER-CAJ-250 (discontinued 2024-03-31) sold on completed orders placed in 2024.")
def _(R):
    return _units(R, *Y24, "COF-PER-CAJ-250")


@question("P16", "products", "medium", INT,
          "How many completed orders placed in 2024 contain at least one Equipment item?")
def _(R):
    return sum(1 for o in R.co(*Y24) if any(R.w.products[s]["category"] == "Equipment" for s, *_ in o.lines))


@question("P17", "products", "medium", TABLE(INT, "categories with at least one unit"),
          "Units sold by category on completed orders placed in 2023.")
def _(R):
    out: Counter = Counter()
    for o, s, q, u in R.lines(R.co(*Y23)):
        out[R.w.products[s]["category"]] += q
    return dict(out)


@question("P18", "products", "medium", INT,
          "Units of COF-BLD-HOL-250 (Holiday Blend) sold on completed orders placed in November and December 2024.")
def _(R):
    return _units(R, date(2024, 11, 1), date(2024, 12, 31), "COF-BLD-HOL-250")


@question("P19", "products", "hard", TABLE(PCT(), "categories `Coffee`, `Tea`, `Equipment`, `Gifts`, `Subscription`"),
          "Gross margin % by category for completed orders placed in 2024, using line sales: (line sales USD − COGS) "
          "/ line sales USD × 100.")
def _(R):
    sales: dict[str, float] = defaultdict(float)
    cogs: dict[str, float] = defaultdict(float)
    for o, s, q, u in R.lines(R.co(*Y24)):
        cat = R.w.products[s]["category"]
        sales[cat] += R.line_usd(o, q, u)
        cogs[cat] += q * R.w.products[s]["cost"]
    return {k: 100.0 * (sales[k] - cogs[k]) / sales[k] for k in sales}


@question("P20", "products", "hard", INT,
          "Units of COF-BLD-ESP5-250 sold on completed one-off orders placed in Q2 2023.")
def _(R):
    return _units(R, date(2023, 4, 1), date(2023, 6, 30), "COF-BLD-ESP5-250", one_off=True)


@question("P21", "products", "medium", INT,
          "Units of GFT-DISCOVERY-BOX sold on completed orders placed in 2024.")
def _(R):
    return _units(R, *Y24, "GFT-DISCOVERY-BOX")


# ================================================================================ questions: refunds
@question("F01", "refunds", "hard", USD(),
          "Total processed refunds and chargebacks in USD with refund date in 2024.")
def _(R):
    return R.refunds(*Y24)


@question("F02", "refunds", "hard", USD(),
          "Total processed refunds and chargebacks in USD with refund date in 2023.")
def _(R):
    return R.refunds(*Y23)


@question("F03", "refunds", "medium", INT, "How many processed refunds of type `refund` have a refund date in 2024?")
def _(R):
    return sum(1 for r in R.RF if r["type"] == "refund" and r["date"].year == 2024)


@question("F04", "refunds", "medium", INT, "How many processed chargebacks are there over the whole period?")
def _(R):
    return sum(1 for r in R.RF if r["type"] == "chargeback")


@question("F05", "refunds", "medium", USD(), "Total chargeback fees (USD, §5.3) for chargebacks with refund date in "
                                             "2024.")
def _(R):
    return 15.0 * sum(1 for r in R.RF if r["type"] == "chargeback" and r["date"].year == 2024)


@question("F06", "refunds", "hard", PCT(),
          "Refund rate 2024: processed refunds+chargebacks in USD with refund date in 2024 ÷ 2024 gross sales in USD "
          "× 100.")
def _(R):
    return 100.0 * R.refunds(*Y24) / R.gross(R.co(*Y24))


@question("F07", "refunds", "medium", STR,
          "What is the most common reason among processed refunds of type `refund` (whole period)?")
def _(R):
    c = Counter(r["reason"] for r in R.RF if r["type"] == "refund")
    return max(c.items(), key=lambda kv: (kv[1], kv[0]))[0]


@question("F08", "refunds", "hard", TABLE(USD(), "every reason with at least one processed refund/chargeback in 2024"),
          "Processed refunds and chargebacks in USD with refund date in 2024, by reason.")
def _(R):
    out: dict[str, float] = defaultdict(float)
    for r in R.RF:
        if r["date"].year == 2024:
            out[r["reason"]] += r["usd"]
    return dict(out)


@question("F09", "refunds", "hard", INT, "How many completed orders are fully refunded (§5.4)?")
def _(R):
    tot: dict[int, int] = defaultdict(int)
    for r in R.RF:
        tot[r["order"]] += r["amount"]
    return sum(1 for oid, v in tot.items() if v >= R.w.order_by_id[oid].merch)


@question("F10", "refunds", "hard", NUM(1, "days"),
          "Median days (§1.4) from order date to refund date for processed refunds of type `refund` with refund "
          "date in 2024.")
def _(R):
    return statistics.median((r["date"] - r["o"].rdate).days for r in R.RF
                             if r["type"] == "refund" and r["date"].year == 2024)


@question("F11", "refunds", "medium", INT,
          "How many refunds/chargebacks on orders of non-test persons are still `pending` (current status)?")
def _(R):
    return sum(1 for r in R.w.refunds if r["status"] == "pending" and not R.w.order_by_id[r["order"]].is_test)


@question("F12", "refunds", "medium", INT, "How many chargebacks (non-test) have current status `reversed`?")
def _(R):
    return sum(1 for r in R.w.refunds if r["status"] == "reversed" and not R.w.order_by_id[r["order"]].is_test)


@question("F13", "refunds", "hard", NUM(2, "CAD"),
          "Net sales of the CA store for 2024 in CAD (no conversion): CA gross sales with order date in 2024 minus "
          "processed refunds/chargebacks on CA orders with refund date in 2024.")
def _(R):
    g = sum(o.merch for o in R.co(*Y24) if o.store == "CA")
    r = sum(r["amount"] for r in R.RF if r["date"].year == 2024 and r["o"].store == "CA")
    return (g - r) / 100


@question("F14", "refunds", "hard", USD(),
          "Processed refunds/chargebacks in USD (converted at refund date) on orders placed in 2023 whose refund "
          "date is in 2024.")
def _(R):
    return sum(r["usd"] for r in R.RF if r["date"].year == 2024 and r["o"].rdate.year == 2023)


@question("F15", "refunds", "medium", INT, "How many refund ids (non-test) have current status `failed`?")
def _(R):
    return sum(1 for r in R.w.refunds if r["status"] == "failed" and not R.w.order_by_id[r["order"]].is_test)


@question("F16", "refunds", "hard", USD(), "Net sales in USD for Q1 2024.")
def _(R):
    a, b = date(2024, 1, 1), date(2024, 3, 31)
    return R.gross(R.co(a, b)) - R.refunds(a, b)


@question("F17", "refunds", "hard", PCT(),
          "Of the completed orders placed in 2024 that contain at least one Equipment item, what percentage have at "
          "least one processed refund of type `refund` (any refund date)?")
def _(R):
    eq = [o for o in R.co(*Y24) if any(R.w.products[s]["category"] == "Equipment" for s, *_ in o.lines)]
    ref = {r["order"] for r in R.RF if r["type"] == "refund"}
    return 100.0 * sum(1 for o in eq if o.oid in ref) / len(eq)


@question("F18", "refunds", "hard", STR,
          "Which store had the highest 2024 refund rate (processed refunds+chargebacks USD with refund date in 2024 on "
          "that store's orders ÷ that store's 2024 gross sales USD)? Answer the store code.")
def _(R):
    g: dict[str, float] = defaultdict(float)
    rf: dict[str, float] = defaultdict(float)
    for o in R.co(*Y24):
        g[o.store] += R.gs[o.oid]
    for r in R.RF:
        if r["date"].year == 2024:
            rf[r["o"].store] += r["usd"]
    return max(g, key=lambda k: rf[k] / g[k])


# ================================================================================ questions: subscriptions
@question("S01", "subscriptions", "hard", INT, "How many subscriptions were active (§7.2) at the end of 2023?")
def _(R):
    return len(R.active_subs(date(2023, 12, 31)))


@question("S02", "subscriptions", "hard", INT, "How many subscriptions were active at the end of 2024?")
def _(R):
    return len(R.active_subs(date(2024, 12, 31)))


@question("S03", "subscriptions", "hard", USD(), "MRR (§7.3) in USD at the end of June 2024 (2024-06-30).")
def _(R):
    return R.mrr(date(2024, 6, 30))


@question("S04", "subscriptions", "hard", USD(), "MRR in USD at the end of 2024.")
def _(R):
    return R.mrr(date(2024, 12, 31))


@question("S05", "subscriptions", "hard", USD(), "MRR in USD at the end of 2023.")
def _(R):
    return R.mrr(date(2023, 12, 31))


@question("S06", "subscriptions", "hard", INT,
          "How many subscriptions were paused at the end of 2024 (started, not cancelled, paused)?")
def _(R):
    T = _end_of(D1)
    n = 0
    for s in R.subs:
        st, ca, pa, _ = R.sub_state(s, T)
        n += st and not ca and pa
    return n


@question("S07", "subscriptions", "hard", TABLE(INT, "`starter`, `classic`, `connoisseur`"),
          "Active subscriptions at the end of 2024 by current plan.")
def _(R):
    return dict(Counter(p for _, p in R.active_subs(D1)))


@question("S08", "subscriptions", "medium", INT, "How many subscriptions started in 2024?")
def _(R):
    return sum(1 for s in R.subs if rdate(s["events"][0][1]).year == 2024)


@question("S09", "subscriptions", "hard", INT, "How many subscriptions churned (§7.4) in 2024?")
def _(R):
    return sum(1 for s in R.subs for e in s["events"] if e[0] == "cancelled" and rdate(e[3]).year == 2024)


@question("S10", "subscriptions", "hard", PCT(), "Monthly churn rate (§7.4) for November 2024.")
def _(R):
    churn = sum(1 for s in R.subs for e in s["events"]
                if e[0] == "cancelled" and date(2024, 11, 1) <= rdate(e[3]) <= date(2024, 11, 30))
    return 100.0 * churn / len(R.active_subs(date(2024, 10, 31)))


@question("S11", "subscriptions", "hard", INT, "How many upgrades (§7.5) occurred in 2024 (reporting date of the event)?")
def _(R):
    n = 0
    for s in R.subs:
        plan = None
        for typ, t, p, _ in sorted(s["events"], key=lambda e: e[1]):
            if typ == "plan_changed" and rdate(t).year == 2024 and PLAN_RANK[p] > PLAN_RANK[plan]:
                n += 1
            if typ in ("started", "plan_changed"):
                plan = p
    return n


@question("S12", "subscriptions", "hard", INT, "How many downgrades occurred in 2024?")
def _(R):
    n = 0
    for s in R.subs:
        plan = None
        for typ, t, p, _ in sorted(s["events"], key=lambda e: e[1]):
            if typ == "plan_changed" and rdate(t).year == 2024 and PLAN_RANK[p] < PLAN_RANK[plan]:
                n += 1
            if typ in ("started", "plan_changed"):
                plan = p
    return n


@question("S13", "subscriptions", "hard", NUM(1, "days"),
          "For subscriptions that churned in 2024, the average lifetime in days: (cancellation effective_at − "
          "started occurred_at) in real elapsed days (seconds / 86400), averaged.")
def _(R):
    v = [(e[3] - s["events"][0][1]).total_seconds() / 86400 for s in R.subs for e in s["events"]
         if e[0] == "cancelled" and rdate(e[3]).year == 2024]
    return sum(v) / len(v)


@question("S14", "subscriptions", "hard", USD(), "Gross sales in USD of completed subscription-channel orders placed "
                                                  "in 2023.")
def _(R):
    return R.gross([o for o in R.co(*Y23) if o.channel == "subscription"])


@question("S15", "subscriptions", "hard", INT,
          "How many subscriptions had a cancellation requested (occurred_at) in 2024 that only takes effect in 2025?")
def _(R):
    return sum(1 for s in R.subs for e in s["events"]
               if e[0] == "cancelled" and rdate(e[1]).year == 2024 and rdate(e[3]).year == 2025)


@question("S16", "subscriptions", "hard", INT,
          "How many distinct persons have ever had a subscription (any status, subscription_events.jsonl) and also "
          "placed at least one completed one-off order in 2024?")
def _(R):
    subp = {s["canon"] for s in R.subs}
    return len(subp & {o.canon for o in R.co(*Y24, one_off=True)})


@question("S17", "subscriptions", "hard", TABLE(INT, "currency codes with at least one active subscription"),
          "Active subscriptions at the end of 2024 by subscription currency.")
def _(R):
    return dict(Counter(s["cur"] for s, _ in R.active_subs(D1)))


@question("S18", "subscriptions", "hard", NUM(2, "CAD"),
          "MRR of CAD-denominated active subscriptions at the end of 2024, in CAD (no conversion).")
def _(R):
    return sum(PLAN_PRICES["CAD"][p][1] for s, p in R.active_subs(D1) if s["cur"] == "CAD") / 100


@question("S19", "subscriptions", "hard", PCT(),
          "Of the subscriptions that started in 2023, what percentage were active at the end of 2024?")
def _(R):
    started = [s for s in R.subs if rdate(s["events"][0][1]).year == 2023]
    act = {s["sid"] for s, _ in R.active_subs(D1)}
    return 100.0 * sum(1 for s in started if s["sid"] in act) / len(started)


@question("S20", "subscriptions", "medium", INT, "How many subscriptions had at least one `paused` event in 2024?")
def _(R):
    return sum(1 for s in R.subs if any(e[0] == "paused" and rdate(e[1]).year == 2024 for e in s["events"]))


@question("S21", "subscriptions", "hard", USD(), "MRR in USD at the end of March 2024 (2024-03-31).")
def _(R):
    return R.mrr(date(2024, 3, 31))


@question("S22", "subscriptions", "hard", INT, "How many subscriptions were active at the end of 2024-04-30?")
def _(R):
    return len(R.active_subs(date(2024, 4, 30)))


@question("S23", "subscriptions", "medium", INT,
          "How many completed subscription-channel orders were placed in 2024?")
def _(R):
    return sum(1 for o in R.co(*Y24) if o.channel == "subscription")


# ================================================================================ questions: clickstream
NOV = (date(2024, 11, 1), date(2024, 11, 30))


def _nov_events(R):
    for s in R.sessions:
        for e in s["events"]:
            if NOV[0] <= rdate(e[0]) <= NOV[1]:
                yield s, e


@question("W01", "clickstream", "hard", INT, "How many sessions (§8, after exclusions) were there in November 2024, "
                                             "all platforms?")
def _(R):
    return len(R.nov_sessions())


@question("W02", "clickstream", "hard", TABLE(INT, "`web`, `ios`, `android`"),
          "Sessions in November 2024 by platform (after exclusions).")
def _(R):
    return dict(Counter(s["platform"] for s in R.nov_sessions()))


@question("W03", "clickstream", "hard", PCT(), "Session conversion rate (§8.5) in November 2024, all platforms.")
def _(R):
    ss = R.nov_sessions()
    return 100.0 * sum(1 for s in ss if any(e[1] == "purchase" for e in s["events"])) / len(ss)


@question("W04", "clickstream", "hard", TABLE(PCT(), "`web`, `ios`, `android`"),
          "Session conversion rate in November 2024 by platform.")
def _(R):
    n, k = Counter(), Counter()
    for s in R.nov_sessions():
        n[s["platform"]] += 1
        k[s["platform"]] += any(e[1] == "purchase" for e in s["events"])
    return {p: 100.0 * k[p] / n[p] for p in n}


@question("W05", "clickstream", "hard", TABLE(INT, "`product_view`, `add_to_cart`, `begin_checkout`, `purchase`"),
          "Funnel for November 2024: number of sessions (after exclusions) reaching each stage (§8.5).")
def _(R):
    out = Counter()
    for s in R.nov_sessions():
        for st in {e[1] for e in s["events"]} & {"product_view", "add_to_cart", "begin_checkout", "purchase"}:
            out[st] += 1
    return dict(out)


@question("W06", "clickstream", "hard", INT,
          "How many web sessions in November 2024 (first event in November) are excluded under §8.3 (bots, office "
          "network or test persons)?")
def _(R):
    return sum(1 for s in R.sessions_all if s["platform"] == "web" and s["excluded"]
               and NOV[0] <= s["date"] <= NOV[1])


@question("W07", "clickstream", "medium", INT,
          "How many web sessions in November 2024 (first event in November) have a bot user agent (§8.3)?")
def _(R):
    return sum(1 for s in R.sessions_all if s["bot"] and NOV[0] <= s["date"] <= NOV[1])


@question("W08", "clickstream", "hard", INT,
          "How many distinct devices (§8.6) had at least one event (in a non-excluded session) with reporting date "
          "2024-11-29?")
def _(R):
    return len({s["key"] for s, e in _nov_events(R) if rdate(e[0]) == date(2024, 11, 29)})


@question("W09", "clickstream", "hard", INT,
          "How many events (non-excluded sessions) have a reporting-time wall clock on 2024-11-03 between 01:00:00 "
          "and 01:59:59.999 (America/Chicago; note this hour occurs twice that night)?")
def _(R):
    return sum(1 for s, e in _nov_events(R) if e[0].astimezone(RTZ).date() == date(2024, 11, 3)
               and e[0].astimezone(RTZ).hour == 1)


@question("W10", "clickstream", "hard", INT,
          "How many events (after deduplication, non-excluded sessions) have a reporting date in November 2024?")
def _(R):
    return sum(1 for _ in _nov_events(R))


@question("W11", "clickstream", "hard", STR,
          "Which current SKU had the most product_view events in November 2024 (non-excluded sessions, event date)?")
def _(R):
    c = Counter(e[2] for s, e in _nov_events(R) if e[1] == "product_view")
    return max(c.items(), key=lambda kv: (kv[1], kv[0]))[0]


@question("W12", "clickstream", "hard", INT,
          "How many product_view events for TEA-MATCHA-CER-30 (current SKU, so including old codes) were there in "
          "November 2024 (non-excluded sessions, event date)?")
def _(R):
    return sum(1 for s, e in _nov_events(R) if e[1] == "product_view" and e[2] == "TEA-MATCHA-CER-30")


@question("W13", "clickstream", "hard", NUM(1, "seconds"),
          "Median duration in seconds (§8.4) of app sessions (ios + android) in November 2024 (after exclusions).")
def _(R):
    return statistics.median((s["events"][-1][0] - s["events"][0][0]).total_seconds() for s in R.nov_sessions()
                             if s["platform"] != "web")


@question("W14", "clickstream", "hard", NUM(3, "events per session"),
          "Average number of events per session for sessions in November 2024 (after exclusions and deduplication; "
          "count all of each session's events).")
def _(R):
    ss = R.nov_sessions()
    return sum(len(s["events"]) for s in ss) / len(ss)


@question("W15", "clickstream", "hard", INT,
          "How many distinct persons were logged in (customer_id / uid present) on at least one event whose own "
          "reporting date is in November 2024 (events of non-excluded sessions)?")
def _(R):
    return len({R.person_of(e[4]) for s, e in _nov_events(R) if e[4]})


@question("W16", "clickstream", "hard", INT,
          "How many purchase events in November 2024 (non-excluded sessions, event date) reference an order that "
          "is a completed order?")
def _(R):
    return sum(1 for s, e in _nov_events(R) if e[1] == "purchase" and R.w.is_valid(R.w.order_by_id[e[3]]))


@question("W17", "clickstream", "hard", PCT(),
          "Of the completed one-off orders with order date in November 2024 (all channels web/ios/android), what "
          "percentage have at least one purchase event (in a non-excluded session, any date) referencing them?")
def _(R):
    seen = {e[3] for s in R.sessions for e in s["events"] if e[1] == "purchase"}
    os_ = R.co(*NOV, one_off=True)
    return 100.0 * sum(1 for o in os_ if o.oid in seen) / len(os_)


@question("W18", "clickstream", "hard", INT,
          "On Black Friday 2024-11-29, which hour of day (0–23, reporting time) had the most sessions starting "
          "(after exclusions)? Ties: earlier hour.")
def _(R):
    c = Counter(s["start"].astimezone(RTZ).hour for s in R.sessions if s["date"] == date(2024, 11, 29))
    return max(c.items(), key=lambda kv: (kv[1], -kv[0]))[0]


@question("W19", "clickstream", "hard", INT,
          "How many add_to_cart events from the apps (ios + android) are there in November 2024 after deduplication "
          "(non-excluded sessions, event date)?")
def _(R):
    return sum(1 for s, e in _nov_events(R) if e[1] == "add_to_cart" and s["platform"] != "web")


@question("W20", "clickstream", "hard", INT, "How many sessions (after exclusions) have reporting date 2024-11-03?")
def _(R):
    return sum(1 for s in R.sessions if s["date"] == date(2024, 11, 3))


@question("W21", "clickstream", "hard", NUM(2, "minutes"),
          "Average duration in minutes of web sessions in November 2024 (after exclusions).")
def _(R):
    v = [(s["events"][-1][0] - s["events"][0][0]).total_seconds() / 60 for s in R.nov_sessions()
         if s["platform"] == "web"]
    return sum(v) / len(v)


@question("W22", "clickstream", "medium", INT,
          "How many distinct web anonymous_ids appear in the non-excluded web sessions in November 2024 (sessions "
          "whose first event is in November, §8.4)?")
def _(R):
    return len({s["key"] for s in R.nov_sessions() if s["platform"] == "web"})


# ================================================================================ questions: support
def _tix(R, a, b):
    return [t for t in R.tickets if a <= t["date"] <= b]


def _hours(a, b):
    return (b - a).total_seconds() / 3600


@question("T01", "support", "medium", INT, "How many tickets (§9.1 exclusions applied) have a ticket date in 2024?")
def _(R):
    return len(_tix(R, *Y24))


@question("T02", "support", "medium", INT, "How many tickets have a ticket date in 2023?")
def _(R):
    return len(_tix(R, *Y23))


@question("T03", "support", "hard", TABLE(NUM(2, "hours"), "`low`, `normal`, `high`, `urgent`"),
          "Median first-response time in hours by priority for tickets with ticket date in 2024.")
def _(R):
    by = defaultdict(list)
    for t in _tix(R, *Y24):
        if t["first_response"]:
            by[t["priority"]].append(_hours(t["created"], t["first_response"]))
    return {k: statistics.median(v) for k, v in by.items()}


@question("T04", "support", "hard", NUM(2, "hours"),
          "Mean first-response time in hours for tickets with ticket date in November 2024.")
def _(R):
    v = [_hours(t["created"], t["first_response"]) for t in _tix(R, *NOV) if t["first_response"]]
    return sum(v) / len(v)


@question("T05", "support", "hard", PCT(),
          "Of the tickets with ticket date in 2024 that have a resolved_at, what percentage were resolved within 24 "
          "hours (resolution time ≤ 24.0 h)?")
def _(R):
    v = [_hours(t["created"], t["resolved"]) for t in _tix(R, *Y24) if t["resolved"]]
    return 100.0 * sum(1 for x in v if x <= 24.0) / len(v)


@question("T06", "support", "medium", TABLE(NUM(3, "CSAT points"), "`email`, `chat`, `web_form`, `phone`"),
          "Average CSAT by ticket channel for tickets with ticket date in 2024.")
def _(R):
    by = defaultdict(list)
    for t in _tix(R, *Y24):
        if t["csat"] is not None:
            by[t["channel"]].append(t["csat"])
    return {k: sum(v) / len(v) for k, v in by.items()}


@question("T07", "support", "medium", NUM(3, "CSAT points"), "Average CSAT for tickets with ticket date in 2023.")
def _(R):
    v = [t["csat"] for t in _tix(R, *Y23) if t["csat"] is not None]
    return sum(v) / len(v)


@question("T08", "support", "hard", INT,
          "How many persons opened 3 or more tickets over the whole period?")
def _(R):
    c = Counter(t["canon"] for t in R.tickets if t["canon"])
    return sum(1 for v in c.values() if v >= 3)


@question("T09", "support", "medium", INT, "How many non-customer tickets (§9.2, spam excluded) are there over the "
                                           "whole period?")
def _(R):
    return sum(1 for t in R.tickets if t["canon"] is None)


@question("T10", "support", "easy", INT, "How many distinct spam tickets are there (category `spam`, whole period)?")
def _(R):
    return sum(1 for t in R.w.tickets if t["category"] == "spam")


@question("T11", "support", "hard", NUM(2, "tickets per 1,000 orders"),
          "Tickets per 1,000 completed orders in 2024: tickets with ticket date in 2024 ÷ completed orders placed in "
          "2024 × 1000.")
def _(R):
    return 1000.0 * len(_tix(R, *Y24)) / len(R.co(*Y24))


@question("T12", "support", "medium", TABLE(INT, "every category with at least one ticket"),
          "Tickets with ticket date in 2024 by category.")
def _(R):
    return dict(Counter(t["category"] for t in _tix(R, *Y24)))


@question("T13", "support", "medium", INT,
          "How many tickets (whole period, exclusions applied) have no first response?")
def _(R):
    return sum(1 for t in R.tickets if t["first_response"] is None)


@question("T14", "support", "hard", NUM(2, "hours"),
          "Mean resolution time in hours of urgent tickets with ticket date in 2024 (tickets with resolved_at).")
def _(R):
    v = [_hours(t["created"], t["resolved"]) for t in _tix(R, *Y24) if t["priority"] == "urgent" and t["resolved"]]
    return sum(v) / len(v)


@question("T15", "support", "medium", INT, "How many distinct persons opened at least one ticket with ticket date in "
                                           "2024?")
def _(R):
    return len({t["canon"] for t in _tix(R, *Y24) if t["canon"]})


@question("T16", "support", "hard", PCT(),
          "Of the persons who opened a ticket with ticket date in 2024, what percentage also have a processed "
          "refund of type `refund` with refund date in 2024 on one of their orders?")
def _(R):
    p = {t["canon"] for t in _tix(R, *Y24) if t["canon"]}
    r = {r["o"].canon for r in R.RF if r["type"] == "refund" and r["date"].year == 2024}
    return 100.0 * len(p & r) / len(p)


@question("T17", "support", "hard", NUM(2, "hours"),
          "Median first-response time in hours for tickets with ticket date 2024-11-02 or 2024-11-03.")
def _(R):
    return statistics.median(_hours(t["created"], t["first_response"])
                             for t in _tix(R, date(2024, 11, 2), date(2024, 11, 3)) if t["first_response"])


@question("T18", "support", "medium", INT, "How many tickets have ticket date 2024-01-01?")
def _(R):
    return len(_tix(R, date(2024, 1, 1), date(2024, 1, 1)))


@question("T19", "support", "hard", NUM(2, "hours"),
          "Median first-response time in hours for tickets with ticket date in March 2024.")
def _(R):
    return statistics.median(_hours(t["created"], t["first_response"])
                             for t in _tix(R, date(2024, 3, 1), date(2024, 3, 31)) if t["first_response"])


# ================================================================================ questions: marketing & cohorts
def _spend(R, a: date, b: date, ch=None):
    tot = 0.0
    for sp in R.w.spend:
        y, m = map(int, sp["month"].split("-"))
        if a <= date(y, m, 1) <= b and (ch is None or sp["channel"] == ch):
            tot += R.w.usd(round(sp["amount"] * 100), sp["cur"], _month_end(y, m))
    return tot


def _new(R, a, b, ch=None):
    return [p for p, o in R.first.items() if a <= o.rdate <= b
            and (ch is None or (R.persons[p].channel or "unknown") == ch)]


@question("M01", "marketing", "hard", USD(), "Total marketing spend in USD for 2024 (§10.1).")
def _(R):
    return _spend(R, *Y24)


@question("M02", "marketing", "hard", TABLE(USD(), "`paid_search`, `paid_social`, `affiliate`, `email`"),
          "Marketing spend in USD by channel for 2023.")
def _(R):
    return {ch: _spend(R, *Y23, ch) for ch in PAID_CHANNELS}


@question("M03", "marketing", "hard", INT, "How many new customers (§10.2) were there in 2024?")
def _(R):
    return len(_new(R, *Y24))


@question("M04", "marketing", "hard", TABLE(INT, "normalised acquisition channels (incl. `unknown`, `legacy_import`) "
                                                 "with at least one new customer"),
          "New customers in 2024 by acquisition channel.")
def _(R):
    return dict(Counter(R.persons[p].channel or "unknown" for p in _new(R, *Y24)))


for _qid, _ch, _yr in [("M05", "paid_search", 2024), ("M06", "paid_social", 2024), ("M07", "affiliate", 2023),
                       ("M08", "email", 2024), ("M09", "paid_social", 2023)]:
    def _mk(ch=_ch, yr=_yr):
        def f(R):
            a, b = date(yr, 1, 1), date(yr, 12, 31)
            return _spend(R, a, b, ch) / len(_new(R, a, b, ch))
        return f
    question(_qid, "marketing", "hard", USD(), f"CAC (§10.3) in USD for channel `{_ch}` in {_yr}.")(_mk())


@question("M10", "marketing", "hard", USD(),
          "Blended paid CAC for 2024: total 2024 spend (all four channels) ÷ 2024 new customers whose acquisition "
          "channel is one of paid_search, paid_social, affiliate, email.")
def _(R):
    n = sum(len(_new(R, *Y24, ch)) for ch in PAID_CHANNELS)
    return _spend(R, *Y24) / n


@question("M11", "marketing", "medium", PCT(),
          "Repeat purchase rate 2024: of persons with at least one completed order in 2024, the percentage with at "
          "least two completed orders in 2024.")
def _(R):
    c = Counter(o.canon for o in R.co(*Y24))
    return 100.0 * sum(1 for v in c.values() if v >= 2) / len(c)


@question("M12", "marketing", "hard", PCT(),
          "Of persons whose first order (§10.2) has an order date in Q1 2023, what percentage placed another "
          "completed order within 90 days (second order's order date − first order's order date ≤ 90 days)?")
def _(R):
    ps = _new(R, date(2023, 1, 1), date(2023, 3, 31))
    k = sum(1 for p in ps if len(R.co_by_person[p]) > 1 and (R.co_by_person[p][1].rdate - R.first[p].rdate).days <= 90)
    return 100.0 * k / len(ps)


@question("M13", "marketing", "hard", PCT(),
          "Of persons whose first order is in 2023, what percentage placed at least one completed order in 2024?")
def _(R):
    ps = _new(R, *Y23)
    return 100.0 * sum(1 for p in ps if any(o.rdate.year == 2024 for o in R.co_by_person[p])) / len(ps)


@question("M14", "marketing", "hard", USD(),
          "For persons whose first order is in 2023: their total gross sales in USD over 2023–2024 minus processed "
          "refunds/chargebacks (USD at refund date) on their orders, divided by the number of such persons.")
def _(R):
    ps = set(_new(R, *Y23))
    g = sum(R.gs[o.oid] for p in ps for o in R.co_by_person[p])
    r = sum(r["usd"] for r in R.RF if r["o"].canon in ps)
    return (g - r) / len(ps)


@question("M15", "marketing", "hard", LIST(True),
          "List the 10 persons with the highest 2024 gross sales in USD, highest first, as canonical ids "
          "(`CU-123456`).")
def _(R):
    out: dict[int, float] = defaultdict(float)
    for o in R.co(*Y24):
        out[o.canon] += R.gs[o.oid]
    return [f"CU-{p}" for p, _ in sorted(out.items(), key=lambda kv: (-kv[1], kv[0]))[:10]]


@question("M16", "marketing", "medium", INT, "How many persons placed at least 5 completed orders in 2024?")
def _(R):
    return sum(1 for v in Counter(o.canon for o in R.co(*Y24)).values() if v >= 5)


@question("M17", "marketing", "hard", INT,
          "Lapsed customers: how many persons have at least 2 completed orders in total and their latest completed "
          "order has an order date before 2024-07-01?")
def _(R):
    return sum(1 for p, os_ in R.co_by_person.items() if len(os_) >= 2 and os_[-1].rdate < date(2024, 7, 1))


@question("M18", "marketing", "hard", NUM(2, "days"),
          "Among persons with at least two completed orders, the average number of days (§1.4) between their first "
          "and second completed order.")
def _(R):
    v = [(os_[1].rdate - os_[0].rdate).days for os_ in R.co_by_person.values() if len(os_) >= 2]
    return sum(v) / len(v)


@question("M19", "marketing", "hard", PCT(),
          "What share (%) of 2024 gross sales (USD) came from new customers of 2024 (persons whose first order is "
          "in 2024)?")
def _(R):
    ps = set(_new(R, *Y24))
    os_ = R.co(*Y24)
    return 100.0 * R.gross([o for o in os_ if o.canon in ps]) / R.gross(os_)


@question("M20", "marketing", "hard", STR,
          "Which person country (ISO alpha-2) had the highest average order value (gross sales USD ÷ orders) on "
          "one-off completed orders placed in 2024? Consider only countries with at least 200 such orders.")
def _(R):
    g, n = defaultdict(float), Counter()
    for o in R.co(*Y24, one_off=True):
        k = R.persons[o.canon].country
        g[k] += R.gs[o.oid]
        n[k] += 1
    return max((g[k] / n[k], k) for k in n if n[k] >= 200)[1]


@question("M21", "marketing", "hard", USD(), "Marketing spend in USD for the UK store in Q4 2024.")
def _(R):
    tot = 0.0
    for sp in R.w.spend:
        y, m = map(int, sp["month"].split("-"))
        if sp["store"] == "UK" and y == 2024 and m >= 10:
            tot += R.w.usd(round(sp["amount"] * 100), sp["cur"], _month_end(y, m))
    return tot


# ------------------------------------------------------------------------------------------------ grading
GRADING_PY = r'''"""Answer comparison shared by eval_public.py, check.py and the hidden grader (identical code)."""
import math


def _num(x):
    if isinstance(x, bool) or x is None:
        return None
    if isinstance(x, (int, float)):
        return float(x) if math.isfinite(x) else None
    if isinstance(x, str):
        try:
            v = float(x.strip().replace(",", ""))
        except ValueError:
            return None
        return v if math.isfinite(v) else None
    return None


def _str(x):
    if isinstance(x, str):
        return " ".join(x.split()).casefold()
    if isinstance(x, (int, float)) and not isinstance(x, bool):
        return str(x).casefold()
    return None


def check(fmt, expected, got):
    """True if `got` matches `expected` under the README tolerance rules for this answer format."""
    t = fmt["type"]
    if t == "int":
        v = _num(got)
        return v is not None and v == float(expected)
    if t == "num":
        v = _num(got)
        return v is not None and abs(v - float(expected)) <= 10.0 ** (-fmt["dp"]) * 1.000001 + 1e-9
    if t == "str":
        s = _str(got)
        return s is not None and s == _str(expected)
    if t == "list":
        if not isinstance(got, list) or len(got) != len(expected):
            return False
        a = [_str(x) for x in got]
        b = [_str(x) for x in expected]
        if any(x is None for x in a):
            return False
        return a == b if fmt.get("ordered", True) else sorted(a) == sorted(b)
    if t == "table":
        if not isinstance(got, dict):
            return False
        g = {}
        for k, v in got.items():
            kk = _str(k)
            if kk is None or kk in g:
                return False
            g[kk] = v
        e = {_str(k): v for k, v in expected.items()}
        if set(g) != set(e):
            return False
        return all(check(fmt["value"], e[k], g[k]) for k in e)
    return False


def score(questions, expected, answers):
    """questions: list of {id, format}; expected: {id: value}; answers: parsed answers.json (anything)."""
    if not isinstance(answers, dict):
        answers = {}
    res = {}
    for q in questions:
        qid = q["id"]
        try:
            res[qid] = qid in answers and bool(check(q["format"], expected[qid], answers[qid]))
        except Exception:
            res[qid] = False
    return res
'''

EVAL_PUBLIC_PY = r'''"""Public evaluator: scores answers.json against the public worked examples. Prints JSON.

Usage: python3 eval_public.py     (public_score = % of public example questions answered correctly)
       python3 check.py [area]    (human-readable diff of public questions)
"""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from _grading import score


def load():
    qs = json.load(open(os.path.join(HERE, "questions.json")))
    exp = json.load(open(os.path.join(HERE, "examples", "public_answers.json")))
    pub = [q for q in qs if q["id"] in exp]
    try:
        with open(os.path.join(HERE, "answers.json")) as f:
            ans = json.load(f)
        err = None if isinstance(ans, dict) else "answers.json is not a JSON object"
    except Exception as e:  # missing or malformed file scores 0
        ans, err = {}, f"{type(e).__name__}: {e}"[:200]
    return qs, pub, exp, ans, err


def main():
    qs, pub, exp, ans, err = load()
    res = score(pub, exp, ans)
    by_area = {}
    for q in pub:
        a = by_area.setdefault(q["area"], [0, 0])
        a[0] += int(res[q["id"]])
        a[1] += 1
    ok = sum(res.values())
    answered = sum(1 for q in qs if isinstance(ans, dict) and q["id"] in ans)
    print(json.dumps({
        "public_score": round(100.0 * ok / len(pub), 4),
        "all_ok": ok == len(pub),
        "correct": ok, "total": len(pub),
        "answered_all_questions": f"{answered}/{len(qs)}",
        "answers_error": err,
        "areas": {k: f"{a}/{b}" for k, (a, b) in by_area.items()},
    }))


if __name__ == "__main__":
    main()
'''

CHECK_PY = r'''"""Human-readable check of the public worked examples: shows each wrong/missing answer next to the expected one."""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from _grading import check
from eval_public import load


def main():
    flt = " ".join(sys.argv[1:]).lower()
    qs, pub, exp, ans, err = load()
    if err:
        print("answers.json problem:", err)
    bad = 0
    for q in pub:
        if flt and flt not in q["area"]:
            continue
        got = ans.get(q["id"], "<missing>") if isinstance(ans, dict) else "<missing>"
        ok = q["id"] in ans and check(q["format"], exp[q["id"]], got)
        if not ok:
            bad += 1
            print(f"[{q['id']} {q['area']}] {q['question']}\n    expected: {json.dumps(exp[q['id']])[:300]}\n"
                  f"    got:      {json.dumps(got)[:300]}\n")
    missing = [q["id"] for q in qs if q["id"] not in exp and q["id"] not in ans]
    print(f"{bad} public question(s) wrong or missing; {len(missing)} hidden question(s) unanswered"
          + (f" (e.g. {', '.join(missing[:8])})" if missing else ""))


if __name__ == "__main__":
    main()
'''

README_MD = r'''# Thistle & Kettle — analytics question sweep

Leadership, finance and ops sent a list of {n_q} questions (`questions.json`, also readable in `QUESTIONS.md`).
Answer all of them **exactly** from the raw export in `data/`, following `DATA_DICTIONARY.md` (what the files
contain) and `POLICIES.md` (binding definitions: identity, test accounts, completed orders, FX, refunds, MRR,
sessions, ...). Only Python 3.12 with the standard library and numpy is available (no pandas, no network).

## Deliverable
Write `answers.json`: one JSON object mapping question id → answer, e.g.
```json
{{"R01": 1234, "R03": 98765.43, "R19": ["CODE1", "CODE2", "..."], "R26": {{"web": 1, "ios": 2}}}}
```
Each question states its answer format:
- **integer** — an exact count.
- **number** — rounded to the stated number of decimal places; an answer is accepted if it is within one unit
  of the last stated decimal place of the reference (e.g. ±0.01 for 2 decimals). Percentages use the 0–100 scale.
- **string** — compared after trimming and case-folding (ids like `CU-104233`, `TK-1000123`, dates `YYYY-MM-DD`).
- **JSON array of strings** — exact length and order.
- **JSON object** — must have exactly the requested keys (case-insensitive), each value graded with the rule above.

Numbers may be JSON numbers or numeric strings. Missing, malformed or wrongly-typed answers score 0 for that
question; an unparsable `answers.json` scores 0 overall.

## Worked examples and scoring
`examples/public_answers.json` gives the reference answers for {n_pub} of the questions (spread across all areas
and difficulties) so you can validate your pipeline. Your score is the percentage of the **other {n_hid}**
questions answered correctly; their answers are not available anywhere on this machine.

- `python3 eval_public.py` — JSON summary of your answers to the worked-example questions.
- `python3 check.py [area]` — shows wrong/missing worked-example answers next to the expected ones.

Areas: data_quality, customers, orders, products, refunds, subscriptions, clickstream, support, marketing.
Many questions share the same cleaning rules — a mistake in one rule usually breaks a whole cluster of answers,
so use the worked examples to verify each rule. Keep your analysis code in the repository and commit as you go.
'''


def _fmt_text(f: dict[str, Any]) -> str:
    t = f["type"]
    if t == "int":
        return "Answer: an integer."
    if t == "num":
        return f"Answer: a number ({f['unit']}) rounded to {f['dp']} decimal places."
    if t == "str":
        return "Answer: a string."
    if t == "list":
        return "Answer: a JSON array of strings" + (" in the stated order." if f.get("ordered", True) else ".")
    v = f["value"]
    vt = "integers" if v["type"] == "int" else f"numbers ({v['unit']}) rounded to {v['dp']} decimal places"
    return f"Answer: a JSON object whose keys are {f['keys']} and whose values are {vt}."


def _normalise(fmt: dict[str, Any], v: Any) -> Any:
    t = fmt["type"]
    if t == "int":
        assert float(v) == int(v), v
        return int(v)
    if t == "num":
        return round(float(v), fmt["dp"])
    if t == "str":
        return str(v)
    if t == "list":
        return [str(x) for x in v]
    return {str(k): _normalise(fmt["value"], x) for k, x in sorted(v.items())}


def split_public(qs: list[dict[str, Any]], seed: int = SEED, frac: float = 0.28) -> set[str]:
    rng = random.Random(f"{seed}-split")
    pub: set[str] = set()
    groups: dict[tuple[str, str], list[str]] = defaultdict(list)
    for q in qs:
        groups[(q["area"], q["difficulty"])].append(q["id"])
    carry = 0.0
    for key in sorted(groups):
        ids = sorted(groups[key])
        rng.shuffle(ids)
        want = len(ids) * frac + carry
        k = int(want + 0.5)
        carry = want - k
        pub.update(ids[:k])
    # questions whose answers are arithmetic re-aggregations of each other share one fate (all hidden if any is)
    for group in LINKED:
        if not group <= pub:
            pub -= group
    return pub


LINKED = [{"C02", "C04", "C06"}, {"R03", "R06"}, {"R04", "R05", "R12"}, {"R07", "R40"}, {"S02", "S07", "S17"},
          {"T01", "T12"}, {"D04", "D06"}, {"R02", "R26"}, {"F01", "F08"}, {"W01", "W02"}, {"M03", "M04"}]


def _cache_dir() -> Path:
    import tempfile
    h = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16]
    return Path(tempfile.gettempdir()) / "ttc_data_analysis_cache" / h


def build(use_cache: bool = True) -> tuple[dict[str, bytes], dict[str, Any], dict[str, Any]]:
    """Generate the export files and reference answers (cached on disk by module hash)."""
    cdir = _cache_dir()
    if use_cache and (cdir / "done").exists():
        try:
            files = {}
            for p in (cdir / "files").rglob("*"):
                if p.is_file():
                    files[str(p.relative_to(cdir / "files"))] = p.read_bytes()
            answers = json.loads((cdir / "answers.json").read_text())
            meta = json.loads((cdir / "meta.json").read_text())
            return files, answers, meta
        except (OSError, ValueError):
            pass
    w = World()
    files, meta = export(w)
    R = Ref(w, meta)
    answers = {q["id"]: _normalise(q["format"], q["fn"](R)) for q in QUESTIONS}
    if use_cache:
        try:
            tmp = cdir.with_name(cdir.name + f".tmp{random.randrange(1 << 30)}")
            for k, v in files.items():
                (tmp / "files" / k).parent.mkdir(parents=True, exist_ok=True)
                (tmp / "files" / k).write_bytes(v)
            (tmp / "answers.json").write_text(json.dumps(answers))
            (tmp / "meta.json").write_text(json.dumps(meta))
            (tmp / "done").write_text("ok")
            if not cdir.exists():
                tmp.rename(cdir)
        except OSError:
            pass
    return files, answers, meta


class DataAnalysisTask(ResearchTask):
    name = "data_analysis"
    description = ("Answer ~200 leadership/finance/ops questions exactly from a messy multi-system e-commerce export "
                   "(two order platforms, FX, refunds, subscriptions, clickstream, support); graded on held-out "
                   "questions.")
    decomposability = "highly_decomposable"

    def __init__(self) -> None:
        self.files, self.answers, self.meta = build()
        self.questions = [{"id": q["id"], "area": q["area"], "difficulty": q["difficulty"], "format": q["format"],
                           "question": q["text"] + " " + _fmt_text(q["format"])} for q in QUESTIONS]
        self.public_ids = split_public(QUESTIONS)
        self.public = [q for q in self.questions if q["id"] in self.public_ids]
        self.hidden = [q for q in self.questions if q["id"] not in self.public_ids]

    def _questions_md(self) -> str:
        out = ["# Questions", "", "Answer every question in `answers.json` (see README). Questions marked "
               "*(worked example)* have their reference answer in `examples/public_answers.json`.", ""]
        area = None
        for q in self.questions:
            if q["area"] != area:
                area = q["area"]
                out += ["", f"## {area}", ""]
            tag = " *(worked example)*" if q["id"] in self.public_ids else ""
            out.append(f"- **{q['id']}**{tag}: {q['question']}")
        return "\n".join(out) + "\n"

    def starter_files(self) -> dict[str, str | bytes]:
        files: dict[str, str | bytes] = dict(self.files)
        files["README.md"] = README_MD.format(n_q=len(self.questions), n_pub=len(self.public), n_hid=len(self.hidden))
        files["DATA_DICTIONARY.md"] = (DATA / "DATA_DICTIONARY.md").read_text()
        files["POLICIES.md"] = (DATA / "POLICIES.md").read_text()
        files["questions.json"] = json.dumps([{k: q[k] for k in ("id", "area", "question", "format")}
                                              for q in self.questions], indent=1) + "\n"
        files["QUESTIONS.md"] = self._questions_md()
        files["examples/public_answers.json"] = json.dumps({q["id"]: self.answers[q["id"]] for q in self.public},
                                                           indent=1) + "\n"
        files["answers.json"] = "{}\n"
        files["_grading.py"] = GRADING_PY
        files["eval_public.py"] = EVAL_PUBLIC_PY
        files["check.py"] = CHECK_PY
        return files

    def prompt(self) -> str:
        return (
            "You are a data analyst working inside an offline git repository at `/workspace`.\n"
            "Read `README.md`, `DATA_DICTIONARY.md`, `POLICIES.md` and `QUESTIONS.md`. Answer every question in "
            "`questions.json` exactly, from the raw files in `data/`, and write the answers to `answers.json` "
            "(question id -> answer). You are graded on the questions whose answers are not given; "
            "`examples/public_answers.json` holds worked-example answers for the rest.\n"
            "Run `python3 eval_public.py` / `python3 check.py` to validate against the worked examples, keep your "
            "analysis code in the repo, commit milestones, and stop with a summary when you are done."
        )

    def read_answers(self, jail: GitJail) -> tuple[Any, str | None]:
        try:
            p = jail.resolve_workspace_path("answers.json")
            if not p.is_file():
                return {}, "answers.json missing"
            if p.stat().st_size > 5_000_000:
                return {}, "answers.json too large"
            ans = json.loads(p.read_text(errors="replace"))
        except (OSError, ValueError, RecursionError) as e:
            return {}, f"{type(e).__name__}: {e}"[:200]
        if not isinstance(ans, dict):
            return {}, "answers.json is not a JSON object"
        return ans, None

    def grade(self, jail: GitJail, include_hidden: bool = True) -> EvalResult:
        t0 = time.monotonic()
        ns: dict[str, Any] = {}
        exec(GRADING_PY, ns)
        ans, err = self.read_answers(jail)
        pub_res = ns["score"](self.public, self.answers, ans)
        pub = 100.0 * sum(pub_res.values()) / len(self.public)
        if include_hidden:
            hid_res = ns["score"](self.hidden, self.answers, ans)
            hid = 100.0 * sum(hid_res.values()) / len(self.hidden)
        else:
            hid_res, hid = pub_res, pub
        by_area: dict[str, list[int]] = {}
        for q in self.hidden:
            a = by_area.setdefault(q["area"], [0, 0])
            a[0] += int(hid_res.get(q["id"], False))
            a[1] += 1
        return EvalResult(
            task_name=self.name, public_score=pub, hidden_score=hid, valid=True,
            summary=f"valid=True pub={pub:.2f} hid={hid:.2f} correct={sum(hid_res.values())}/{len(self.hidden)}"
            + (f" answers_error={err}" if err else ""),
            details={"hidden": hid_res if include_hidden else {}, "public_correct": sum(pub_res.values()),
                     "areas": {k: f"{a}/{b}" for k, (a, b) in by_area.items()}, "error": err},
            duration_s=time.monotonic() - t0,
        )
