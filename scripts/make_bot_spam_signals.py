"""Bot-spam signals test dataset.

Designed to trigger the similarity/coordination (potential coordination-risk)
analysis in CivicLens:

* Near-duplicate negative comments (same text, minor/no variation)
* Concentrated in a short time window
* Written by a small number of distinct authors
* Predominantly negative sentiment (rating-tanking pattern)

Legitimate, varied comments are mixed in so the contrast is visible on the
Review integrity page.
"""

from __future__ import annotations

import csv
import os
from datetime import date, timedelta

OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "testdataset")
os.makedirs(OUT_DIR, exist_ok=True)

BASE = date(2026, 2, 10)


def d(offset: int) -> str:
    return str(BASE + timedelta(days=offset))


# --------------------------------------------------------------------------- rows
ROWS: list[list] = []
header = [
    "comment_id",
    "comment",
    "date",
    "author_id",
    "region",
    "respondent_category",
    "channel",
    "policy_clause",
    "rating",
    "sentiment_label",
]

# Cluster A: near-duplicate "scam" spam from 2 authors, same day.
scam_text = (
    "This agriculture support scheme is a complete scam. It only benefits "
    "big farmers and wastes taxpayer money. Do not apply, it is a trap."
)
for i in range(12):
    ROWS.append([
        f"SPAM-A-{i+1:02d}",
        scam_text,
        d(0),
        f"SPAM-AUTH-{(i % 2) + 1}",
        "Bihar",
        "Smallholder farmer",
        "Online portal",
        "1.1",
        1,
        "negative",
    ])

# Cluster B: near-duplicate "portal rejects" spam from 2 authors, same day.
portal_text = (
    "The online portal keeps rejecting every application without reason. "
    "It is a broken system designed to deny farmers their subsidy."
)
for i in range(10):
    ROWS.append([
        f"SPAM-B-{i+1:02d}",
        portal_text,
        d(0),
        f"SPAM-AUTH-{(i % 2) + 1}",
        "Karnataka",
        "Marginal farmer",
        "Common Service Centre",
        "4.1",
        1,
        "negative",
    ])

# Cluster C: near-duplicate "corrupt officials" spam from 1 author, same day.
corrupt_text = (
    "Officials at the district office demand bribes before approving any "
    "application. The whole grievance process is corrupt."
)
for i in range(8):
    ROWS.append([
        f"SPAM-C-{i+1:02d}",
        corrupt_text,
        d(1),
        "SPAM-AUTH-1",
        "Uttar Pradesh",
        "Tenant farmer",
        "Post",
        "5.1",
        1,
        "negative",
    ])

# Cluster D: near-duplicate "women quota unfair" spam from 2 authors, same day.
quota_text = (
    "The 30 percent women earmark takes seats away from deserving male "
    "farmers. This reservation is unfair and must be removed immediately."
)
for i in range(9):
    ROWS.append([
        f"SPAM-D-{i+1:02d}",
        quota_text,
        d(1),
        f"SPAM-AUTH-{(i % 2) + 1}",
        "Rajasthan",
        "Marginal farmer",
        "Email",
        "3.3",
        1,
        "negative",
    ])

# Legitimate varied negative comments (contrast, not spam).
legit_negative = [
    ("The 45-day payment timeline needs an automatic penalty for delays.",
     "Karnataka", "Smallholder farmer", "Online portal", "3.2", 2),
    ("Soil testing should be mandatory before approving any subsidy.",
     "Madhya Pradesh", "Marginal farmer", "Common Service Centre", "8.1", 3),
    ("Tenant farmers without registered leases are still excluded.",
     "Andhra Pradesh", "Tenant farmer", "Email", "2.4", 2),
    ("CSC operators charged unofficial fees during the last window.",
     "West Bengal", "Agricultural worker", "Common Service Centre", "4.2", 1),
    ("Women farmers cannot open bank accounts without a male guardian.",
     "Bihar", "Women farmer", "Public meeting", "3.2", 2),
    ("The two-hectare eligibility limit excludes active cultivators.",
     "Punjab", "Smallholder farmer", "Online portal", "2.2", 2),
    ("No escalation path exists when the grievance committee ignores complaints.",
     "Tamil Nadu", "Farmer cooperative", "Post", "5.1", 1),
    ("Direct benefit transfer failed due to name mismatch with Aadhaar.",
     "Maharashtra", "Marginal farmer", "Common Service Centre", "3.2", 1),
]
for i, (text, region, cat, channel, clause, rating) in enumerate(legit_negative):
    ROWS.append([
        f"LEGIT-NEG-{i+1:02d}",
        text,
        d(2 + i),
        f"USER-{100+i}",
        region,
        cat,
        channel,
        clause,
        rating,
        "negative",
    ])

# Positive / neutral contrast comments.
contrast = [
    ("The direct benefit transfer reached my account on time this season.",
     "Punjab", "Smallholder farmer", "Online portal", "3.2", 5, "positive"),
    ("Accepting lease agreements for tenant farmers fixes a real gap.",
     "Andhra Pradesh", "Tenant farmer", "Email", "2.4", 5, "positive"),
    ("The public dashboard will bring much-needed transparency.",
     "West Bengal", "Farmer cooperative", "Online portal", "6.2", 4, "positive"),
    ("Crop diversification support is welcome for rainfed farmers.",
     "Madhya Pradesh", "Marginal farmer", "Common Service Centre", "8.1", 4, "positive"),
    ("Social audits should happen in every district, not just ten percent.",
     "Bihar", "Farmer cooperative", "Public meeting", "6.3", 4, "neutral"),
    ("The scheme exists but implementation needs closer monitoring.",
     "Odisha", "Agricultural worker", "Post", "1.3", 3, "neutral"),
]
for i, (text, region, cat, channel, clause, rating, label) in enumerate(contrast):
    ROWS.append([
        f"CONTRAST-{i+1:02d}",
        text,
        d(5 + i),
        f"USER-{200+i}",
        region,
        cat,
        channel,
        clause,
        rating,
        label,
    ])

# --------------------------------------------------------------------------- write
OUT = os.path.join(OUT_DIR, "bot_spam_signals.csv")
with open(OUT, "w", newline="", encoding="utf-8") as fh:
    writer = csv.writer(fh)
    writer.writerow(header)
    for row in ROWS:
        writer.writerow(row)

print(f"Wrote {len(ROWS)} rows to {OUT}")
print("Spam cluster rows: 12 + 10 + 8 + 9 = 39")
print("Legitimate negative rows: 8")
print("Contrast rows: 6")
