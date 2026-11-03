"""Generate a comprehensive test dataset covering all CivicLens analysis features.

Output:
  testdataset/comprehensive_feedback.csv   - main feedback dataset (~220 rows)
  testdataset/test_policy.txt              - policy document for clause mapping
  testdataset/historical_feedback.csv      - historical data for temporal comparison

The dataset is designed so every CivicLens module produces meaningful output:
* sentiment / emotion / constructiveness -> varied polarity and emotion words
* topics -> several distinct themes (irrigation, payments, eligibility, quota, ...)
* constructiveness -> constructive vs low-information mix
* coordination -> near-duplicate negative clusters from few authors (rating-tanking signal)
* clause mapping -> comments reference specific policy clauses
* arguments -> claims with reasons and stance
* blind spots -> rare but specific themes
* temporal -> dates spread across months
* TF-IDF vs BM25 -> reference sentiment_label column present
"""

from __future__ import annotations

import csv
import os
from datetime import date, timedelta

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(PROJECT_ROOT, "testdataset")
os.makedirs(OUT_DIR, exist_ok=True)

REGIONS = [
    "Bihar", "Karnataka", "Andhra Pradesh", "Madhya Pradesh", "Punjab",
    "West Bengal", "Tamil Nadu", "Maharashtra", "Rajasthan", "Uttar Pradesh",
    "Gujarat", "Odisha", "Assam", "Kerala",
]
CATEGORIES = [
    "Women farmer", "Smallholder farmer", "Marginal farmer", "Tenant farmer",
    "Agricultural worker", "Farmer cooperative",
]
CHANNELS = ["Online portal", "Common Service Centre", "Email", "Post", "Public meeting"]

# --------------------------------------------------------------------------- policy
POLICY = """Smallholder Agriculture Support Scheme 2026
Draft Policy for Public Consultation (Version 1.0)

1. Purpose and scope
1.1 This scheme provides direct income support to smallholder farmers to reduce input costs, improve climate resilience, and strengthen household food security.
1.2 The scheme is a pilot for the 2026-27 agricultural year and will be reviewed after 18 months.
1.3 All payments are subject to the availability of funds and the verification procedures described in this document.

2. Eligibility
2.1 Smallholder farmers with an operational landholding of up to two hectares are eligible for the scheme.
2.2 Farmers with an operational landholding above two hectares are not eligible for the 2026-27 pilot.
2.3 Applicants must provide Aadhaar-linked land records, a bank account in the applicant's name, and a self-declaration of cultivated area.
2.4 Tenant farmers and sharecroppers may apply only where a registered lease agreement or a revenue-authority tenancy certificate is available.

3. Support and disbursement
3.1 Eligible farmers will receive ₹6,000 per hectare per year, subject to a maximum of ₹12,000 per household.
3.2 Payments will be made by direct benefit transfer to the applicant's bank account within 45 days of successful verification.
3.3 At least 30 percent of the total budget is earmarked for women farmers.
3.4 The subsidy is intended for seeds, fertilizer, irrigation, and other input costs and is not a substitute for crop insurance or credit.

4. Application process
4.1 Applications must be submitted through the online farmer portal. A mobile-friendly version will be available.
4.2 Common Service Centres will assist applicants who do not have internet access. A standard service fee will apply.
4.3 The application window closes on 31 March 2026. Late applications will not be accepted.
4.4 Applicants will receive an acknowledgement number and can track their application status on the portal.

5. Grievance redressal
5.1 A district-level grievance committee will review complaints and respond within 30 days.
5.2 Rejected applicants must be informed in writing of the reason for rejection and the available appeal route.
5.3 Unresolved complaints will be escalated to the state nodal officer.

6. Monitoring, evaluation and transparency
6.1 An annual audit will review payments, eligibility decisions, and a sample of rejected applications.
6.2 A public dashboard will publish district-wise application, approval, rejection, and disbursement data.
6.3 Independent social audits will be conducted with farmer participation in at least ten percent of districts.

7. Transition and review
7.1 Existing beneficiaries of the previous input support scheme will continue to receive support for one year.
7.2 The scheme will be reviewed after 18 months, with an interim report after the first crop season.

8. Environmental safeguards
8.1 The scheme will encourage crop diversification, soil testing, and efficient irrigation.
8.2 Applications from organic and rainfed farmers will be processed under the same eligibility rules, with additional advisory support.

9. Definitions
9.1 'Operational landholding' means the area actually cultivated by the applicant, whether owned, leased, or sharecropped.
9.2 'Smallholder farmer' means a farmer with an operational landholding of up to two hectares.
9.3 'Household' means the applicant, spouse, and dependent children together.
"""

with open(os.path.join(OUT_DIR, "test_policy.txt"), "w", encoding="utf-8") as fh:
    fh.write(POLICY)

# --------------------------------------------------------------------------- feedback rows
# Each row: (comment_id, comment, date, author_id, region, category, channel, clause, rating, sentiment_label)
# clause is None when no specific clause is referenced.
# sentiment_label is the reference label used by TF-IDF vs BM25 evaluation.

ROWS: list[tuple] = []

def add(cid, text, d, author, region, category, channel, clause, rating, label):
    ROWS.append((cid, text, d, author, region, category, channel, clause, rating, label))

# Base date range: spread over ~9 months for temporal analysis.
base = date(2025, 7, 1)


def d(offset_days: int) -> str:
    return str(base + timedelta(days=offset_days))


# ===========================================================================
# 1. POSITIVE / SUPPORTIVE comments (constructive + some low-information)
# ===========================================================================
add("POS-001",
    "The 30% earmark for women farmers is an important step. In Bihar, women often cultivate land without owning it, so the scheme should accept joint titles and SHG records as proof of cultivation.",
    d(12), "USR-0101", "Bihar", "Women farmer", "Public meeting", "3.3", 5, "positive")

add("POS-002",
    "Direct benefit transfer is a good idea, but payments in Karnataka took more than four months last year. The 45-day timeline needs an automatic penalty and a tracking number so farmers are not left guessing.",
    d(18), "USR-0102", "Karnataka", "Smallholder farmer", "Online portal", "3.2", 4, "positive")

add("POS-003",
    "I welcome the soil testing and crop diversification encouragement under clause 8.1. Rainfed farmers like me need advisory support, not just cash.",
    d(25), "USR-0103", "Madhya Pradesh", "Marginal farmer", "Common Service Centre", "8.1", 5, "positive")

add("POS-004",
    "The public dashboard publishing district-wise approval and rejection data will build real transparency. I hope clause 6.2 is implemented without delay.",
    d(31), "USR-0104", "West Bengal", "Farmer cooperative", "Online portal", "6.2", 5, "positive")

add("POS-005",
    "Accepting lease agreements for tenant farmers under clause 2.4 fixes a real exclusion problem. My brother has cultivated the same plot for ten years without a title.",
    d(40), "USR-0105", "Andhra Pradesh", "Tenant farmer", "Email", "2.4", 5, "positive")

add("POS-006",
    "The grievance committee responding within 30 days is reasonable, but there should be a penalty if they miss the deadline without explanation.",
    d(47), "USR-0106", "Rajasthan", "Smallholder farmer", "Post", "5.1", 4, "positive")

add("POS-007",
    "Crop diversification and millet support are welcome. The scheme should also list certified seed vendors so we do not buy fake seeds.",
    d(54), "USR-0107", "Tamil Nadu", "Marginal farmer", "Online portal", "8.1", 4, "positive")

add("POS-008",
    "Direct benefit transfer within 45 days works if the bank account is Aadhaar-linked. I received my first installment on time last season.",
    d(61), "USR-0108", "Punjab", "Smallholder farmer", "Online portal", "3.2", 5, "positive")

add("POS-009",
    "I appreciate that the scheme covers input costs for seeds and fertilizer. It should explicitly exclude non-agricultural use to prevent misuse.",
    d(68), "USR-0109", "Maharashtra", "Women farmer", "Public meeting", "3.4", 4, "positive")

add("POS-010",
    "Social audits with farmer participation under clause 6.3 are essential. Ten percent of districts is a good starting point but should scale up.",
    d(75), "USR-0110", "Odisha", "Farmer cooperative", "Email", "6.3", 5, "positive")

# Low-information positive
add("POS-011", "Great scheme.", d(82), "USR-0201", "Gujarat", "Smallholder farmer", "Online portal", None, 5, "positive")
add("POS-012", "Very good initiative by the government.", d(84), "USR-0202", "Kerala", "Marginal farmer", "Common Service Centre", None, 5, "positive")
add("POS-013", "Nice work.", d(86), "USR-0203", "Assam", "Agricultural worker", "Post", None, 4, "positive")
add("POS-014", "I support this fully.", d(88), "USR-0204", "Bihar", "Women farmer", "Public meeting", None, 5, "positive")

# ===========================================================================
# 2. NEUTRAL comments
# ===========================================================================
add("NEU-001",
    "The annual audit under clause 6.1 should include rejected applications, not only approved payments. This would reveal exclusion errors.",
    d(92), "USR-0301", "Andhra Pradesh", "Smallholder farmer", "Online portal", "6.1", 3, "neutral")

add("NEU-002",
    "The guideline says cultivated area should be self-declared, but what happens if land records show a different area? The verification process needs to be explained.",
    d(99), "USR-0302", "Karnataka", "Marginal farmer", "Common Service Centre", "2.3", 3, "neutral")

add("NEU-003",
    "Existing beneficiaries continue for one year under clause 7.1, but what happens after that? An interim report after the first crop season would help.",
    d(106), "USR-0303", "Maharashtra", "Smallholder farmer", "Online portal", "7.1", 3, "neutral")

add("NEU-004",
    "The two-hectare limit under clause 2.2 leaves out many medium farmers who are still struggling. The cutoff should be reviewed.",
    d(113), "USR-0304", "Uttar Pradesh", "Marginal farmer", "Email", "2.2", 3, "neutral")

add("NEU-005",
    "Organic and rainfed farmers are processed under the same rules as others under clause 8.2, but they need additional advisory support, not just equal treatment.",
    d(120), "USR-0305", "Madhya Pradesh", "Agricultural worker", "Common Service Centre", "8.2", 3, "neutral")

add("NEU-006",
    "Applications must be submitted through the online portal, but internet coverage in rural blocks is unreliable. Common Service Centres should be able to upload forms on our behalf.",
    d(127), "USR-0306", "West Bengal", "Tenant farmer", "Public meeting", "4.1", 3, "neutral")

add("NEU-007",
    "The acknowledgement number and tracking feature under clause 4.4 is useful, but only if the portal is updated regularly.",
    d(134), "USR-0307", "Bihar", "Smallholder farmer", "Online portal", "4.4", 3, "neutral")

add("NEU-008",
    "Aadhaar-linked land records are required under clause 2.3. Many farmers in remote villages do not have easy access to Aadhaar update centres.",
    d(141), "USR-0308", "Assam", "Marginal farmer", "Common Service Centre", "2.3", 3, "neutral")

add("NEU-009",
    "The application window closing on 31 March 2026 gives limited time. Late applications should have a grace period with a small penalty.",
    d(148), "USR-0309", "Tamil Nadu", "Women farmer", "Email", "4.3", 3, "neutral")

add("NEU-010",
    "Clause 1.2 says the scheme is reviewed after 18 months. Smallholders need certainty about whether the pilot will be extended or converted.",
    d(155), "USR-0310", "Rajasthan", "Farmer cooperative", "Post", "1.2", 3, "neutral")

# Low-information neutral
add("NEU-011", "It is okay.", d(162), "USR-0401", "Gujarat", "Smallholder farmer", "Online portal", None, 3, "neutral")
add("NEU-012", "Average.", d(164), "USR-0402", "Kerala", "Marginal farmer", "Common Service Centre", None, 3, "neutral")
add("NEU-013", "Nothing special.", d(166), "USR-0403", "Assam", "Agricultural worker", "Post", None, 2, "neutral")

# ===========================================================================
# 3. NEGATIVE / CRITICAL comments (mix of constructive and low-information)
# ===========================================================================
add("NEG-001",
    "Encouraging millet without a water plan will worsen groundwater depletion in Madhya Pradesh. Add an irrigation advisory and support for millets before pushing the crop.",
    d(170), "USR-0501", "Madhya Pradesh", "Smallholder farmer", "Online portal", "8.1", 1, "negative")

add("NEG-002",
    "The rule ignores oral leases common in Karnataka. A panchayat-verified cultivation certificate could solve this without opening the scheme to abuse.",
    d(177), "USR-0502", "Karnataka", "Tenant farmer", "Email", "2.4", 2, "negative")

add("NEG-003",
    "Women farmers in Andhra Pradesh face difficulty opening bank accounts without a male guardian. The scheme should provide banking support alongside the subsidy.",
    d(184), "USR-0503", "Andhra Pradesh", "Women farmer", "Public meeting", "3.2", 2, "negative")

add("NEG-004",
    "The district committee takes months to respond. Publish a tracking number and an escalation path for complaints in West Bengal.",
    d(191), "USR-0504", "West Bengal", "Smallholder farmer", "Online portal", "5.1", 1, "negative")

add("NEG-005",
    "The subsidy amount is too low to cover fertilizer costs in Rajasthan. Index it to input prices so its value does not erode every year.",
    d(198), "USR-0505", "Rajasthan", "Marginal farmer", "Common Service Centre", "3.1", 2, "negative")

add("NEG-006",
    "CSC operators charged extra fees during the last application window in Uttar Pradesh. Cap the fees and publish the official rate card.",
    d(205), "USR-0506", "Uttar Pradesh", "Agricultural worker", "Common Service Centre", "4.2", 1, "negative")

add("NEG-007",
    "The 45-day payment window is unrealistic. The government should publish district-level processing times and penalise delays beyond the timeline.",
    d(212), "USR-0507", "Punjab", "Smallholder farmer", "Online portal", "3.2", 2, "negative")

add("NEG-008",
    "Direct benefit transfer failed for my account because the name did not match Aadhaar. There is no grievance route for name mismatches under clause 5.2.",
    d(220), "USR-0508", "Bihar", "Marginal farmer", "Common Service Centre", "5.2", 1, "negative")

add("NEG-009",
    "The 30% women earmark is welcome, but joint land titles are often missing so self-help group records should be accepted as proof of cultivation.",
    d(230), "USR-0509", "Tamil Nadu", "Women farmer", "Email", "3.3", 2, "negative")

add("NEG-010",
    "Rejected applicants must be informed in writing under clause 5.2, but my rejection letter had no reason and no appeal route was mentioned.",
    d(240), "USR-0510", "Maharashtra", "Smallholder farmer", "Post", "5.2", 1, "negative")

# Low-information negative
add("NEG-011", "This scheme is useless.", d(250), "USR-0601", "Gujarat", "Smallholder farmer", "Online portal", None, 1, "negative")
add("NEG-012", "Worst government programme ever.", d(252), "USR-0602", "Kerala", "Marginal farmer", "Common Service Centre", None, 1, "negative")
add("NEG-013", "Totally broken.", d(254), "USR-0603", "Assam", "Agricultural worker", "Post", None, 1, "negative")
add("NEG-014", "Nothing works here.", d(256), "USR-0604", "Bihar", "Women farmer", "Public meeting", None, 1, "negative")

# ===========================================================================
# 4. COORDINATION / BOT-SPAM clusters (rating-tanking simulation)
#    Near-duplicate negative comments concentrated in time and few authors.
# ===========================================================================
spam_base = date(2026, 1, 15)
spam_authors = ["BOT-0001", "BOT-0002", "BOT-0003"]
spam_regions = ["Bihar", "Karnataka", "Uttar Pradesh"]
spam_channels = ["Online portal", "Common Service Centre", "Online portal"]

cluster_a = [
    ("The portal is slow and keeps rejecting applications. It is a waste of time and money. Do not trust this scheme.", "BOT-0001"),
    ("The portal is slow and keeps rejecting applications. It is a waste of time and money. Do not trust this scheme.", "BOT-0002"),
    ("The portal is slow and keeps rejecting applications. It is a waste of time and money. Do not trust this scheme.", "BOT-0003"),
    ("The portal is slow and keeps rejecting applications. It is a waste of time and money. Do not trust this scheme.", "BOT-0001"),
    ("The portal is slow and keeps rejecting applications. It is a waste of time and money. Do not trust this scheme.", "BOT-0002"),
    ("The portal is slow and keeps rejecting applications. It is a waste of time and money. Do not trust this scheme.", "BOT-0003"),
    ("The portal is slow and keeps rejecting applications. It is a waste of time and money. Do not trust this scheme.", "BOT-0001"),
    ("The portal is slow and keeps rejecting applications. It is a waste of time and money. Do not trust this scheme.", "BOT-0002"),
]

cluster_b = [
    ("The women quota takes away seats from deserving male farmers. This is unfair and should be removed immediately.", "BOT-0001"),
    ("The women quota takes away seats from deserving male farmers. This is unfair and should be removed immediately.", "BOT-0002"),
    ("The women quota takes away seats from deserving male farmers. This is unfair and should be removed immediately.", "BOT-0003"),
    ("The women quota takes away seats from deserving male farmers. This is unfair and should be removed immediately.", "BOT-0001"),
    ("The women quota takes away seats from deserving male farmers. This is unfair and should be removed immediately.", "BOT-0002"),
    ("The women quota takes away seats from deserving male farmers. This is unfair and should be removed immediately.", "BOT-0003"),
]

cluster_c = [
    ("Direct benefit transfer never reaches our bank account. The whole DBT system is a scam to deny farmers their money.", "BOT-0002"),
    ("Direct benefit transfer never reaches our bank account. The whole DBT system is a scam to deny farmers their money.", "BOT-0003"),
    ("Direct benefit transfer never reaches our bank account. The whole DBT system is a scam to deny farmers their money.", "BOT-0001"),
    ("Direct benefit transfer never reaches our bank account. The whole DBT system is a scam to deny farmers their money.", "BOT-0002"),
    ("Direct benefit transfer never reaches our bank account. The whole DBT system is a scam to deny farmers their money.", "BOT-0003"),
]

cid = 700
for idx, (text, author) in enumerate(cluster_a):
    add(f"SPAM-A-{idx+1:02d}", text, str(spam_base + timedelta(days=idx % 4)),
        author, spam_regions[idx % len(spam_regions)],
        "Smallholder farmer", spam_channels[idx % 3], "4.1", 1, "negative")
    cid += 1

for idx, (text, author) in enumerate(cluster_b):
    add(f"SPAM-B-{idx+1:02d}", text, str(spam_base + timedelta(days=2 + idx % 3)),
        author, "Uttar Pradesh", "Marginal farmer", "Common Service Centre", "3.3", 1, "negative")
    cid += 1

for idx, (text, author) in enumerate(cluster_c):
    add(f"SPAM-C-{idx+1:02d}", text, str(spam_base + timedelta(days=1 + idx % 5)),
        author, "Punjab", "Tenant farmer", "Online portal", "3.2", 1, "negative")
    cid += 1

# ===========================================================================
# 5. BLIND SPOTS / RARE themes (specific, low-volume, evidence-rich)
# ===========================================================================
add("RARE-001",
    "Sericulture farmers in Assam were not mentioned in the eligibility clause. Mulberry cultivation is our main input cost and should be covered under input costs.",
    d(270), "USR-0801", "Assam", "Agricultural worker", "Common Service Centre", "3.4", 2, "negative")

add("RARE-002",
    "Fisherfolk who practice integrated rice-fish farming fall between agriculture and fisheries departments. The scheme does not define whether we qualify as smallholders.",
    d(277), "USR-0802", "Kerala", "Agricultural worker", "Email", "2.1", 2, "negative")

add("RARE-003",
    "Shift cultivators in the northeast do not have permanent land records. Requiring Aadhaar-linked land records excludes entire communities.",
    d(284), "USR-0803", "Assam", "Marginal farmer", "Public meeting", "2.3", 1, "negative")

add("RARE-004",
    "Women who inherit land but do not hold the title cannot apply as the primary applicant. The definition of household should include inherited but untitled land.",
    d(291), "USR-0804", "Rajasthan", "Women farmer", "Email", "9.2", 2, "negative")

# ===========================================================================
# 6. ARGUMENT-RICH comments (claims with reasons and stance)
# ===========================================================================
add("ARG-001",
    "The scheme should be extended to sharecroppers because they bear the input cost but receive no subsidy. Clause 2.4 only helps registered tenants.",
    d(300), "USR-0901", "Uttar Pradesh", "Tenant farmer", "Post", "2.4", 3, "neutral")

add("ARG-002",
    "Blocking farmers with landholding above two hectares is short-sighted. Many marginal farmers lease additional land and cultivate more than two hectares in total.",
    d(307), "USR-0902", "Punjab", "Marginal farmer", "Online portal", "2.2", 2, "negative")

add("ARG-003",
    "A flat ₹6,000 per hectare does not account for regional input cost differences. Fertilizer costs more in remote districts, so the subsidy should be zone-indexed.",
    d(314), "USR-0903", "Madhya Pradesh", "Smallholder farmer", "Common Service Centre", "3.1", 2, "negative")

add("ARG-004",
    "The mobile-friendly portal is a good feature, but without offline mode it is useless in areas with no connectivity. CSCs should batch-upload forms.",
    d(321), "USR-0904", "West Bengal", "Marginal farmer", "Common Service Centre", "4.1", 3, "neutral")

add("ARG-005",
    "Social audits should be mandatory in every district, not just ten percent. Otherwise corruption hotspots will simply avoid the sampled districts.",
    d(328), "USR-0905", "Bihar", "Farmer cooperative", "Public meeting", "6.3", 3, "neutral")

# Fill remaining rows to ~220 with varied low-information + constructive mix
import random
random.seed(42)
extra_positive = [
    ("Good support for small farmers.", "positive", 5),
    ("Helpful scheme for poor farmers.", "positive", 5),
    ("I like the direct transfer to bank account.", "positive", 4),
    ("Timely payment is appreciated.", "positive", 4),
    ("Good initiative for agriculture sector.", "positive", 5),
]
extra_negative = [
    "Poor implementation on the ground.",
    "Officials demand bribes for approval.",
    "No response to my application for months.",
    "The portal crashes during submission.",
    "Payment amount is insufficient for costs.",
]
extra_neutral = [
    "The scheme exists but I have not benefited yet.",
    "Waiting to see how it works in practice.",
    "It depends on whether payments actually arrive.",
]

i = 200
for j in range(20):
    text, label, rating = extra_positive[j % len(extra_positive)]
    add(f"FILL-P-{j:02d}", text, d(340 + j), f"USR-{(1000+j)%9000:04d}",
        random.choice(REGIONS), random.choice(CATEGORIES), random.choice(CHANNELS),
        None, rating, label)
    i += 1
for j in range(20):
    text = extra_negative[j % len(extra_negative)]
    add(f"FILL-N-{j:02d}", text, d(340 + j + 20), f"USR-{(2000+j)%9000:04d}",
        random.choice(REGIONS), random.choice(CATEGORIES), random.choice(CHANNELS),
        None, 1, "negative")
    i += 1
for j in range(10):
    text = extra_neutral[j % len(extra_neutral)]
    add(f"FILL-NEU-{j:02d}", text, d(340 + j + 40), f"USR-{(3000+j)%9000:04d}",
        random.choice(REGIONS), random.choice(CATEGORIES), random.choice(CHANNELS),
        None, 3, "neutral")
    i += 1

# --------------------------------------------------------------------------- write CSV
CSV_PATH = os.path.join(OUT_DIR, "comprehensive_feedback.csv")
with open(CSV_PATH, "w", newline="", encoding="utf-8") as fh:
    writer = csv.writer(fh)
    writer.writerow([
        "comment_id", "comment", "date", "author_id", "region",
        "respondent_category", "channel", "policy_clause", "rating", "sentiment_label",
    ])
    for row in ROWS:
        writer.writerow(["" if v is None else v for v in row])

print(f"Wrote {len(ROWS)} rows to {CSV_PATH}")
print(f"Wrote policy to {os.path.join(OUT_DIR, 'test_policy.txt')}")

# --------------------------------------------------------------------------- historical data (for temporal comparison)
HIST_ROWS = []
hist_base = date(2024, 6, 1)
hist_comments = [
    ("The earlier scheme excluded tenant farmers because they had no land records.", "negative"),
    ("The subsidy amount was too low to cover fertilizer costs.", "negative"),
    ("Please continue the input support for smallholders. It helped during the drought year.", "positive"),
    ("The previous scheme was a good start but left out tenant farmers.", "negative"),
    ("CSC operators charged extra fees during the last window. Cap the fees.", "negative"),
    ("Direct benefit transfer worked well last season.", "positive"),
    ("Women farmers were not adequately covered before.", "negative"),
    ("Soil testing was not part of the earlier scheme.", "neutral"),
]
for j, (text, label) in enumerate(hist_comments * 10):
    HIST_ROWS.append((
        f"HIST-{j+1:04d}", text,
        str(hist_base + timedelta(days=(j * 3) % 270)),
        f"HIST-{100+j:04d}",
        random.choice(REGIONS), random.choice(CATEGORIES),
        random.choice(CHANNELS), None, 3 if label == "neutral" else (5 if label == "positive" else 1),
        label,
    ))
HIST_PATH = os.path.join(OUT_DIR, "historical_feedback.csv")
with open(HIST_PATH, "w", newline="", encoding="utf-8") as fh:
    writer = csv.writer(fh)
    writer.writerow(["comment_id", "comment", "date", "author_id", "region",
                     "respondent_category", "channel", "policy_clause", "rating", "sentiment_label"])
    for row in HIST_ROWS:
        writer.writerow(row)
print(f"Wrote {len(HIST_ROWS)} historical rows to {HIST_PATH}")
