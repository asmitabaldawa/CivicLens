"""Generate deterministic demo data for CivicLens.

Run from the project root:
    python scripts/generate_sample_data.py
"""

from __future__ import annotations

import csv
import random
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SAMPLE = ROOT / "data" / "sample"
SAMPLE.mkdir(parents=True, exist_ok=True)

RNG = random.Random(20261031)

REGIONS = [
    "Punjab",
    "Haryana",
    "Uttar Pradesh",
    "Bihar",
    "Maharashtra",
    "Madhya Pradesh",
    "Rajasthan",
    "Odisha",
    "Karnataka",
    "Tamil Nadu",
    "West Bengal",
    "Gujarat",
    "Andhra Pradesh",
    "Telangana",
    "Assam",
]
CROPS = [
    "wheat",
    "rice",
    "cotton",
    "sugarcane",
    "pulses",
    "maize",
    "soybean",
    "groundnut",
    "millet",
    "vegetables",
]
CHANNELS = ["Online portal", "Common Service Centre", "Email", "Public meeting", "Post"]


def render(template: str, region: str | None = None, crop: str | None = None) -> str:
    return template.format(
        region=region or RNG.choice(REGIONS),
        crop=crop or RNG.choice(CROPS),
        amount=RNG.choice(["₹6,000", "₹12,000", "₹4,000"]),
    )


def infer_category(text: str) -> str:
    lowered = text.lower()
    if "tenant" in lowered or "sharecrop" in lowered or "lease" in lowered:
        return "Tenant farmer"
    if "women" in lowered or "woman" in lowered or "widow" in lowered:
        return "Women farmer"
    if "cooperative" in lowered or "fpo" in lowered:
        return "Farmer cooperative"
    if "researcher" in lowered or "study" in lowered:
        return "Researcher"
    if "ngo" in lowered or "civil society" in lowered or "activist" in lowered:
        return "Civil society"
    if "market" in lowered or "procurement" in lowered:
        return "Agri-business"
    if "worker" in lowered or "labour" in lowered:
        return "Agricultural worker"
    return RNG.choices(
        ["Smallholder farmer", "Marginal farmer", "Agricultural worker"],
        weights=[0.65, 0.25, 0.10],
    )[0]


# Each entry: (template, sentiment, clause)
TEMPLATE_GROUPS: list[tuple[str, list[tuple[str, str, str]]]] = [
    (
        "eligibility_negative",
        [
            ("The two-hectare cut-off excludes tenant farmers in {region} who cultivate {crop} on small plots but do not own the land. Eligibility should be based on cultivated area or a lease agreement, not ownership.", "negative", "2.2"),
            ("Farmers with 2.1 hectares in {region} are treated the same as large landowners. Raising the threshold to five hectares, or allowing a graduated benefit, would be fairer.", "negative", "2.2"),
            ("Sharecroppers in {region} cannot provide land records because the land is in the owner's name. The scheme should accept a verified tenancy certificate.", "negative", "2.2"),
            ("Women farmers in {region} often have land recorded in a male relative's name. Eligibility should recognise joint cultivation and self-help group membership.", "negative", "2.2"),
            ("The rule ignores oral leases common in {region}. A panchayat-verified cultivation certificate could solve this without opening the scheme to abuse.", "negative", "2.2"),
            ("A farmer with 2.05 hectares in {region} loses the entire benefit, not just the amount above the threshold. A taper would avoid this cliff edge.", "negative", "2.2"),
            ("Landholding is a poor proxy for income. A farmer with three hectares of dryland in {region} may be poorer than one with one hectare of irrigated land. The criteria should account for irrigation and crop type.", "negative", "2.2"),
            ("Tenant farmers in {region} pay rent in {crop} and have no patta. Excluding them undermines the scheme's stated goal of supporting the poorest cultivators.", "negative", "2.2"),
            ("The threshold should be revised after consultation with revenue officials, because land records in {region} are outdated and many smallholdings are not updated after inheritance.", "negative", "2.2"),
            ("If the aim is to target smallholders, use operational holding rather than ownership. This would include tenants and sharecroppers while keeping the benefit capped.", "negative", "2.2"),
        ],
    ),
    (
        "eligibility_positive",
        [
            ("The eligibility limit is clear and easy to understand. Smallholders with up to two hectares in {region} will finally receive direct support.", "positive", "2.1"),
            ("Targeting smallholders is the right approach because they face the highest input costs. The two-hectare limit is reasonable for a pilot.", "positive", "2.1"),
            ("I welcome the focus on marginal farmers. The scheme should be extended to tenant farmers in the next phase.", "positive", "2.1"),
            ("The provision is inclusive on paper. Please ensure awareness camps in {region} so eligible farmers actually apply.", "positive", "2.1"),
            ("Small and marginal farmers are the right priority group. The landholding criterion is a practical starting point.", "positive", "2.1"),
        ],
    ),
    (
        "land_records",
        [
            ("Aadhaar-linked land records are not updated in {region}; many farmers have older survey numbers. The portal should allow correction at the CSC instead of rejecting the application.", "negative", "2.3"),
            ("Requiring Aadhaar for every family member creates problems when names differ across documents. A self-declaration plus village-level verification would be more workable.", "negative", "2.3"),
            ("The land-record database in {region} has not been updated after inheritance. Farmers may be marked ineligible through no fault of their own.", "negative", "2.3"),
            ("The scheme should accept a certified copy of the khatauni or record-of-rights, not only Aadhaar-linked digital records.", "negative", "2.3"),
            ("Many tenant farmers in {region} have no record of rights. The government should create a simple lease registration window before the deadline.", "negative", "2.3"),
        ],
    ),
    (
        "subsidy_amount",
        [
            ("₹6,000 per hectare does not cover the rise in fertilizer and diesel prices in {region}. The amount should be indexed to input costs or reviewed every year.", "negative", "3.1"),
            ("The maximum benefit of ₹12,000 is too low for a farmer growing {crop}. Increase the per-hectare amount and remove the two-hectare cap for marginal farmers.", "negative", "3.1"),
            ("The subsidy is welcome but it arrives after the sowing season. Front-loading the payment before {crop} sowing would make it useful.", "negative", "3.1"),
            ("The amount is less than the cost of one irrigation cycle in {region}. Either increase the support or combine it with credit and insurance.", "negative", "3.1"),
            ("A flat per-hectare transfer ignores the higher costs faced by dryland farmers in {region}. A differential rate would be fairer.", "negative", "3.1"),
            ("The scheme promises ₹6,000 but the earlier scheme gave more. Farmers in {region} feel the support has been diluted.", "negative", "3.1"),
        ],
    ),
    (
        "disbursement",
        [
            ("Direct benefit transfer is a good idea, but payments in {region} took more than four months last year. The 45-day timeline needs an automatic penalty and a tracking number.", "negative", "3.2"),
            ("The bank account must be Aadhaar-seeded, and many farmers in {region} have dormant accounts. The administration should hold account-seeding camps before applications close.", "negative", "3.2"),
            ("The scheme should publish district-wise disbursement data so delays can be identified. A public dashboard would improve accountability.", "negative", "3.2"),
            ("Farmers in {region} were told the money would arrive within 45 days, but the portal still shows pending. Please fix the grievance escalation.", "negative", "3.2"),
            ("If the payment is delayed, small farmers borrow from moneylenders at high interest. The government should pay interest compensation for delays beyond 45 days.", "negative", "3.2"),
            ("The 45-day window should start from verification, not application, and the date should be visible to the farmer.", "negative", "3.2"),
        ],
    ),
    (
        "women",
        [
            ("The 30% earmark for women farmers is an important step. In {region}, women often cultivate land without owning it, so the scheme should accept joint titles and SHG records.", "positive", "3.3"),
            ("Women farmers in {region} face difficulty opening bank accounts without a male guardian. The scheme should provide banking support alongside the subsidy.", "negative", "3.3"),
            ("The earmark is welcome but it should be a minimum, not a ceiling. Women-headed households in {region} need additional support for {crop} cultivation.", "positive", "3.3"),
            ("Please include widows and women in joint families who cultivate family land. Their names are often missing from land records.", "negative", "3.3"),
            ("The 30% quota is a good start. Publish the actual share of women beneficiaries by district so the promise can be verified.", "positive", "3.3"),
        ],
    ),
    (
        "portal",
        [
            ("The portal is not usable on a basic smartphone, and network coverage in {region} is poor. A mobile-friendly form and offline CSC option are needed.", "negative", "4.1"),
            ("The application form asks for documents that are not listed anywhere. Add a clear checklist and a helpline in local languages.", "negative", "4.1"),
            ("The portal crashed during the last week in {region}. Extend the deadline and allow submissions at block offices.", "negative", "4.1"),
            ("Farmers in {region} must upload scanned documents, but many do not have a scanner. CSCs should be allowed to upload on their behalf without extra fees.", "negative", "4.1"),
            ("The online-only application excludes older farmers in {region}. Keep a paper form at the panchayat office.", "negative", "4.1"),
            ("The portal should save a draft so applicants do not lose data when the connection drops.", "negative", "4.1"),
        ],
    ),
    (
        "csc_fees",
        [
            ("Common Service Centres in {region} are charging ₹150 to fill the form, which is more than the scheme's daily benefit. CSC fees should be capped or reimbursed.", "negative", "4.2"),
            ("The CSC operator asked for extra money for speed. This creates corruption at the entry point. Publish a fixed fee and a receipt.", "negative", "4.2"),
            ("Village-level camps are better than CSCs because operators in {region} are not always available during harvest season.", "negative", "4.2"),
            ("CSC staff were not trained on the new form. Provide training and a dedicated helpline before the next application window.", "negative", "4.2"),
        ],
    ),
    (
        "deadline",
        [
            ("The 31 March deadline falls in the middle of the {crop} harvest in {region}. Extend it by at least six weeks or allow applications after harvest.", "negative", "4.3"),
            ("A single annual window is too rigid. Allow applications throughout the year with quarterly processing.", "negative", "4.3"),
            ("The deadline was announced only two weeks in advance. Farmers in {region} did not have time to collect land records.", "negative", "4.3"),
            ("If the deadline is extended, the disbursement timeline should be adjusted so farmers are not paid after the season.", "negative", "4.3"),
        ],
    ),
    (
        "awareness",
        [
            ("Many farmers in {region} have not heard about the scheme. Use panchayat announcements, local radio and farmer producer organisations.", "negative", "4.1"),
            ("Information is only in English on the portal. Publish a clear Hindi and regional-language guide.", "negative", "4.1"),
            ("Awareness camps should be held in {region} before the application window, not after it opens.", "negative", "4.1"),
            ("The scheme needs a simple one-page pamphlet explaining eligibility, documents and the deadline.", "neutral", "4.1"),
        ],
    ),
    (
        "grievance",
        [
            ("The district committee takes months to respond. Publish a tracking number and an escalation path for complaints in {region}.", "negative", "5.1"),
            ("Farmers in {region} filed complaints about rejected applications but received no written reason. The rejection should state the missing document and how to appeal.", "negative", "5.1"),
            ("Grievance officers should visit villages instead of requiring farmers to travel to the district headquarters.", "negative", "5.1"),
            ("The 30-day grievance timeline should be enforced with a public dashboard showing pending cases.", "negative", "5.1"),
        ],
    ),
    (
        "monitoring",
        [
            ("The annual audit should include a sample of rejected applications, not only approved payments. This would reveal exclusion errors.", "neutral", "6.1"),
            ("Publish the audit report and the list of beneficiaries in a searchable format. Transparency will strengthen trust.", "positive", "6.2"),
            ("The public dashboard should show district-wise applications, approvals, rejections and payments.", "neutral", "6.2"),
            ("Independent social audits with farmer participation would improve accountability.", "positive", "6.1"),
        ],
    ),
    (
        "environment",
        [
            ("The scheme should reward crop diversification and soil health, not just landholding. Link part of the subsidy to sustainable practices.", "negative", "6.1"),
            ("Encouraging {crop} without a water plan will worsen groundwater depletion in {region}. Add an irrigation advisory and support for millets.", "negative", "6.1"),
            ("Organic farmers in {region} need certification support to benefit from the scheme. Include a separate organic window.", "negative", "6.1"),
            ("The subsidy should not encourage fertilizer overuse. Couple it with soil-testing vouchers.", "negative", "6.1"),
        ],
    ),
    (
        "transition",
        [
            ("Existing beneficiaries in {region} will lose support after one year. A phased transition with clear communication is needed.", "negative", "7.1"),
            ("The 18-month review is too late. Publish an interim report after the first season so problems can be corrected.", "negative", "7.2"),
            ("Farmers who joined the previous scheme should be automatically migrated, not asked to apply again.", "negative", "7.1"),
        ],
    ),
    (
        "positive",
        [
            ("This is a welcome step for small farmers in {region}. Direct transfer reduces middlemen and leakages.", "positive", "1.1"),
            ("The scheme is well designed and the eligibility criteria are clear. Please implement it quickly.", "positive", "1.1"),
            ("Direct benefit transfer is the right model because it puts money in the farmer's account without intermediaries.", "positive", "3.2"),
            ("The focus on women farmers and tenant farmers is encouraging. This is a progressive scheme.", "positive", "3.3"),
            ("I support the scheme. The ₹6,000 support will help with seeds and fertilizer for the {crop} season.", "positive", "3.1"),
            ("Transparent digital payments and a public dashboard will build trust. Good initiative.", "positive", "6.2"),
            ("The scheme addresses a real gap in input support. It deserves adequate funding and timely implementation.", "positive", "1.1"),
            ("Smallholder support is necessary, and the two-hectare limit is a reasonable start. Expand it after evaluation.", "positive", "2.1"),
        ],
    ),
    (
        "neutral",
        [
            ("Will the subsidy be available for farmers who cultivate leased land in {region}? Please clarify the document requirement.", "neutral", "2.2"),
            ("What happens if the land records show a different area from the actual cultivated area? The guidelines should explain the verification process.", "neutral", "2.3"),
            ("Is the ₹6,000 per hectare per year or per crop season? The circular is not clear.", "neutral", "3.1"),
            ("Will the scheme be extended to farmers with more than two hectares if they belong to a disadvantaged group?", "neutral", "2.2"),
            ("How will the 30% earmark for women be monitored? Please publish the district-level data.", "neutral", "3.3"),
            ("I have reviewed the proposal and would like to know the implementation timeline.", "neutral", "1.1"),
            ("The document mentions a public dashboard. When will it be available?", "neutral", "6.2"),
        ],
    ),
    (
        "low_information_negative",
        [
            ("This scheme is terrible. Scrap it.", "negative", "1.1"),
            ("Total nonsense. Farmers will not benefit at all.", "negative", "1.1"),
            ("Another useless announcement. Nothing will change.", "negative", "1.1"),
            ("Worst policy ever. Complete waste of money.", "negative", "1.1"),
            ("The government is clueless. This is a joke.", "negative", "1.1"),
            ("Corrupt scheme. No one will get the money.", "negative", "1.1"),
            ("Farmers are being fooled again. Reject this.", "negative", "1.1"),
            ("Pathetic. Just vote-bank politics.", "negative", "1.1"),
        ],
    ),
    (
        "low_information_positive",
        [
            ("Great scheme! Best decision ever.", "positive", "1.1"),
            ("Excellent. Thank you.", "positive", "1.1"),
            ("Wonderful initiative. Full support.", "positive", "1.1"),
            ("Very good. Keep it up.", "positive", "1.1"),
        ],
    ),
]


def make_rows(target: int = 360) -> list[dict]:
    rows: list[dict] = []
    seen: set[str] = set()

    def add(text: str, sentiment: str, clause: str, date: datetime | None = None, **extra) -> None:
        text = " ".join(text.split())
        key = text.lower()
        if key in seen:
            return
        seen.add(key)
        category = extra.pop("category", None) or infer_category(text)
        region = extra.pop("region", None) or RNG.choice(REGIONS)
        channel = extra.pop("channel", None) or RNG.choices(CHANNELS, weights=[0.34, 0.24, 0.10, 0.22, 0.10])[0]
        rating = extra.pop("rating", None)
        if rating is None:
            rating = RNG.choice([4, 5]) if sentiment == "positive" else (RNG.choice([1, 2]) if sentiment == "negative" else 3)
        if date is None:
            if sentiment == "negative":
                day = int(RNG.triangular(0, 75, 55))
            elif sentiment == "positive":
                day = int(RNG.triangular(0, 75, 25))
            else:
                day = RNG.randint(0, 75)
            date = datetime(2026, 1, 5) + timedelta(
                days=day,
                hours=RNG.randint(8, 20),
                minutes=RNG.randint(0, 59),
                seconds=RNG.randint(0, 59),
            )
        rows.append(
            {
                "comment": text,
                "date": date.strftime("%Y-%m-%d %H:%M:%S"),
                "author_id": extra.pop("author_id", f"USR-{RNG.randint(1, 950):04d}"),
                "region": region,
                "respondent_category": category,
                "channel": channel,
                "policy_clause": clause,
                "rating": rating,
                "sentiment_label": sentiment,
            }
        )

    # Base templates, repeated with different regions/crops where placeholders exist.
    for group_name, templates in TEMPLATE_GROUPS:
        for template, sentiment, clause in templates:
            copies = 4 if "{region}" in template or "{crop}" in template else 1
            if group_name.startswith("low_information") or group_name in {"neutral", "positive"}:
                copies = 2 if copies > 1 else 1
            for _ in range(copies):
                region = RNG.choice(REGIONS)
                crop = RNG.choice(CROPS)
                add(render(template, region, crop), sentiment, clause, region=region)

    target_counts = {
        "negative": int(target * 0.40),
        "positive": int(target * 0.38),
    }
    target_counts["neutral"] = target - target_counts["negative"] - target_counts["positive"]

    # Trim the template-heavy negative side, then fill the positive/neutral
    # side with combined sentences to produce a realistic class balance.
    by_sentiment: dict[str, list[dict]] = {label: [] for label in target_counts}
    for row in rows:
        by_sentiment.setdefault(row["sentiment_label"], []).append(row)
    balanced: list[dict] = []
    for label, desired in target_counts.items():
        subset = by_sentiment.get(label, [])
        if len(subset) > desired:
            subset = RNG.sample(subset, desired)
        balanced.extend(subset)
    rows[:] = balanced

    groups = [group for group in TEMPLATE_GROUPS if group[0] not in {"low_information_negative", "low_information_positive"}]
    attempts = 0
    while len(rows) < target and attempts < 12000:
        attempts += 1
        current = {label: sum(1 for row in rows if row["sentiment_label"] == label) for label in target_counts}
        deficits = {label: target_counts[label] - current[label] for label in target_counts}
        sentiment = max(deficits, key=deficits.get)
        if deficits[sentiment] <= 0:
            break
        candidates = [
            item
            for group_name, templates in groups
            for item in templates
            if item[1] == sentiment
        ]
        if not candidates:
            break
        first, _, clause = RNG.choice(candidates)
        second, _, _ = RNG.choice(candidates)
        if second == first:
            continue
        region = RNG.choice(REGIONS)
        crop = RNG.choice(CROPS)
        first_text = render(first, region, crop).rstrip()
        second_text = render(second, region, crop).rstrip()
        if first_text.lower() == second_text.lower():
            continue
        before = len(rows)
        add(first_text + " " + second_text, sentiment, clause, region=region)
        if len(rows) == before:
            continue

    return rows


def add_coordination_clusters(rows: list[dict]) -> None:
    clusters = [
        {
            "region": "Uttar Pradesh",
            "clause": "2.2",
            "category": "Tenant farmer",
            "texts": [
                "This policy will destroy small farmers. Reject it now.",
                "This policy will destroy small farmers, reject it now.",
                "This policy will destroy small farmers - reject it now!",
                "This policy will destroy small farmers. Reject it now please.",
                "This policy will destroy small farmers. Reject it immediately.",
                "This policy will destroy small farmers. Reject it now.",
            ],
            "date": datetime(2026, 2, 18, 10, 5),
        },
        {
            "region": "Haryana",
            "clause": "3.1",
            "category": "Smallholder farmer",
            "texts": [
                "Double the subsidy to 12000 or farmers will protest.",
                "Double the subsidy to 12,000 or farmers will protest.",
                "Double subsidy to ₹12,000 or farmers will protest.",
                "Double the subsidy to 12000 or farmers will protest!",
                "Double the subsidy to 12000 or farmers will protest now.",
            ],
            "date": datetime(2026, 2, 19, 16, 20),
        },
        {
            "region": "Bihar",
            "clause": "2.2",
            "category": "Tenant farmer",
            "texts": [
                "The two hectare limit is a conspiracy against tenant farmers.",
                "The two-hectare limit is a conspiracy against tenant farmers.",
                "Two hectare limit is a conspiracy against tenant farmers.",
                "The 2 hectare limit is a conspiracy against tenant farmers.",
                "The two hectare limit is a conspiracy against tenant farmers!",
            ],
            "date": datetime(2026, 2, 21, 11, 0),
        },
        {
            "region": "Odisha",
            "clause": "4.1",
            "category": "Smallholder farmer",
            "texts": [
                "Scrap the online portal. It is a scam.",
                "Scrap the online portal; it is a scam.",
                "Scrap the online portal. It is a total scam.",
                "Scrap the online portal. It is a scam!",
                "Scrap the online portal because it is a scam.",
            ],
            "date": datetime(2026, 3, 2, 9, 30),
        },
        {
            "region": "Rajasthan",
            "clause": "3.3",
            "category": "Women farmer",
            "texts": [
                "Women farmers demand immediate implementation of the 30 percent quota.",
                "Women farmers demand immediate implementation of the 30% quota.",
                "Women farmers demand immediate implementation of 30 percent quota.",
                "Women farmers demand immediate implementation of the 30 percent quota!",
                "Women farmers demand immediate implementation of the thirty percent quota.",
            ],
            "date": datetime(2026, 3, 8, 14, 10),
        },
        {
            "region": "Madhya Pradesh",
            "clause": "2.2",
            "category": "Farmer cooperative",
            "texts": [
                "No farmer should be excluded. Repeal the eligibility clause.",
                "No farmer should be excluded - repeal the eligibility clause.",
                "No farmer should be excluded. Repeal the eligibility clause!",
                "No farmer should be excluded; repeal the eligibility clause.",
                "No farmer should be excluded. Repeal this eligibility clause.",
            ],
            "date": datetime(2026, 3, 14, 12, 45),
        },
    ]
    authors = ["USR-9001", "USR-9002", "USR-9003"]
    for cluster_index, cluster in enumerate(clusters):
        for idx, text in enumerate(cluster["texts"]):
            date = cluster["date"] + timedelta(minutes=idx * 7 + RNG.randint(0, 4), seconds=RNG.randint(0, 59))
            rows.append(
                {
                    "comment": text,
                    "date": date.strftime("%Y-%m-%d %H:%M:%S"),
                    "author_id": authors[(idx + cluster_index) % len(authors)],
                    "region": cluster["region"],
                    "respondent_category": cluster["category"],
                    "channel": "Online portal",
                    "policy_clause": cluster["clause"],
                    "rating": 1,
                    "sentiment_label": "negative",
                }
            )


def write_feedback() -> None:
    rows = make_rows(target=360)
    add_coordination_clusters(rows)
    # Shuffle only the normal rows; keep clusters intact in time but mixed in file.
    normal = [row for row in rows if not row["author_id"].startswith("USR-9")]
    clustered = [row for row in rows if row["author_id"].startswith("USR-9")]
    RNG.shuffle(normal)
    rows = normal + clustered
    for idx, row in enumerate(rows, start=1):
        row["comment_id"] = f"CM-{idx:04d}"
    columns = [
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
    path = SAMPLE / "civic_feedback.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} rows to {path}")


def write_historical() -> None:
    historical_templates = [
        ("The earlier scheme excluded tenant farmers in {region} because they had no land records. The new scheme should accept lease agreements.", "negative"),
        ("Payments under the 2024 scheme were delayed by several months in {region}. Please publish a disbursement calendar this time.", "negative"),
        ("The old portal was difficult to use on a mobile phone. The new portal should work offline and at CSCs.", "negative"),
        ("Small farmers in {region} found the application process too complicated. A one-page form would help.", "negative"),
        ("The subsidy amount was too low to cover fertilizer costs in {region}. Index it to input prices.", "negative"),
        ("Women farmers in {region} were not aware of the previous scheme. Run awareness camps before the deadline.", "negative"),
        ("Direct transfer reduced leakage in {region}. The new scheme should keep the same payment model.", "positive"),
        ("The previous scheme was a good start, but the two-hectare limit left out many tenant farmers.", "negative"),
        ("Please continue the input support for smallholders in {region}. It helped during the drought year.", "positive"),
        ("The grievance committee did not respond to complaints in {region} for months. Fix the escalation process.", "negative"),
        ("CSC operators charged extra fees during the last application window in {region}. Cap the fees.", "negative"),
        ("The old scheme needed better public data on approvals and rejections. A dashboard would help.", "neutral"),
    ]
    rows: list[dict] = []
    seen: set[str] = set()
    for idx in range(1, 161):
        template, sentiment = RNG.choice(historical_templates)
        region = RNG.choice(REGIONS)
        crop = RNG.choice(CROPS)
        text = render(template, region, crop)
        if text in seen:
            continue
        seen.add(text)
        day = RNG.randint(0, 120)
        date = datetime(2024, 6, 1) + timedelta(days=day, hours=RNG.randint(8, 20), minutes=RNG.randint(0, 59))
        rows.append(
            {
                "comment_id": f"HIST-{idx:04d}",
                "comment": text,
                "date": date.strftime("%Y-%m-%d %H:%M:%S"),
                "author_id": f"HIST-{RNG.randint(1, 400):04d}",
                "region": region,
                "respondent_category": infer_category(text),
                "channel": RNG.choice(CHANNELS),
                "sentiment_label": sentiment,
            }
        )
    path = SAMPLE / "historical_feedback.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} rows to {path}")


def write_policy() -> None:
    policy = """Smallholder Agriculture Support Scheme 2026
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
9.3 'Household' means the applicant, spouse, and dependent children living together.
"""
    path = SAMPLE / "civic_policy.txt"
    path.write_text(policy, encoding="utf-8")
    print(f"Wrote policy to {path}")


CONSTRUCTIVE_SEED = [
    # Negative but constructive
    ("The eligibility threshold excludes tenant farmers because they cannot provide ownership documents. Accepting a verified lease agreement would fix this.", "constructive"),
    ("I support the scheme, but the 45-day payment window is unrealistic. The government should publish district-level processing times and penalise delays.", "constructive"),
    ("The portal needs an offline mode since internet coverage in rural blocks is unreliable; CSCs could upload forms on the farmer's behalf.", "constructive"),
    ("Although the subsidy helps, it should be indexed to fertilizer prices so its value does not erode every year.", "constructive"),
    ("The women's quota is welcome; however, joint land titles are often missing, so self-help group records should be accepted.", "constructive"),
    ("The two-hectare cut-off creates a cliff edge. A graduated benefit that tapers after two hectares would be fairer and cheaper than excluding everyone above the line.", "constructive"),
    ("Requiring Aadhaar for every family member is impractical when names differ across land records. A village-level verification certificate would reduce wrongful rejections.", "constructive"),
    ("Payments arrived four months late last season, which forced farmers to borrow at high interest. The scheme should pay compensation when the 45-day deadline is missed.", "constructive"),
    ("The subsidy amount should be reviewed annually because diesel and fertilizer prices have risen sharply since the budget was announced.", "constructive"),
    ("The online form asks for documents that are not listed in the guidelines. Add a one-page checklist and a helpline in local languages.", "constructive"),
    ("CSC operators are charging ₹150 for form filling, which is more than the daily wage for many labourers. Cap the fee and issue a receipt.", "constructive"),
    ("A single annual application window does not fit crop cycles. Allow rolling applications with quarterly verification.", "constructive"),
    ("The public dashboard should include rejected applications, not only approved payments, so exclusion errors can be audited.", "constructive"),
    ("Grievance committees need a tracking number and a published escalation path; otherwise farmers cannot tell whether their complaint was received.", "constructive"),
    ("The scheme should reward crop diversification and soil testing, not just landholding, to avoid encouraging monoculture.", "constructive"),
    ("Encouraging cotton without an irrigation plan will worsen groundwater depletion. Pair the subsidy with an irrigation advisory and support for millets.", "constructive"),
    ("Existing beneficiaries should be migrated automatically to the new scheme instead of being asked to apply again.", "constructive"),
    ("A phased transition of one year is too short for farmers who depend on the previous scheme. Extend it to two seasons and publish an interim review.", "constructive"),
    ("The 30 percent earmark is a good start, but the scheme should publish the actual share of women beneficiaries by district.", "constructive"),
    ("Land records in many districts are outdated after inheritance. A correction window should open before applications are rejected.", "constructive"),
    ("If the payment is delayed, small farmers borrow from moneylenders. The government should pay interest compensation beyond the 45-day window.", "constructive"),
    ("The application should save a draft so farmers do not lose data when the mobile connection drops.", "constructive"),
    ("Awareness camps should be held before the window opens, using local radio, panchayats, and farmer producer organisations.", "constructive"),
    ("The scheme would be stronger if it combined direct support with crop insurance and access to affordable credit.", "constructive"),
    ("The two-hectare limit should be based on operational holding rather than ownership, which would include tenants without opening the scheme to large landowners.", "constructive"),
    ("Many farmers have older survey numbers than the digital land record. The portal should allow correction at the CSC rather than rejecting the application.", "constructive"),
    ("The 45-day clock should start from verification, not application, and the expected payment date should be visible to the farmer.", "constructive"),
    ("The audit should sample rejected applications as well as approved payments, because exclusion errors are currently invisible.", "constructive"),
    ("The scheme should accept joint titles and self-help group records for women farmers who cultivate family land without owning it.", "constructive"),
    ("Although targeting is necessary, using landholding alone ignores irrigation and soil quality. A composite score would better identify poor households.", "constructive"),
    ("The government should publish a simple table showing how the subsidy amount was calculated and when it will be revised.", "constructive"),
    ("Farmers in remote blocks need paper forms at the panchayat office because the portal is not usable on basic phones.", "constructive"),
    ("The scheme is a positive step, but the payment should be front-loaded before sowing so farmers can buy seeds and fertilizer.", "constructive"),
    ("I welcome the focus on smallholders. Please add a clear appeal process for applicants rejected because of a land-record mismatch.", "constructive"),
    ("The draft should clarify whether the ₹6,000 is per year or per crop season; ambiguity will cause disputes at the verification stage.", "constructive"),
    ("A public dashboard is welcome, but it should be updated monthly and include district-level rejection rates.", "constructive"),
    ("The scheme should provide a transition period for farmers above the threshold who are already receiving support under the old scheme.", "constructive"),
    ("Training for CSC staff is needed before the application window; last year many operators did not understand the document requirements.", "constructive"),
    ("The review after 18 months is too late to fix implementation problems. Publish an interim report after the first season.", "constructive"),
    ("Please include a grievance option by phone and SMS for farmers who cannot use the online portal.", "constructive"),
    # Positive but constructive
    ("The direct transfer model is effective because it reduces middlemen and leakage. Keep it, and publish payment timelines.", "constructive"),
    ("This is a well-designed scheme. Adding an annual review of input prices would make it even more responsive.", "constructive"),
    # Low-information / destructive
    ("This scheme is terrible. Scrap it.", "low-information"),
    ("Total nonsense. Farmers will not benefit at all.", "low-information"),
    ("Another useless announcement. Nothing will change.", "low-information"),
    ("Worst policy ever. Complete waste of money.", "low-information"),
    ("The government is clueless. This is a joke.", "low-information"),
    ("Corrupt scheme. No one will get the money.", "low-information"),
    ("Farmers are being fooled again. Reject this.", "low-information"),
    ("Pathetic. Just vote-bank politics.", "low-information"),
    ("Garbage policy from incompetent officials.", "low-information"),
    ("What a scam. Absolutely shameless.", "low-information"),
    ("Great scheme! Best decision ever.", "low-information"),
    ("Excellent. Thank you.", "low-information"),
    ("Wonderful initiative. Full support.", "low-information"),
    ("Very good. Keep it up.", "low-information"),
    ("I don't like it because it is bad.", "low-information"),
    ("The government should do something about this.", "low-information"),
    ("Farmers are angry.", "low-information"),
    ("This is not fair.", "low-information"),
    ("Nobody asked us. Do whatever you want.", "low-information"),
    ("Bad for farmers.", "low-information"),
    ("No benefits for anyone.", "low-information"),
    ("Total waste.", "low-information"),
    ("Just another empty promise.", "low-information"),
    ("This will fail like everything else.", "low-information"),
    ("Shameful decision.", "low-information"),
    ("Farmers will suffer.", "low-information"),
    ("Not acceptable at all.", "low-information"),
    ("Useless. Remove it.", "low-information"),
    ("The policy is bad and the minister should resign.", "low-information"),
    ("No one understands this scheme.", "low-information"),
    ("It is a joke, honestly.", "low-information"),
    ("I hate this policy.", "low-information"),
    ("Pure politics. Nothing else.", "low-information"),
    ("Waste of public money.", "low-information"),
    ("Terrible. Just terrible.", "low-information"),
    ("Everything is wrong.", "low-information"),
    ("This is the worst government ever.", "low-information"),
    ("Fully support. No changes needed.", "low-information"),
    ("Perfect scheme, no problems.", "low-information"),
    ("Very nice. Good work.", "low-information"),
]


def write_constructiveness_seed() -> None:
    path = SAMPLE / "constructiveness_seed.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["text", "label"])
        writer.writeheader()
        for text, label in CONSTRUCTIVE_SEED:
            writer.writerow({"text": text, "label": label})
    print(f"Wrote {len(CONSTRUCTIVE_SEED)} seed rows to {path}")


if __name__ == "__main__":
    write_feedback()
    write_historical()
    write_policy()
    write_constructiveness_seed()
