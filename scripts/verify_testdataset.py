from utils.data_loader import load_dataframe, load_sample_policy
from utils.profiler import profile_dataframe
from analysis.pipeline import run_pipeline
import os

df = load_dataframe(open("testdataset/comprehensive_feedback.csv", "rb").read(), "comprehensive_feedback.csv")
policy = load_sample_policy()
profile = profile_dataframe(df, source_name="comprehensive_feedback.csv", policy_text=policy)

results = run_pipeline(
    df, profile.text_col or "comment", profile,
    policy_text=policy,
    config={"n_topics": 6, "max_rows": 1000, "max_argument_comments": 200,
            "coordination_threshold": 0.85, "clause_min_similarity": 0.18},
)

co = results.get("coordination")
print("COORDINATION (bot-spam detection):")
print("  clusters:", len(co.clusters))
print("  flagged:", co.summary.get("flagged_comments"), "| pct:", co.summary.get("pct_flagged"), "| elevated:", co.summary.get("elevated_clusters"))
for cl in co.clusters:
    print(f"    cluster#{cl.get('cluster_id')} size={cl.get('size')} risk={cl.get('risk_band')} sim={round(cl.get('mean_similarity') or 0,3)} authors={cl.get('unique_authors')} time_conc={round(cl.get('time_concentration') or 0,2)}")

cm = results.get("clause_mapping")
print("\nCLAUSE MAPPING:")
print("  clause summaries:", len(cm.clause_summaries))
for cs in cm.clause_summaries:
    print(f"    clause {cs.get('clause_id')} | {cs.get('title')[:45]} | comments={cs.get('comments')} opp={cs.get('opposition_pct')}%")

ar = results.get("arguments")
print("\nARGUMENTS:")
print("  claim clusters:", len(ar.claim_clusters))
for cc in ar.claim_clusters[:4]:
    print(f"    claim='{cc.get('claim')[:50]}' size={cc.get('size')} stance={cc.get('dominant_stance')}")

bl = results.get("blindspots")
print("\nBLIND SPOTS:")
print("  topics:", len(bl.topics))
for t in bl.topics[:5]:
    print(f"    {t.get('label')} | size={t.get('size')} score={round(t.get('score') or 0,2)} rarity={round(t.get('rarity') or 0,2)}")

tp = results.get("topics")
print("\nTOPICS:")
for t in tp.topic_info:
    print(f"    {t.get('label')} | size={t.get('size')} keywords={t.get('keywords')[:4]}")

c = results.get("constructiveness")
labels = c.labels
from collections import Counter
print("\nCONSTRUCTIVENESS:", dict(Counter(labels)), "| mean_score:", round(c.mean_score or 0,3))

print("\nALL MODULES PRESENT:", all(results.get(k) is not None for k in ["sentiment","emotion","constructiveness","topics","coordination","arguments","blindspots","temporal","clause_mapping"]))
