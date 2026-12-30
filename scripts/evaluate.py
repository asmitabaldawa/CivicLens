from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.clause_mapping import extract_clauses, map_comments_to_clauses, normalize_clause_id
from analysis.sentiment import SENTIMENT_LABELS, build_sentiment_analyzer, out_of_sample_predictions
from utils.profiler import normalize_sentiment_labels

_TEXT_CANDIDATES = ("text", "comment", "feedback", "response", "submission")
_SENTIMENT_CANDIDATES = ("sentiment_label", "sentiment", "sentiment_target")
_CLAUSE_CANDIDATES = ("policy_clause", "clause_id", "clause", "section")
_TRANSFORMER_BACKENDS = {"roberta", "distilroberta", "distilbert"}
_SENTIMENT_BACKENDS = ("tfidf", "bm25", "roberta", "distilroberta", "distilbert")
_CLAUSE_METHODS = ("tfidf", "bm25", "semantic")


def _pick_column(columns, requested, candidates, kind, required=False):
    if requested:
        if requested not in columns:
            raise ValueError(f"{kind} column {requested!r} was not found in the CSV.")
        return requested
    lowered = {str(column).strip().lower(): column for column in columns}
    for candidate in candidates:
        if candidate in lowered:
            return lowered[candidate]
    for candidate in candidates:
        for key, original in lowered.items():
            if candidate in key:
                return original
    if required:
        raise ValueError(
            f"No {kind} column found. Pass --{kind}-column or include one of: {', '.join(candidates)}."
        )
    return None


def _evaluate_sentiment(frame, text_col, sentiment_col, backend):
    labels = normalize_sentiment_labels(frame[sentiment_col])
    texts = frame[text_col].astype(str).str.strip()
    mask = labels.notna() & texts.ne("")
    text_values = texts[mask].tolist()
    true_labels = labels[mask].astype(str).tolist()
    if not true_labels:
        return {
            "available": False,
            "reason": f"No valid sentiment labels were found in {sentiment_col!r}.",
        }
    if backend in _TRANSFORMER_BACKENDS:
        try:
            analyzer, _ = build_sentiment_analyzer(backend)
            predicted = analyzer.predict(text_values).labels
        except Exception as exc:
            return {"available": False, "backend": backend, "reason": str(exc)}
        method = "pretrained model predictions"
    else:
        predictions = out_of_sample_predictions(text_values, true_labels, method=backend)
        if predictions is None:
            return {
                "available": False,
                "backend": backend,
                "reason": "Cross-validation needs at least two sentiment classes with at least two examples each.",
            }
        predicted, folds = predictions
        method = f"{folds}-fold cross-validation"
    return {
        "available": True,
        "backend": backend,
        "method": method,
        "n": len(true_labels),
        "accuracy": round(float(accuracy_score(true_labels, predicted)), 4),
        "macro_f1": round(
            float(
                f1_score(
                    true_labels,
                    predicted,
                    labels=list(SENTIMENT_LABELS),
                    average="macro",
                    zero_division=0,
                )
            ),
            4,
        ),
        "label_counts": {label: true_labels.count(label) for label in SENTIMENT_LABELS},
    }


def _evaluate_clause_matching(frame, text_col, clause_col, policy_path, method, min_similarity):
    if not policy_path:
        return {"available": False, "reason": "Pass --policy with the policy document to evaluate clause matching."}
    policy_file = Path(policy_path)
    if not policy_file.exists():
        return {"available": False, "reason": f"Policy file not found: {policy_file}"}
    clauses = extract_clauses(policy_file.read_text(encoding="utf-8"))
    if not clauses:
        return {"available": False, "reason": "No clauses could be extracted from the policy document."}
    known_ids = {normalize_clause_id(clause["clause_id"]) for clause in clauses}
    texts = frame[text_col].astype(str).str.strip()
    references = frame[clause_col].map(normalize_clause_id)
    mask = texts.ne("") & references.ne("")
    if not mask.any():
        return {"available": False, "reason": f"No clause labels were found in {clause_col!r}."}
    mapping = map_comments_to_clauses(
        texts[mask].tolist(),
        clauses,
        method=method,
        min_similarity=min_similarity,
    )
    predicted = [normalize_clause_id(value) for value in mapping.assignments]
    reference_values = references[mask].tolist()
    pairs = [(pred, ref) for pred, ref in zip(predicted, reference_values, strict=False) if ref in known_ids]
    excluded = len(reference_values) - len(pairs)
    if not pairs:
        return {
            "available": False,
            "method": mapping.method.upper(),
            "reason": "No clause labels matched the clause IDs extracted from the policy document.",
            "n_excluded_unknown_labels": excluded,
        }
    correct = sum(pred == ref for pred, ref in pairs)
    return {
        "available": True,
        "method": mapping.method.upper(),
        "n": len(pairs),
        "accuracy": round(correct / len(pairs), 4),
        "pct": round(correct / len(pairs) * 100, 1),
        "n_excluded_unknown_labels": excluded,
        "warnings": mapping.warnings,
    }


def evaluate_csv(
    data_path,
    *,
    text_column=None,
    sentiment_column=None,
    clause_column=None,
    policy_path=None,
    sentiment_backend="tfidf",
    clause_method="tfidf",
    min_similarity=0.18,
):
    frame = pd.read_csv(data_path, dtype=str, keep_default_na=False)
    columns = list(frame.columns)
    if not columns:
        raise ValueError("The CSV file has no columns.")
    text_col = _pick_column(columns, text_column, _TEXT_CANDIDATES, "text", required=True)
    resolved_sentiment = _pick_column(columns, sentiment_column, _SENTIMENT_CANDIDATES, "sentiment")
    resolved_clause = _pick_column(columns, clause_column, _CLAUSE_CANDIDATES, "clause")
    if resolved_sentiment is None and resolved_clause is None:
        raise ValueError(
            "No human-labelled columns found. Include a sentiment label column and/or a clause label column."
        )
    if resolved_sentiment is not None:
        sentiment = _evaluate_sentiment(frame, text_col, resolved_sentiment, sentiment_backend)
    else:
        sentiment = {"available": False, "reason": "No sentiment label column found in the CSV."}
    if resolved_clause is not None:
        clause_matching = _evaluate_clause_matching(
            frame,
            text_col,
            resolved_clause,
            policy_path,
            clause_method,
            min_similarity,
        )
    else:
        clause_matching = {"available": False, "reason": "No clause label column found in the CSV."}
    return {
        "data": str(data_path),
        "n_rows": int(len(frame)),
        "columns": {
            "text": text_col,
            "sentiment": resolved_sentiment,
            "clause": resolved_clause,
        },
        "sentiment": sentiment,
        "clause_matching": clause_matching,
        "notes": [
            "Metrics are computed only against labels supplied in the CSV.",
            "Do not treat synthetic demo data or model-generated labels as human validation.",
            "A missing or insufficient label column is reported as unavailable rather than filled with weak labels.",
        ],
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate CivicLens against a human-labelled CSV.")
    parser.add_argument("--data", required=True, help="Path to the human-labelled CSV file.")
    parser.add_argument("--policy", default=None, help="Path to the policy document for clause matching.")
    parser.add_argument("--text-column", default=None)
    parser.add_argument("--sentiment-column", default=None)
    parser.add_argument("--clause-column", default=None)
    parser.add_argument("--sentiment-backend", choices=_SENTIMENT_BACKENDS, default="tfidf")
    parser.add_argument("--clause-method", choices=_CLAUSE_METHODS, default="tfidf")
    parser.add_argument("--min-similarity", type=float, default=0.18)
    parser.add_argument("--output", default=None, help="Optional path to write the JSON report.")
    args = parser.parse_args(argv)
    try:
        report = evaluate_csv(
            args.data,
            text_column=args.text_column,
            sentiment_column=args.sentiment_column,
            clause_column=args.clause_column,
            policy_path=args.policy,
            sentiment_backend=args.sentiment_backend,
            clause_method=args.clause_method,
            min_similarity=args.min_similarity,
        )
    except Exception as exc:
        print(f"Evaluation failed: {exc}", file=sys.stderr)
        return 2
    payload = json.dumps(report, indent=2, ensure_ascii=False)
    print(payload)
    if args.output:
        Path(args.output).write_text(payload + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
