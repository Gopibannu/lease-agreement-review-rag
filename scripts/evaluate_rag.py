import io
import json
import math
import os
import statistics
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from app import app, extract_text_from_file
from engine.analyzer import HASH_MEMORY_CACHE, analyze_lease_agreement
from engine.rag import RAGStore


RETRIEVAL_BENCHMARK = [
    {
        "query": "Tenant agrees to pay a security deposit equal to 3.5 months' rent prior to occupancy.",
        "expected_rule_ids": ["rule_deposit_range"],
    },
    {
        "query": "Either party may terminate by delivering 15 days written notice prior to expiration.",
        "expected_rule_ids": ["rule_notice_period"],
    },
    {
        "query": "Landlord shall maintain structural integrity, roof, plumbing, electrical, and HVAC systems.",
        "expected_rule_ids": ["rule_maintenance_responsibility"],
    },
    {
        "query": "Landlord shall refund the security deposit within 30 calendar days after surrender.",
        "expected_rule_ids": ["rule_deposit_return_timeline"],
    },
    {
        "query": "This lease shall automatically renew for an additional 12 months without notice.",
        "expected_rule_ids": ["rule_forbidden_auto_renewal"],
    },
    {
        "query": "Tenant waives any right to withhold rent for uninhabitable conditions.",
        "expected_rule_ids": ["rule_forbidden_waiver_withhold_rent"],
    },
    {
        "query": "Landlord reserves the right to unilaterally increase monthly rent mid-term.",
        "expected_rule_ids": ["rule_forbidden_unilateral_rent_increase"],
    },
    {
        "query": "Landlord may enter the dwelling unit at any time without 24 hours prior written notice.",
        "expected_rule_ids": ["rule_forbidden_entry_without_notice"],
    },
]


def _ndcg_at_k(retrieved_ids: list, expected_ids: list, k: int) -> float:
    dcg = 0.0
    for idx, rid in enumerate(retrieved_ids[:k], start=1):
        if rid in expected_ids:
            dcg += 1.0 / math.log2(idx + 1)
    ideal_hits = min(len(expected_ids), k)
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0


def evaluate_retrieval(k: int = 3) -> dict:
    """Measure Hit@K, MRR, Precision@K, Recall@K, and NDCG@K across all 8 rules."""
    rag = RAGStore()
    hits, mrrs, precisions, recalls, ndcgs, latencies = [], [], [], [], [], []

    for case in RETRIEVAL_BENCHMARK:
        t0 = time.perf_counter()
        results = rag.search_relevant_rules(case["query"], top_k=k)
        latencies.append((time.perf_counter() - t0) * 1000)

        ids = [r["id"] for r in results]
        expected = case["expected_rule_ids"]
        rel_in_top_k = [rid for rid in ids if rid in expected]

        hits.append(1.0 if rel_in_top_k else 0.0)
        precisions.append(len(rel_in_top_k) / max(1, len(ids)))
        recalls.append(len(set(rel_in_top_k)) / len(expected))
        ndcgs.append(_ndcg_at_k(ids, expected, k))

        rr = 0.0
        for rank, rid in enumerate(ids, start=1):
            if rid in expected:
                rr = 1.0 / rank
                break
        mrrs.append(rr)

    return {
        "queries": len(RETRIEVAL_BENCHMARK),
        f"hit_rate_at_{k}": round(statistics.mean(hits), 4),
        "mrr": round(statistics.mean(mrrs), 4),
        f"precision_at_{k}": round(statistics.mean(precisions), 4),
        f"recall_at_{k}": round(statistics.mean(recalls), 4),
        f"ndcg_at_{k}": round(statistics.mean(ndcgs), 4),
        "retrieval_latency_p50_ms": round(statistics.median(latencies), 3),
    }


def evaluate_classification_and_caching() -> dict:
    """Measure binary Precision/Recall/F1, Quote Verification rate, and Cold vs Warm SHA-256 cache latency."""
    HASH_MEMORY_CACHE.clear()
    leases_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'data', 'leases'))
    cases = [
        ("lease_01_clean.txt", "CLEAN"),
        ("lease_02_clean.txt", "CLEAN"),
        ("lease_03_deviation_deposit.txt", "FLAGGED FOR HUMAN REVIEW"),
        ("lease_04_deviation_notice.txt", "FLAGGED FOR HUMAN REVIEW"),
        ("lease_05_missing_maintenance.txt", "FLAGGED FOR HUMAN REVIEW"),
        ("lease_06_missing_deposit_return.txt", "FLAGGED FOR HUMAN REVIEW"),
        ("lease_07_forbidden_autorenew.txt", "FLAGGED FOR HUMAN REVIEW"),
        ("lease_08_internal_contradiction.txt", "FLAGGED FOR HUMAN REVIEW"),
    ]

    tp = fp = tn = fn = 0
    cold_ms, warm_ms = [], []
    total_quotes = 0
    verified_quotes = 0
    engines = set()

    for filename, expected in cases:
        with open(os.path.join(leases_dir, filename), "r", encoding="utf-8") as f:
            text = f.read()

        t0 = time.perf_counter()
        res_cold = analyze_lease_agreement(text)
        cold_ms.append((time.perf_counter() - t0) * 1000)
        engines.add(res_cold.get("engine_used", "unknown"))

        t1 = time.perf_counter()
        _ = analyze_lease_agreement(text)
        warm_ms.append((time.perf_counter() - t1) * 1000)

        pred_flagged = (res_cold.get("status") == "FLAGGED FOR HUMAN REVIEW")
        exp_flagged = (expected == "FLAGGED FOR HUMAN REVIEW")

        if pred_flagged and exp_flagged:
            tp += 1
        elif pred_flagged and not exp_flagged:
            fp += 1
        elif not pred_flagged and not exp_flagged:
            tn += 1
        else:
            fn += 1

        findings = res_cold.get("findings", {})
        for key in ("matches", "deviations", "forbidden_terms"):
            for item in findings.get(key, []):
                q = item.get("clause_quote", "")
                if q:
                    total_quotes += 1
                    if q.lower() in text.lower() or q[:25].lower() in " ".join(text.lower().split()):
                        verified_quotes += 1

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    cold_p50 = statistics.median(cold_ms)
    warm_p50 = statistics.median(warm_ms)

    return {
        "total_leases": len(cases),
        "engines_used": sorted(engines),
        "accuracy": round((tp + tn) / len(cases), 4),
        "flagged_precision": round(precision, 4),
        "flagged_recall": round(recall, 4),
        "flagged_f1": round(f1, 4),
        "quote_grounding_rate": round(verified_quotes / total_quotes, 4) if total_quotes else 1.0,
        "total_verified_quotes": verified_quotes,
        "cold_latency_p50_ms": round(cold_p50, 2),
        "cold_latency_p95_ms": round(max(cold_ms), 2),
        "warm_cache_latency_p50_ms": round(warm_p50, 4),
        "cache_speedup_factor": round(cold_p50 / warm_p50, 1) if warm_p50 > 0 else None,
    }


def evaluate_multiformat_parsing() -> dict:
    """Verify multi-format document extraction across .txt, .md, .docx, and .pdf."""
    data_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'data'))
    files = ["sample_lease_test.txt", "sample_lease_test.md", "sample_lease_test.docx", "sample_lease_test.pdf"]
    parsed = 0
    char_counts = {}

    class _DummyStorage:
        def __init__(self, name, raw_bytes):
            self.filename = name
            self._raw = raw_bytes

        def read(self):
            return self._raw

    for fname in files:
        fpath = os.path.join(data_dir, fname)
        if not os.path.exists(fpath):
            continue
        with open(fpath, "rb") as f:
            txt = extract_text_from_file(_DummyStorage(fname, f.read()))
        if len(txt) >= 30:
            parsed += 1
        char_counts[fname] = len(txt)

    return {
        "formats_tested": len(files),
        "parse_success_rate": round(parsed / len(files), 4),
        "extracted_chars": char_counts,
    }


def evaluate_flask_routes() -> dict:
    """Smoke-test Flask endpoints using Werkzeug test_client (no live server needed)."""
    client = app.test_client()
    health_res = client.get("/api/health")
    leases_res = client.get("/api/leases")
    bad_req_res = client.post("/api/review", json={"lease_text": "too short"})
    good_req_res = client.post("/api/review", json={"lease_text": "Tenant shall pay a security deposit equal to 1.5 months' rent and give 30 days written notice."})

    return {
        "health_status_code": health_res.status_code,
        "leases_count": len(leases_res.get_json() or []),
        "validation_400_status_code": bad_req_res.status_code,
        "review_200_status_code": good_req_res.status_code,
    }


if __name__ == "__main__":
    report = {
        "retrieval": evaluate_retrieval(k=3),
        "classification_and_caching": evaluate_classification_and_caching(),
        "multiformat_parsing": evaluate_multiformat_parsing(),
        "flask_routes": evaluate_flask_routes(),
    }
    print(json.dumps(report, indent=2))
