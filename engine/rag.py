import math
import os
import json
import re
from collections import Counter
from engine.embedding_utils import get_embedding, cosine_similarity

_STOPWORDS = {
    "the", "a", "an", "and", "or", "to", "of", "in", "for", "on", "with", "by",
    "is", "are", "be", "shall", "may", "any", "that", "this", "from", "as", "at",
}


def _tokenize(text: str) -> list:
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    return [t for t in tokens if t not in _STOPWORDS and len(t) > 1]


class RAGStore:
    def __init__(self, index_file_path: str = None):
        if not index_file_path:
            base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'data'))
            index_file_path = os.path.join(base_dir, 'standard_positions_index.json')

        self.index_file_path = index_file_path
        self.rules = []
        self._doc_tokens = []
        self._idf = {}
        self._avgdl = 1.0
        self.load_index()

    def load_index(self):
        if os.path.exists(self.index_file_path):
            with open(self.index_file_path, 'r', encoding='utf-8') as f:
                self.rules = json.load(f)
            self._build_bm25_index()
            print(f"[RAGStore] Loaded {len(self.rules)} standard position rules from {self.index_file_path}")
        else:
            print(f"[RAGStore Warning] Index file not found at {self.index_file_path}")
            self.rules = []

    def _build_bm25_index(self):
        """Precomputes IDF and tokenized rule documents for hybrid BM25 retrieval."""
        self._doc_tokens = []
        df = Counter()
        for rule in self.rules:
            full_text = f"{rule.get('title', '')} {rule.get('category', '')} {rule.get('content', '')}"
            tokens = _tokenize(full_text)
            self._doc_tokens.append(tokens)
            for t in set(tokens):
                df[t] += 1

        n_docs = max(1, len(self.rules))
        self._avgdl = sum(len(d) for d in self._doc_tokens) / n_docs if self._doc_tokens else 1.0
        self._idf = {
            term: math.log((n_docs - freq + 0.5) / (freq + 0.5) + 1.0)
            for term, freq in df.items()
        }

    def _bm25_score(self, query_tokens: list, doc_idx: int, k1: float = 1.5, b: float = 0.75) -> float:
        doc = self._doc_tokens[doc_idx]
        if not doc or not query_tokens:
            return 0.0
        tf = Counter(doc)
        doc_len = len(doc)
        score = 0.0
        for term in query_tokens:
            if term not in tf:
                continue
            idf = self._idf.get(term, 0.0)
            freq = tf[term]
            denom = freq + k1 * (1.0 - b + b * (doc_len / self._avgdl))
            score += idf * (freq * (k1 + 1.0)) / denom
        return score

    def get_all_rules(self):
        return self.rules

    def search_relevant_rules(self, text_chunk: str, top_k: int = 3, api_key: str = None) -> list:
        """
        Hybrid retriever combining dense cosine similarity + BM25 lexical scoring
        via Reciprocal Rank Fusion (RRF) and domain keyword boosts.
        """
        if not self.rules:
            return []

        chunk_emb = get_embedding(text_chunk, api_key=api_key)
        query_tokens = _tokenize(text_chunk)
        text_lower = text_chunk.lower()

        dense_scores = []
        bm25_scores = []
        for idx, rule in enumerate(self.rules):
            sim = cosine_similarity(chunk_emb, rule["embedding"])
            # Domain keyword boosts
            if "deposit" in text_lower and rule["category"] == "deposit_range":
                sim += 0.2
            if ("notice" in text_lower or "terminate" in text_lower or "vacate" in text_lower) and rule["category"] == "notice_period":
                sim += 0.2
            if ("maintain" in text_lower or "repair" in text_lower or "hvac" in text_lower or "plumbing" in text_lower) and "rule_maintenance_responsibility" in rule["id"]:
                sim += 0.2
            if ("return" in text_lower or "refund" in text_lower) and "deposit" in text_lower and "rule_deposit_return_timeline" in rule["id"]:
                sim += 0.2
            if "automatic renewal" in text_lower or "auto-renew" in text_lower or "automatically renew" in text_lower:
                if "rule_forbidden_auto_renewal" in rule["id"]:
                    sim += 0.4

            dense_scores.append((idx, sim))
            bm25_scores.append((idx, self._bm25_score(query_tokens, idx)))

        dense_ranked = sorted(dense_scores, key=lambda x: x[1], reverse=True)
        bm25_ranked = sorted(bm25_scores, key=lambda x: x[1], reverse=True)

        # Reciprocal Rank Fusion (RRF, k=60) weighted toward BM25 when dense ties or uses hash fallback
        rrf_scores = Counter()
        for rank, (idx, _) in enumerate(dense_ranked, start=1):
            rrf_scores[idx] += 1.0 / (60.0 + rank)
        for rank, (idx, score) in enumerate(bm25_ranked, start=1):
            if score > 0:
                rrf_scores[idx] += 1.5 / (60.0 + rank)

        fused_indices = [idx for idx, _ in rrf_scores.most_common(top_k)]
        return [self.rules[idx] for idx in fused_indices]


# Singleton instance
rag_instance = RAGStore()
