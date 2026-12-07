"""Simple BM25 keyword retriever with HR synonym expansion."""
from __future__ import annotations

import math
import re
from collections import Counter

from .chunker import Section

TOKEN_RE = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")
QUESTION_FRAMING_RE = re.compile(r"\bhow\s+(?:long|often|many|much)\b", re.IGNORECASE)

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "by", "can",
    "could", "did", "do", "does", "for", "from", "had", "has", "have", "how",
    "i", "if", "in", "into", "is", "it", "its", "many", "may", "me", "more",
    "much", "must", "my", "no", "not", "of", "on", "or", "our", "out", "per",
    "shall", "should", "so", "some", "such", "than", "that", "the", "their",
    "them", "then", "there", "these", "they", "this", "to", "up", "us", "was",
    "we", "were", "what", "when", "where", "which", "who", "will", "with",
    "would", "you", "your",
}

SYNONYMS: dict[str, list[str]] = {
    "wfh": ["work", "home", "remote", "hybrid"],
    "home": ["hybrid"],
    "remote": ["work", "home", "hybrid"],
    "cl": ["casual", "leave"],
    "el": ["earned", "leave"],
    "sl": ["sick", "leave"],
    "lwp": ["leave", "without", "pay"],
    "fnf": ["full", "final", "settlement"],
    "ctc": ["cost", "company", "salary"],
    "ic": ["internal", "committee", "harassment"],
    "pto": ["earned", "casual", "leave"],
    "vacation": ["earned", "leave"],
    "ill": ["sick", "illness", "medical"],
    "sick": ["illness", "medical", "sick"],
    "doctor": ["medical", "certificate", "sick"],
    "pregnant": ["maternity", "pregnancy"],
    "pregnancy": ["maternity", "pregnant"],
    "baby": ["maternity", "paternity", "child"],
    "child": ["children", "maternity", "paternity"],
    "children": ["child", "maternity", "paternity"],
    "father": ["paternity"],
    "mother": ["maternity"],
    "mom": ["parent"],
    "dad": ["parent"],
    "wedding": ["marriage"],
    "marry": ["marriage"],
    "married": ["marriage"],
    "death": ["bereavement", "dies"],
    "died": ["bereavement", "dies"],
    "funeral": ["bereavement"],
    "quit": ["resign", "resignation", "notice"],
    "resign": ["resignation", "notice", "leaving"],
    "resigning": ["resignation", "notice", "leaving"],
    "fired": ["dismissal", "notice", "ends"],
    "termination": ["notice", "dismissal"],
    "pay": ["salary", "allowance", "paid"],
    "paycheck": ["salary", "payslip"],
    "stipend": ["allowance"],
    "reimburse": ["claim", "reimbursed", "allowance"],
    "reimbursement": ["claim", "reimbursed", "allowance"],
    "ram": ["memory", "gb", "laptop"],
    "memory": ["ram", "gb", "laptop"],
    "computer": ["laptop"],
    "macbook": ["laptop"],
    "developer": ["software", "engineer"],
    "coder": ["software", "engineer"],
    "swe": ["software", "engineer"],
    "programmer": ["software", "engineer"],
    "phone": ["mobile"],
    "cellphone": ["mobile"],
    "wifi": ["internet", "network"],
    "broadband": ["internet"],
    "cab": ["taxi", "auto"],
    "uber": ["taxi"],
    "bike": ["two", "wheeler", "vehicle"],
    "scooter": ["two", "wheeler", "vehicle"],
    "mileage": ["kilometre", "km", "vehicle"],
    "fuel": ["kilometre", "km", "vehicle"],
    "petrol": ["kilometre", "km", "vehicle"],
    "lodging": ["hotel"],
    "accommodation": ["hotel"],
    "bangalore": ["bengaluru"],
    "abroad": ["international", "outside", "india"],
    "overseas": ["international", "outside", "india"],
    "foreign": ["international", "outside", "india"],
    "counselling": ["assistance", "eap"],
    "therapy": ["counselling", "assistance"],
    "attire": ["dress", "clothes"],
    "clothes": ["dress"],
    "wear": ["dress", "clothes"],
    "coffee": ["pantry"],
    "tea": ["pantry"],
    "lunch": ["meal", "break"],
    "dinner": ["meal", "client"],
    "training": ["learning", "course", "certification"],
    "upskill": ["learning", "course", "certification"],
    "increment": ["performance", "review"],
    "appraisal": ["performance", "review"],
    "promotion": ["review", "internal", "job"],
    "badge": ["id", "card", "access"],
    "timing": ["office", "hour", "core"],
    "timings": ["office", "hour", "core"],
    "schedule": ["office", "hour", "core"],
    "weekend": ["saturday", "sunday", "compensatory"],
    "overtime": ["compensatory", "weekend"],
    "compoff": ["compensatory"],
}


def normalize_token(token: str) -> str:
    """Lightly normalize English plural nouns while keeping short words intact."""
    if len(token) > 4 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 3 and token.endswith("s") and not token.endswith(("ss", "us", "is")):
        return token[:-1]
    return token


def tokenize(text: str) -> list[str]:
    """Lowercase, extract word/number tokens, remove stopwords, and normalize plurals."""
    raw_tokens = TOKEN_RE.findall(text.lower())
    tokens: list[str] = []
    for tok in raw_tokens:
        if tok in STOPWORDS:
            continue
        norm = normalize_token(tok)
        if norm not in STOPWORDS:
            tokens.append(norm)
    return tokens


ACRONYMS = {"wfh", "cl", "el", "sl", "lwp", "fnf", "ctc", "ic", "ram", "pto", "swe"}


def expand_query_tokens(query: str) -> dict[str, float]:
    """Return weighted query tokens (exact words and acronyms = 1.0, synonyms = 0.6)."""
    weights: dict[str, float] = {}
    for raw in TOKEN_RE.findall(query.lower()):
        if raw in STOPWORDS:
            continue
        norm = normalize_token(raw)
        if norm not in STOPWORDS:
            weights[norm] = max(weights.get(norm, 0.0), 1.0)
        exp_weight = 1.0 if raw in ACRONYMS else 0.6
        for extra in SYNONYMS.get(raw, []) + SYNONYMS.get(norm, []):
            exp = normalize_token(extra)
            if exp not in STOPWORDS:
                weights[exp] = max(weights.get(exp, 0.0), exp_weight)
    return weights


class BM25Retriever:
    """Ranks handbook sections by BM25 relevance score."""

    def __init__(self, sections: list[Section], k1: float = 1.5, b: float = 0.75) -> None:
        self.sections = sections
        self.k1 = k1
        self.b = b
        self.doc_tfs: list[Counter[str]] = []
        self.doc_bigrams: list[set[tuple[str, str]]] = []
        self.doc_lens: list[int] = []
        self.df: Counter[str] = Counter()

        for sec in sections:
            # Repeat title tokens 3x so section headings carry stronger weight.
            combined = f"{sec.title} {sec.title} {sec.title} {sec.chapter} {sec.text}"
            tokens = tokenize(combined)
            tf = Counter(tokens)
            self.doc_tfs.append(tf)
            self.doc_bigrams.append(set(zip(tokens, tokens[1:])))
            self.doc_lens.append(len(tokens))
            for term in tf:
                self.df[term] += 1

        self.n_docs = len(sections)
        self.avgdl = sum(self.doc_lens) / self.n_docs if self.n_docs else 1.0

    def _idf(self, term: str) -> float:
        df = self.df.get(term, 0)
        return math.log((self.n_docs - df + 0.5) / (df + 0.5) + 1.0)

    def score(self, query_weights: dict[str, float], query_bigrams: set[tuple[str, str]], doc_idx: int) -> float:
        """Compute BM25 score plus a small bonus for matching word pairs."""
        tf = self.doc_tfs[doc_idx]
        dl = self.doc_lens[doc_idx]
        total = 0.0
        for term, q_weight in query_weights.items():
            freq = tf.get(term, 0)
            if freq == 0:
                continue
            idf = self._idf(term)
            denom = freq + self.k1 * (1.0 - self.b + self.b * (dl / self.avgdl))
            total += q_weight * idf * (freq * (self.k1 + 1.0)) / denom
        if query_bigrams:
            total += 1.5 * len(query_bigrams & self.doc_bigrams[doc_idx])
        return total

    def search(self, query: str, top_k: int = 5) -> list[tuple[Section, float]]:
        """Return top_k sections sorted by descending BM25 score."""
        clean_query = QUESTION_FRAMING_RE.sub("", query)
        q_weights = expand_query_tokens(clean_query)
        if not q_weights or not self.sections:
            return []
        q_tokens = tokenize(clean_query)
        q_bigrams = set(zip(q_tokens, q_tokens[1:]))
        scored = [
            (self.sections[i], self.score(q_weights, q_bigrams, i))
            for i in range(self.n_docs)
        ]
        scored.sort(key=lambda item: item[1], reverse=True)
        return [(sec, sc) for sec, sc in scored[:top_k] if sc > 0.0]
