import json
import re
import threading
from pathlib import Path
from typing import List, Optional, Set, Tuple

from rank_bm25 import BM25Okapi

from app.schemas import ConversationTurn, MatchedSlangEntry, SlangEntry, SlangEntryCreate

KB_PATH = Path(__file__).resolve().parents[2] / "data" / "slang_kb.json"

_LEET_MAP = str.maketrans(
    {
        "@": "a",
        "0": "o",
        "1": "i",
        "3": "e",
        "4": "a",
        "5": "s",
        "7": "t",
        "$": "s",
        "!": "i",
    }
)

_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "for", "from",
    "had", "has", "have", "he", "her", "his", "i", "in", "is", "it", "its",
    "just", "me", "my", "no", "not", "of", "on", "or", "our", "out", "she",
    "so", "some", "than", "that", "the", "their", "them", "then", "there",
    "these", "they", "this", "to", "too", "up", "us", "very", "was", "we",
    "were", "what", "when", "where", "which", "who", "will", "with", "you",
    "your", "about", "after", "all", "also", "been", "between", "can",
    "could", "did", "do", "does", "doing", "get", "got", "here", "how",
    "if", "into", "like", "more", "most", "much", "now", "one", "only",
    "other", "over", "same", "should", "such", "those", "used", "using",
    "want", "way", "well", "would", "e", "g", "etc",
    # Generic locale/meta words that cause spurious BM25 matches
    "indian", "english", "hindi", "bengali", "tamil", "accent", "youtube",
    "video", "online", "people",
}

MIN_BM25_SCORE = 2.5


def _normalize_text(text: str) -> str:
    lowered = text.lower().translate(_LEET_MAP)
    cleaned = re.sub(r"[^a-z0-9\s]", " ", lowered)
    return re.sub(r"\s+", " ", cleaned).strip()


def _collapse_repeats(text: str) -> str:
    return re.sub(r"([a-z])\1+", r"\1", text)


def _tokenize(text: str, drop_stopwords: bool = True) -> List[str]:
    norm = _normalize_text(text)
    tokens = norm.split()
    out: List[str] = []
    for tok in tokens:
        if len(tok) <= 1:
            continue
        if drop_stopwords and tok in _STOPWORDS:
            continue
        out.append(tok)
        collapsed = _collapse_repeats(tok)
        if collapsed != tok and (not drop_stopwords or collapsed not in _STOPWORDS):
            out.append(collapsed)
    return out


def _build_entry_doc(entry: SlangEntry) -> List[str]:
    # Index only term, variants, and concise literal meaning (never prose fields)
    raw_doc = " ".join(
        [
            entry.term,
            " ".join(entry.variants),
            entry.literal_meaning,
        ]
    )
    return _tokenize(raw_doc, drop_stopwords=True)


def _build_term_variant_tokens(entry: SlangEntry) -> Set[str]:
    raw_tv = " ".join([entry.term, " ".join(entry.variants)])
    return set(_tokenize(raw_tv, drop_stopwords=True))


def _matches_phrase(raw_lower: str, norm_text: str, collapsed_text: str, candidate: str) -> bool:
    cand_raw = candidate.strip().lower()
    if not cand_raw:
        return False

    # 0. Non-ASCII / Indic script (e.g., Devanagari मादरचोद) direct substring check
    if any(ord(ch) > 127 for ch in cand_raw):
        return cand_raw in raw_lower

    # 1. Exact literal phrase/token match (catches obfuscated forms like ch@pri, bl**dy, mc/bc)
    if re.search(r"(?<![a-z0-9])" + re.escape(cand_raw) + r"(?![a-z0-9])", raw_lower):
        return True

    # 2. Wildcard match for masked variants such as bl**dy -> bloody
    if "*" in cand_raw:
        wildcard_parts = [re.escape(part) for part in cand_raw.split("*")]
        wildcard_pattern = r"[a-z0-9\*]?".join(wildcard_parts)
        if re.search(r"(?<![a-z0-9])" + wildcard_pattern + r"(?![a-z0-9])", raw_lower):
            return True

    # Skip fuzzy/collapsed normalization on 1-2 char abbreviations (e.g., "tp", "mc", "bc")
    cand_norm = _normalize_text(cand_raw)
    if len(cand_norm) < 3:
        return False

    # 3. Leetspeak/punctuation-normalized match
    if re.search(r"\b" + re.escape(cand_norm) + r"\b", norm_text):
        return True

    # 4. Elongated character-collapse match (e.g., paagal -> pagal, chaprii -> chapri)
    cand_collapsed = _collapse_repeats(cand_norm)
    if len(cand_collapsed) >= 4 and re.search(r"\b" + re.escape(cand_collapsed) + r"\b", collapsed_text):
        return True

    return False


class SlangRetriever:
    def __init__(self, kb_path: Path = KB_PATH) -> None:
        self._kb_path = kb_path
        self._lock = threading.RLock()
        self._entries: List[SlangEntry] = []
        self._bm25: Optional[BM25Okapi] = None
        self._corpus: List[List[str]] = []
        self._tv_tokens: List[Set[str]] = []
        self.reload()

    def _rebuild_index_locked(self) -> None:
        self._corpus = [_build_entry_doc(entry) for entry in self._entries]
        self._tv_tokens = [_build_term_variant_tokens(entry) for entry in self._entries]
        self._bm25 = BM25Okapi(self._corpus) if self._corpus else None

    def reload(self) -> None:
        with self._lock:
            if not self._kb_path.exists():
                self._entries = []
                self._corpus = []
                self._tv_tokens = []
                self._bm25 = None
                return

            with self._kb_path.open("r", encoding="utf-8") as f:
                raw_items = json.load(f)

            self._entries = [SlangEntry.model_validate(item) for item in raw_items]
            self._rebuild_index_locked()

    def list_entries(self) -> List[SlangEntry]:
        with self._lock:
            return [entry.model_copy(deep=True) for entry in self._entries]

    def add_entry(self, payload: SlangEntryCreate) -> SlangEntry:
        with self._lock:
            term_clean = payload.term.strip()
            existing_terms = {entry.term.strip().lower() for entry in self._entries}
            if term_clean.lower() in existing_terms:
                raise ValueError(f"Term '{term_clean}' already exists in slang knowledge base.")

            max_num = 0
            for entry in self._entries:
                m = re.match(r"slang_(\d+)$", entry.id)
                if m:
                    max_num = max(max_num, int(m.group(1)))

            new_id = f"slang_{max_num + 1:03d}"
            variants_clean = []
            seen_v = set()
            for v in payload.variants:
                vs = v.strip()
                if vs and vs.lower() not in seen_v:
                    variants_clean.append(vs)
                    seen_v.add(vs.lower())

            new_entry = SlangEntry(
                id=new_id,
                term=term_clean,
                variants=variants_clean,
                language=payload.language.strip(),
                region=payload.region.strip(),
                literal_meaning=payload.literal_meaning.strip(),
                banter_context=payload.banter_context.strip(),
                abusive_context=payload.abusive_context.strip(),
                default_risk=payload.default_risk.strip(),
            )

            self._entries.append(new_entry)
            serialized = [entry.model_dump() for entry in self._entries]
            with self._kb_path.open("w", encoding="utf-8") as f:
                json.dump(serialized, f, ensure_ascii=False, indent=2)
                f.write("\n")

            self._rebuild_index_locked()
            return new_entry.model_copy(deep=True)

    def retrieve(
        self,
        content: str,
        prior_turns: Optional[List[ConversationTurn]] = None,
        top_k: int = 4,
    ) -> List[MatchedSlangEntry]:
        with self._lock:
            if not self._entries:
                return []

            turn_texts = [turn.text for turn in (prior_turns or []) if turn.text]
            combined = " ".join([content, *turn_texts]).strip()
            if not combined:
                return []

            raw_lower = combined.lower()
            norm_text = _normalize_text(combined)
            collapsed_text = _collapse_repeats(norm_text)

            query_tokens = _tokenize(combined, drop_stopwords=True)
            query_token_set = set(query_tokens)

            raw_bm25_scores: List[float] = [0.0] * len(self._entries)
            if self._bm25 is not None and query_tokens:
                raw_bm25_scores = [float(s) for s in self._bm25.get_scores(query_tokens)]

            scored: List[Tuple[float, MatchedSlangEntry]] = []
            for idx, entry in enumerate(self._entries):
                direct_hit = _matches_phrase(raw_lower, norm_text, collapsed_text, entry.term)
                variant_hit = any(
                    _matches_phrase(raw_lower, norm_text, collapsed_text, var)
                    for var in entry.variants
                )
                raw_bm25 = raw_bm25_scores[idx]
                has_tv_overlap = bool(query_token_set & self._tv_tokens[idx])
                bm25_hit = (raw_bm25 >= MIN_BM25_SCORE) or (has_tv_overlap and raw_bm25 > 0.0)

                total_score = 0.0
                match_flags: List[str] = []
                if direct_hit:
                    total_score += 5.0
                    match_flags.append("direct")
                if variant_hit:
                    total_score += 4.0
                    match_flags.append("variant")
                if bm25_hit:
                    # Keep BM25 bonus bounded and secondary to exact/variant phrase matches
                    total_score += round(min(raw_bm25, 6.0) / 3.0, 4)
                    match_flags.append("bm25")

                if total_score <= 0.0:
                    continue

                if ("direct" in match_flags or "variant" in match_flags) and "bm25" in match_flags:
                    match_source = "hybrid"
                elif "direct" in match_flags:
                    match_source = "direct"
                elif "variant" in match_flags:
                    match_source = "variant"
                else:
                    match_source = "bm25"

                scored.append(
                    (
                        total_score,
                        MatchedSlangEntry(
                            id=entry.id,
                            term=entry.term,
                            language=entry.language,
                            region=entry.region,
                            banter_context=entry.banter_context,
                            abusive_context=entry.abusive_context,
                            default_risk=entry.default_risk,
                            match_source=match_source,
                            score=round(total_score, 3),
                        ),
                    )
                )

            scored.sort(key=lambda pair: pair[0], reverse=True)
            return [item for _, item in scored[:top_k]]


retriever = SlangRetriever()


def list_slang_entries() -> List[SlangEntry]:
    return retriever.list_entries()


def add_slang_entry(payload: SlangEntryCreate) -> SlangEntry:
    return retriever.add_entry(payload)


def retrieve_slang_context(
    content: str,
    prior_turns: Optional[List[ConversationTurn]] = None,
    top_k: int = 4,
) -> List[MatchedSlangEntry]:
    return retriever.retrieve(content=content, prior_turns=prior_turns, top_k=top_k)
