"""Lớp kiểm tra sự thật thứ hai (TÙY CHỌN, tắt mặc định), chạy SAU lớp đối chiếu chuỗi của ``vnsum.factcheck``.

Lớp chuỗi chỉ bắt số / ngày / tên không có trong bài. Nó bỏ qua từ viết hoa đầu câu (không phân biệt được "Lan" với
"Nhận diện" khi không có NER) và không bắt được lỗi quan hệ (gán nhầm lời nói, đảo ý), vì mọi từ của câu sai kiểu
đó vẫn có trong bài. Lớp này thêm hai phép kiểm tra, mỗi phép bật riêng:

* **NER đầu câu** (``ner``): với từ viết hoa ở đầu câu mà lớp chuỗi bỏ qua, chạy NER tiếng Việt; chỉ đánh dấu khi
  NER nói từ đó thuộc một thực thể PER / ORG / LOC VÀ thực thể đó không tách được thành các tên có trong bài (cùng
  quy tắc ``_segmentable`` của lớp chuỗi).
* **NLI cấp câu** (``nli``): với mỗi câu tóm tắt, lấy top-k câu gốc liên quan nhất theo BM25 (truy vấn = câu tóm
  tắt), ghép theo thứ tự gốc làm premise; đánh dấu câu khi P(contradiction) ≥ ``nli_threshold``. Không câu gốc nào
  chung từ với câu tóm tắt thì không chạy NLI (không có căn cứ để nói là mâu thuẫn).

Model chỉ được tải khi bật (import ``transformers`` trễ). Test dùng backend giả (xem ``tests/test_semantic_check.py``).
``long_document.factcheck: drop`` XÓA câu bị đánh dấu, nên ngưỡng được chọn ưu tiên độ chính xác
(``select_threshold``) trên bộ chỉnh quy tắc cũ và kiểm chứng riêng trên dữ liệu judge (``scripts/factcheck_report.py``).
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, Callable, Protocol, Sequence

from vnsum.data.long_context import _terms
from vnsum.factcheck import _WORD_RE, SourceIndex, _nfc, _segmentable

# Tăng khi đổi logic của lớp này (quy tắc NER, cách lấy premise, cách tính điểm). Độc lập với FACTCHECK_VERSION của
# lớp chuỗi: lớp này tắt mặc định nên đổi nó không làm cache của hệ thống chỉ dùng lớp chuỗi bị mất. Khi bật, đưa
# ``SemanticChecker.fingerprint()`` (gồm phiên bản này) vào fingerprint của hệ thống.
SEMANTIC_VERSION = 2   # 2: span thực thể của HfNer được nới ra ranh giới từ ("Syria Ik" -> "Syria Ikhabriya")

# Model đã kiểm tra trên Hugging Face Hub (2026-12-14), cả hai < 1.5 GB:
# * NER: NlpHUST/ner-vietnamese-electra-base — ELECTRA tiếng Việt train trên VLSP 2018, nhãn B-/I- PERSON,
#   ORGANIZATION, LOCATION, MISCELLANEOUS; model card: F1 tổng 0.92 (PER 0.97, LOC 0.94, ORG 0.88); nhận văn bản thô.
#   model.safetensors 532 MB.
# * NLI: MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7 — mDeBERTa-v3-base train trên XNLI + 2.7 triệu cặp
#   NLI đa ngữ (có "vi"), nhãn {0: entailment, 1: neutral, 2: contradiction}, tối đa 512 token; MIT. 558 MB.
DEFAULT_NER_MODEL = "NlpHUST/ner-vietnamese-electra-base"
DEFAULT_NER_REVISION = "0292941f879af923edf4acf5b082b41f7492b352"
DEFAULT_NLI_MODEL = "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7"
DEFAULT_NLI_REVISION = "b5113eb38ab63efdd7f280f8c144ea8b13f978ce"

_LABEL_ALIASES = {"PERSON": "PER", "PER": "PER", "ORGANIZATION": "ORG", "ORG": "ORG", "LOCATION": "LOC", "LOC": "LOC",
                  "MISCELLANEOUS": "MISC", "MISC": "MISC"}

# Lưới ngưỡng NLI để chọn trên bộ chỉnh quy tắc. Không xuống dưới 0.5: dưới đó "contradiction" không phải nhãn trội.
THRESHOLD_GRID = (0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.97, 0.98, 0.99)


# --------------------------------------------------------------------------- #
# Backend
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class Entity:
    label: str     # PER | ORG | LOC | MISC (đã chuẩn hóa)
    start: int     # vị trí ký tự trong câu
    end: int
    score: float = 1.0


class NerBackend(Protocol):
    def __call__(self, texts: Sequence[str]) -> list[list[Entity]]: ...


class NliBackend(Protocol):
    def __call__(self, pairs: Sequence[tuple[str, str]]) -> list[float]:
        """P(contradiction) cho từng cặp (premise, hypothesis)."""
        ...


def normalize_label(label: str) -> str:
    lab = str(label).upper()
    if lab[:2] in ("B-", "I-"):
        lab = lab[2:]
    return _LABEL_ALIASES.get(lab, lab)


class HfNer:
    """NER bằng ``transformers.pipeline("token-classification", aggregation_strategy="simple")``."""

    def __init__(self, model: str = DEFAULT_NER_MODEL, revision: str | None = DEFAULT_NER_REVISION,
                 device: int | str = -1, batch_size: int = 16):
        from transformers import pipeline  # import trễ: chỉ khi bật lớp này

        self._pipe = pipeline("token-classification", model=model, revision=revision,
                              aggregation_strategy="simple", device=device)
        self.batch_size = int(batch_size)

    def __call__(self, texts: Sequence[str]) -> list[list[Entity]]:
        if not texts:
            return []
        out = self._pipe(list(texts), batch_size=self.batch_size)
        if texts and out and isinstance(out[0], dict):    # một văn bản -> pipeline trả list phẳng
            out = [out]
        return [[Entity(normalize_label(e.get("entity_group") or e.get("entity", "")),
                        *expand_to_words(text, int(e["start"]), int(e["end"])), float(e.get("score", 1.0)))
                 for e in ents] for text, ents in zip(texts, out)]


def expand_to_words(text: str, start: int, end: int) -> tuple[int, int]:
    """Nới span ra ranh giới từ: gộp subword có thể cắt thực thể giữa một từ ("Ikhabriya" -> "Ik"), làm một câu
    chép nguyên từ bài bị đánh dấu nhầm (gặp trên Lead-3 khi kiểm chứng)."""
    while start > 0 and text[start - 1].isalnum():
        start -= 1
    while end < len(text) and text[end].isalnum():
        end += 1
    return start, end


class HfNli:
    """P(contradiction) bằng model phân loại cặp câu; chỉ số nhãn lấy từ ``config.label2id``."""

    def __init__(self, model: str = DEFAULT_NLI_MODEL, revision: str | None = DEFAULT_NLI_REVISION,
                 device: str = "cpu", batch_size: int = 16, max_length: int = 512):
        import torch  # noqa: F401  (báo lỗi rõ nếu thiếu)
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(model, revision=revision)
        self.model = AutoModelForSequenceClassification.from_pretrained(model, revision=revision).to(device).eval()
        self.device, self.batch_size, self.max_length = device, int(batch_size), int(max_length)
        self.contra_idx = contradiction_index(self.model.config.id2label)

    def __call__(self, pairs: Sequence[tuple[str, str]]) -> list[float]:
        import torch

        out: list[float] = []
        for i in range(0, len(pairs), self.batch_size):
            batch = pairs[i:i + self.batch_size]
            enc = self.tok([p for p, _ in batch], [h for _, h in batch], truncation="only_first",
                           max_length=self.max_length, padding=True, return_tensors="pt").to(self.device)
            with torch.no_grad():
                probs = self.model(**enc).logits.float().softmax(-1)[:, self.contra_idx]
            out.extend(float(p) for p in probs.cpu())
        return out


def contradiction_index(id2label: dict[Any, str]) -> int:
    for k, v in id2label.items():
        if str(v).lower().startswith("contradict"):
            return int(k)
    raise ValueError(f"model NLI không có nhãn contradiction: {id2label}")


# --------------------------------------------------------------------------- #
# BM25: truy vấn = câu tóm tắt, tài liệu = từng câu gốc
# --------------------------------------------------------------------------- #


def bm25_query_scores(query: str, sentences: Sequence[str], k1: float = 1.5, b: float = 0.75) -> list[float]:
    """BM25(truy vấn, câu i) với idf tính trên các câu gốc — cùng công thức và cách tách từ (``_terms``) như
    ``vnsum.data.long_context.bm25_scores``, nhưng có truy vấn ngoài thay vì độ trung tâm."""
    docs = [_terms(s) for s in sentences]
    n = len(docs)
    if n == 0:
        return []
    lengths = [len(d) for d in docs]
    avgdl = (sum(lengths) / n) or 1.0
    df: Counter = Counter()
    for d in docs:
        df.update(set(d))
    q = Counter(_terms(query))
    scores = []
    for d, dl in zip(docs, lengths):
        tf = Counter(d)
        norm = k1 * (1.0 - b + b * dl / avgdl)
        s = 0.0
        for t, qf in q.items():
            f = tf.get(t, 0)
            if f:
                idf = math.log((n - df[t] + 0.5) / (df[t] + 0.5) + 1.0)
                s += qf * idf * f * (k1 + 1.0) / (f + norm)
        scores.append(s)
    return scores


def top_k_premise(query: str, sentences: Sequence[str], k: int) -> str | None:
    """Ghép top-k câu gốc (điểm BM25 > 0) theo THỨ TỰ GỐC; None nếu không câu nào chung từ với truy vấn."""
    scores = bm25_query_scores(query, sentences)
    ranked = [i for i in sorted(range(len(scores)), key=lambda i: (-scores[i], i)) if scores[i] > 0][: max(1, int(k))]
    if not ranked:
        return None
    return " ".join(sentences[i] for i in sorted(ranked))


# --------------------------------------------------------------------------- #
# Bộ kiểm tra
# --------------------------------------------------------------------------- #


def initial_spans(sentence: str) -> list[tuple[int, int]]:
    """Vị trí (ký tự) các từ viết hoa mà lớp chuỗi bỏ qua vì đứng đầu câu: từ đầu tiên, hoặc từ ngay sau chữ cái
    đơn (đầu câu bộ tách câu bỏ sót, "...vitamin B. Giảm..."). Không gồm viết tắt / số La Mã (lớp chuỗi đã kiểm tra)."""
    words = list(_WORD_RE.finditer(sentence))
    out = []
    for k, m in enumerate(words):
        w = m.group()
        if len(w) == 1 or not w[:1].isupper() or w.isdigit() or w.isupper():
            continue
        if k == 0 or len(words[k - 1].group()) == 1:
            out.append(m.span())
    return out


@dataclass
class SentenceSignals:
    """Tín hiệu thô của lớp thứ hai cho một câu (trước khi áp ngưỡng)."""

    ner_items: list[str] = field(default_factory=list)   # thực thể đầu câu PER/ORG/LOC không có trong bài
    contradiction: float | None = None                    # P(contradiction); None = không chạy / không có premise


@lru_cache(maxsize=8)
def _source_sentences(text: str) -> tuple[str, ...]:
    from vnsum.data.preprocess import split_sentences

    return tuple(split_sentences(text))


@dataclass
class SemanticChecker:
    ner: NerBackend | None = None
    nli: NliBackend | None = None
    nli_threshold: float = 0.99
    top_k: int = 3
    ner_labels: frozenset[str] = frozenset({"PER", "ORG", "LOC"})
    split_source: Callable[[str], Sequence[str]] = _source_sentences
    meta: dict[str, Any] = field(default_factory=dict)   # tên model / revision, chỉ để vào fingerprint

    @property
    def enabled(self) -> bool:
        return self.ner is not None or self.nli is not None

    def fingerprint(self) -> dict[str, Any]:
        return {"semantic_version": SEMANTIC_VERSION, "ner": self.ner is not None, "nli": self.nli is not None,
                "nli_threshold": self.nli_threshold, "top_k": self.top_k, "ner_labels": sorted(self.ner_labels),
                **self.meta}

    # ---- tín hiệu thô (báo cáo dùng trực tiếp để so các tổ hợp lớp) ----
    def analyze(self, sentences: Sequence[str], source: str | SourceIndex) -> list[SentenceSignals]:
        src = source if isinstance(source, SourceIndex) else SourceIndex(source)
        sents = [_nfc(s) for s in sentences]
        out = [SentenceSignals() for _ in sents]
        if self.ner is not None:
            todo = [i for i, s in enumerate(sents) if initial_spans(s)]
            for i, ents in zip(todo, self.ner([sents[i] for i in todo])):
                out[i].ner_items = self._initial_entities(sents[i], ents, src)
        if self.nli is not None:
            src_sents = list(self.split_source(src.text))
            pairs, idx = [], []
            for i, s in enumerate(sents):
                premise = top_k_premise(s, src_sents, self.top_k)
                if premise is not None:
                    pairs.append((premise, s))
                    idx.append(i)
            for i, p in zip(idx, self.nli(pairs) if pairs else []):
                out[i].contradiction = float(p)
        return out

    def _initial_entities(self, sentence: str, ents: Sequence[Entity], src: SourceIndex) -> list[str]:
        bad = []
        for a, b in initial_spans(sentence):
            for e in ents:
                if e.label in self.ner_labels and e.start <= a < e.end:
                    text = sentence[e.start:e.end].strip()
                    words = _WORD_RE.findall(text)
                    names = [w for w in words if w[:1].isupper() and len(w) > 1 and not w.isupper()]
                    # Thực thể nhiều từ: chấp nhận nếu cả cụm có trong bài, không phân biệt hoa thường (từ đầu câu
                    # viết hoa vì đứng đầu câu: "Trường Lê Quý Đôn" khi bài có "trường Lê Quý Đôn"). Một từ: phải
                    # có VIẾT HOA trong bài, như lớp chuỗi ("Lan" khi bài chỉ có "lan rộng" vẫn là tên lạ).
                    if names and not ((len(words) > 1 and src.has_phrase(words)) or _segmentable(names, src)):
                        bad.append(text)
                    break
        return list(dict.fromkeys(bad))

    def items_from(self, sig: SentenceSignals) -> list[str]:
        items = list(sig.ner_items)
        if sig.contradiction is not None and sig.contradiction >= self.nli_threshold:
            items.append(f"[NLI mâu thuẫn {sig.contradiction:.2f}]")
        return items

    def extend(self, sentences: Sequence[str], source: str | SourceIndex,
               unsupported: Sequence[list[str]]) -> list[list[str]]:
        """Chạy SAU lớp chuỗi: chỉ xét câu lớp chuỗi chưa đánh dấu; trả danh sách mục không căn cứ đã gộp."""
        out = [list(u) for u in unsupported]
        todo = [i for i, u in enumerate(out) if not u]
        if not todo or not self.enabled:
            return out
        for i, sig in zip(todo, self.analyze([sentences[i] for i in todo], source)):
            out[i] = self.items_from(sig)
        return out


# --------------------------------------------------------------------------- #
# Config và chọn ngưỡng
# --------------------------------------------------------------------------- #


def load_semantic_checker(cfg: dict[str, Any] | None, *, ner_backend: NerBackend | None = None,
                          nli_backend: NliBackend | None = None) -> SemanticChecker | None:
    """Từ khối config (xem ``configs/factcheck_semantic.yaml``). None khi cả ``ner.enabled`` và ``nli.enabled`` đều
    tắt (mặc định) -> hành vi giống hệt chỉ có lớp chuỗi. ``*_backend`` thay model thật (test)."""
    cfg = cfg or {}
    ner_cfg, nli_cfg = cfg.get("ner") or {}, cfg.get("nli") or {}
    use_ner, use_nli = bool(ner_cfg.get("enabled", False)), bool(nli_cfg.get("enabled", False))
    if not (use_ner or use_nli):
        return None
    meta: dict[str, Any] = {}
    ner = nli = None
    if use_ner:
        meta["ner_model"] = (ner_cfg.get("model", DEFAULT_NER_MODEL), ner_cfg.get("revision", DEFAULT_NER_REVISION))
        ner = ner_backend or HfNer(*meta["ner_model"], device=ner_cfg.get("device", -1),
                                   batch_size=ner_cfg.get("batch_size", 16))
    if use_nli:
        meta["nli_model"] = (nli_cfg.get("model", DEFAULT_NLI_MODEL), nli_cfg.get("revision", DEFAULT_NLI_REVISION))
        nli = nli_backend or HfNli(*meta["nli_model"], device=nli_cfg.get("device", "cpu"),
                                   batch_size=nli_cfg.get("batch_size", 16), max_length=nli_cfg.get("max_length", 512))
        threshold = nli_cfg.get("threshold")
        if threshold is None:
            raise ValueError("nli.threshold chưa đặt: chọn bằng scripts/factcheck_report.py --semantic trước khi bật")
    labels = frozenset(normalize_label(x) for x in (ner_cfg.get("labels") or ("PER", "ORG", "LOC")))
    return SemanticChecker(ner=ner, nli=nli, nli_threshold=float(nli_cfg.get("threshold") or 0.99),
                           top_k=int(nli_cfg.get("top_k", 3)), ner_labels=labels, meta=meta)


def select_threshold(max_contradiction: Sequence[float | None], human_scores: Sequence[float],
                     already_flagged: Sequence[bool], grid: Sequence[float] = THRESHOLD_GRID) -> dict[str, Any]:
    """Chọn ngưỡng NLI ưu tiên độ chính xác trên bộ chỉnh quy tắc.

    Mỗi mục: P(contradiction) lớn nhất trong các câu, điểm người chấm, và đã bị lớp trước đánh dấu chưa. Ràng buộc:
    NLI KHÔNG được đánh dấu thêm mục nào người chấm ≥ 4 (cùng tiêu chí với lớp chuỗi trong
    ``tests/test_factcheck.py``). Trong các ngưỡng thỏa, chọn ngưỡng bắt thêm nhiều mục người chấm ≤ 2 nhất; hòa thì
    chọn ngưỡng CAO hơn (thận trọng). Không ngưỡng nào thỏa -> ``threshold`` None (không nên bật NLI)."""
    rows = []
    for t in sorted(grid):
        new = [p is not None and p >= t and not f for p, f in zip(max_contradiction, already_flagged)]
        good_hit = sum(1 for n, h in zip(new, human_scores) if n and h >= 4)
        bad_hit = sum(1 for n, h in zip(new, human_scores) if n and h <= 2)
        rows.append({"threshold": t, "new_flags": sum(new), "new_low": bad_hit, "new_good": good_hit,
                     "new_mid": sum(new) - bad_hit - good_hit})
    ok = [r for r in rows if r["new_good"] == 0]
    best = max(ok, key=lambda r: (r["new_low"], r["threshold"])) if ok else None
    return {"threshold": best["threshold"] if best else None, "grid": rows}
