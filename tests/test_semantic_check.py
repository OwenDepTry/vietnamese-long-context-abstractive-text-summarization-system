"""Lớp kiểm tra thứ hai (src/vnsum/semantic_check.py): NER đầu câu + NLI. Chạy offline với backend giả."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
import yaml

from vnsum.factcheck import SourceIndex, check_summary, drop_unsupported
from vnsum.semantic_check import (Entity, SemanticChecker, bm25_query_scores, contradiction_index, expand_to_words,
                                  initial_spans, load_semantic_checker, normalize_label, select_threshold,
                                  top_k_premise)

ROOT = Path(__file__).resolve().parents[1]
SPLIT = lambda t: [s.strip() + "." for s in t.split(".") if s.strip()]  # noqa: E731

DOC = ("Nam đã nhận học bổng của trường. Ông Hùng là hiệu trưởng trường Lê Quý Đôn. "
       "Theo ông Hùng, trường sẽ mở thêm lớp vào năm sau. Bộ trưởng Tuấn không phát biểu tại buổi lễ.")


class FakeNer:
    """Gán nhãn theo từ điển {chuỗi: nhãn}; ghi lại các câu được gọi."""

    def __init__(self, table: dict[str, str]):
        self.table, self.calls = table, []

    def __call__(self, texts):
        self.calls.extend(texts)
        out = []
        for t in texts:
            ents = []
            for name, lab in self.table.items():
                i = t.find(name)
                if i >= 0:
                    ents.append(Entity(normalize_label(lab), i, i + len(name)))
            out.append(ents)
        return out


class FakeNli:
    """P(contradiction) theo từ khóa trong hypothesis; mặc định 0.05. Ghi lại các cặp."""

    def __init__(self, table: dict[str, float]):
        self.table, self.pairs = table, []

    def __call__(self, pairs):
        self.pairs.extend(pairs)
        return [next((p for k, p in self.table.items() if k in h), 0.05) for _, h in pairs]


def _checker(ner=None, nli=None, threshold=0.9, **kw):
    return SemanticChecker(ner=ner, nli=nli, nli_threshold=threshold, split_source=SPLIT, **kw)


# ----------------------------------------------------------------------------- mặc định không đổi
def test_default_is_off_and_unchanged():
    cfg = yaml.safe_load((ROOT / "configs/factcheck_semantic.yaml").read_text(encoding="utf-8"))
    assert load_semantic_checker(cfg) is None and load_semantic_checker(None) is None
    summ = "Lan đã nhận học bổng. Ông Hùng nói trường sẽ đóng cửa."
    plain = check_summary(summ, DOC, SPLIT)
    assert check_summary(summ, DOC, SPLIT, semantic=None).unsupported == plain.unsupported == [[], []]
    assert list(drop_unsupported(plain.sentences, DOC, semantic=None)) == list(drop_unsupported(plain.sentences, DOC))


def test_nli_enabled_requires_threshold():
    with pytest.raises(ValueError, match="threshold"):
        load_semantic_checker({"nli": {"enabled": True}}, nli_backend=FakeNli({}))
    c = load_semantic_checker({"ner": {"enabled": True, "labels": ["PERSON"]}, "nli": {"enabled": True, "threshold": 0.8}},
                              ner_backend=FakeNer({}), nli_backend=FakeNli({}))
    assert c.nli_threshold == 0.8 and c.ner_labels == frozenset({"PER"})
    assert c.fingerprint()["semantic_version"] >= 1 and c.fingerprint()["nli_model"][0].startswith("MoritzLaurer/")


# ----------------------------------------------------------------------------- NER đầu câu
def test_initial_spans_match_string_layer_skips():
    s = "Lan ăn vitamin B. Giảm đường, theo WHO."
    assert [s[a:b] for a, b in initial_spans(s)] == ["Lan", "Giảm"]      # không gồm "B", "WHO"


@pytest.mark.parametrize("sentence, table, expected", [
    ("Lan đã nhận học bổng.", {"Lan": "B-PERSON"}, ["Lan"]),            # tên người lạ ở đầu câu
    ("Nam đã nhận học bổng.", {"Nam": "PERSON"}, []),                    # có trong bài
    ("Nhận diện dấu hiệu sớm.", {}, []),                                  # NER không thấy thực thể: từ thường
    ("Lan đã nhận học bổng.", {"Lan": "MISCELLANEOUS"}, []),             # nhãn ngoài PER/ORG/LOC
    ("Đoàn trường mở lớp.", {"Đoàn trường": "ORGANIZATION"}, ["Đoàn trường"]),
    ("Trường Lê Quý Đôn mở lớp.", {"Trường Lê Quý Đôn": "ORG"}, []),     # bài có "trường Lê Quý Đôn"
    ("Lan rộng ra cả trường.", {"Lan": "PER"}, ["Lan"]),                 # NER sai -> đánh dấu nhầm (giới hạn của NER)
    ("Trường Chu Văn An mở lớp.", {"Trường Chu Văn An": "ORG"}, ["Chu Văn An"]),   # lớp chuỗi bắt trước
    ("Ông Hùng nói.", {"Hùng": "PERSON"}, []),                           # thực thể không chứa từ đầu câu
])
def test_ner_initial_word(sentence, table, expected):
    fc = check_summary(sentence, DOC, SPLIT, semantic=_checker(ner=FakeNer(table)))
    assert fc.unsupported == [expected]


def test_entity_span_expanded_to_word_boundaries():
    t = "Đài truyền hình Syria Ikhabriya cho biết."
    a, b = expand_to_words(t, 0, t.index("Ikhabriya") + 2)               # subword cắt giữa từ
    assert t[a:b] == "Đài truyền hình Syria Ikhabriya"
    assert expand_to_words(t, 0, 3) == (0, 3)


# ----------------------------------------------------------------------------- NLI + BM25
def test_bm25_premise_is_relevant_and_in_source_order():
    sents = SPLIT(DOC)
    scores = bm25_query_scores("ông Hùng nói trường mở lớp", sents)
    assert max(range(len(sents)), key=scores.__getitem__) == 2
    prem = top_k_premise("ông Hùng nói trường mở lớp", sents, 2)
    assert prem.index("hiệu trưởng") < prem.index("mở thêm lớp")         # giữ thứ tự gốc
    assert top_k_premise("xyz qwe", sents, 3) is None                    # không chung từ -> không có premise


def test_nli_flags_contradiction_above_threshold_only():
    nli = FakeNli({"đóng cửa": 0.97, "thêm lớp": 0.5})
    summ = "Ông Hùng nói trường sẽ đóng cửa. Trường sẽ mở thêm lớp. Xyz qwe."
    fc = check_summary(summ, DOC, SPLIT, semantic=_checker(nli=nli, threshold=0.9))
    assert fc.unsupported[0] == ["[NLI mâu thuẫn 0.97]"] and fc.unsupported[1:] == [[], []]
    assert len(nli.pairs) == 2                                            # câu không chung từ: không gọi NLI
    assert all("Hùng" in p for p, h in nli.pairs if "đóng cửa" in h)      # premise là câu gốc liên quan


def test_semantic_runs_only_after_string_layer():
    ner, nli = FakeNer({"Lan": "PER"}), FakeNli({"9/9/2019": 0.99})
    summ = "Nam nhận học bổng ngày 9/9/2019. Lan đã nhận học bổng."
    fc = check_summary(summ, DOC, SPLIT, semantic=_checker(ner=ner, nli=nli))
    assert fc.unsupported == [["9/9/2019"], ["Lan"]]
    assert ner.calls == ["Lan đã nhận học bổng."] and all("9/9/2019" not in h for _, h in nli.pairs)


def test_drop_unsupported_with_semantic():
    good, bad = "Nam đã nhận học bổng của trường.", "Ông Hùng nói trường sẽ đóng cửa."
    sem = _checker(nli=FakeNli({"đóng cửa": 0.95}))
    res = drop_unsupported([good, bad], DOC, semantic=sem)
    assert res.sentences == [good] and res.dropped == 1
    assert drop_unsupported([good, bad], DOC).sentences == [good, bad]   # mặc định: lớp chuỗi không bắt lỗi này
    assert drop_unsupported([bad], SourceIndex(DOC), semantic=sem).all_flagged


def test_contradiction_index_from_config():
    assert contradiction_index({0: "entailment", 1: "neutral", 2: "contradiction"}) == 2
    assert contradiction_index({"0": "CONTRADICTION", "1": "x"}) == 0
    with pytest.raises(ValueError):
        contradiction_index({0: "yes", 1: "no"})


# ----------------------------------------------------------------------------- chọn ngưỡng
def test_select_threshold_precision_first():
    # mục: (P max, người chấm, đã bị lớp trước đánh dấu)
    p = [0.995, 0.975, 0.75, 0.96, None, 0.99]
    h = [1, 2, 2, 5, 1, 2]
    f = [False, False, False, False, False, True]
    res = select_threshold(p, h, f)
    assert res["threshold"] == 0.97                     # 0.96 (người 5) phải nằm dưới ngưỡng; 0.97 bắt mục 0 và 1
    row = next(r for r in res["grid"] if r["threshold"] == 0.97)
    assert (row["new_flags"], row["new_low"], row["new_good"]) == (2, 2, 0)
    assert select_threshold([0.995], [1], [False])["threshold"] == 0.99     # hòa số mục bắt được: chọn ngưỡng cao hơn
    assert select_threshold([0.999], [5], [False])["threshold"] is None
    assert select_threshold([0.1], [1], [False])["threshold"] == 0.99   # không bắt được gì: chọn mức thận trọng nhất


# ----------------------------------------------------------------------------- script báo cáo
def test_semantic_report_script(tmp_path, monkeypatch):
    pd = pytest.importorskip("pandas")
    import vnsum.eval.dataset as dataset

    docs = pd.DataFrame({"id": ["vietnews-a", "vietnews-b", "vietnews-c"], "document": [DOC] * 3,
                         "dataset": ["vietnews"] * 3, "is_long": [True] * 3})
    monkeypatch.setattr(dataset, "load_eval_set", lambda cfg, limit=None: docs)
    res = tmp_path / "res"
    res.mkdir()
    pd.DataFrame({
        "system": ["s1"] * 3 + ["s2"] * 3, "dataset": ["vietnews"] * 6,
        "id": ["vietnews-a", "vietnews-b", "vietnews-c"] * 2, "summary": ["x"] * 6,
        "prediction": ["Nam nhận học bổng ngày 9/9/2019.", "Lan đã nhận học bổng.", "Ông Hùng nói trường sẽ đóng cửa.",
                       "Nam đã nhận học bổng.", "Ông Hùng nói trường sẽ mở thêm lớp.", "Ông Hùng là hiệu trưởng."],
        "faithfulness": [1, 2, 1, 5, 4, None],
    }).to_csv(res / "per_sample.csv", index=False, encoding="utf-8-sig")
    tune = tmp_path / "tune"
    tune.mkdir()
    blocks = []
    for item, summ in (("H001", "Ông Hùng nói trường sẽ đóng cửa."), ("H002", "Nam đã nhận học bổng của trường."),
                       ("H003", "Ông Hùng nói trường sẽ mở thêm lớp.")):
        blocks.append(f"## {item}\n\n**Văn bản gốc**:\n\n> {DOC}\n\n**Bản tóm tắt cần chấm:**\n\n> {summ}\n\n"
                      f"Điểm của bạn ({item}): ___\n\n---\n")
    (tune / "items.md").write_text("# x\n\n---\n\n" + "\n".join(blocks), encoding="utf-8")
    pd.DataFrame({"item_id": ["H001", "H002", "H003"], "system": ["s1"] * 3, "id": ["a", "b", "c"],
                  "human_score": [1, 5, 4]}).to_csv(tune / "merged.csv", index=False, encoding="utf-8-sig")
    cfg = tmp_path / "sem.yaml"
    cfg.write_text("ner: {enabled: false}\nnli: {enabled: false, top_k: 2}\n", encoding="utf-8")

    spec = importlib.util.spec_from_file_location("factcheck_report", ROOT / "scripts" / "factcheck_report.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    nli = FakeNli({"đóng cửa": 0.985, "mở thêm lớp": 0.6})
    monkeypatch.setattr(mod, "_make_checker", lambda c: _checker(ner=FakeNer({"Lan": "PER"}), nli=nli, threshold=0.99,
                                                                 top_k=c["nli"]["top_k"]))
    monkeypatch.chdir(ROOT)
    out = tmp_path / "out"
    args = ["--config", "configs/eval.yaml", "--results_dir", str(res), "--semantic", str(cfg), "--out", str(out),
            "--tuning_dir", str(tune)]
    assert mod.main(args) == 0
    text = (out / "report.md").read_text(encoding="utf-8")
    assert "| 0.98 **← chọn** | 1 | 1 | 0 | 0 |" in text                  # 0.985 (người 1) bắt được, 0.6 (người 4) không
    assert "| Chỉ lớp chuỗi | 1 | 100.0 [100.0, 100.0] |" in text
    assert "| Chuỗi + NER + NLI | 3 | 100.0 [100.0, 100.0] |" in text      # chuỗi (9/9/2019) + NER (Lan) + NLI
    assert "| `s1` | 3 |" in text and "| NLI (so với chuỗi + NER) | 1 |" in text
    assert (out / "tuning.csv").exists() and (out / "validation.csv").exists()
    assert not (res / "factcheck.md").exists()                            # không ghi vào thư mục kết quả có sẵn
    n_pairs = len(nli.pairs)
    assert mod.main(args) == 0 and len(nli.pairs) == n_pairs              # lần hai dùng cache signals.jsonl
    with pytest.raises(SystemExit):
        mod.main(["--config", "configs/eval.yaml", "--results_dir", str(res), "--semantic", str(cfg), "--out", str(res)])
