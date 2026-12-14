#!/usr/bin/env python
"""Đo và kiểm chứng bộ kiểm tra sự thật bề mặt (vnsum.factcheck) trên kết quả ĐÃ CÓ — không sinh lại, không GPU.

* % bản tóm tắt có số / ngày / tên riêng không có trong văn bản gốc, theo hệ thống (và của reference).
* Đối chiếu với điểm faithfulness của LLM judge (nếu per_sample.csv có): dữ liệu ĐỘC LẬP với 40 mục người chấm
  đã dùng để chỉnh quy tắc, nên đây mới là phép kiểm chứng khách quan.
* Đối chiếu với điểm người chấm (human_eval/merged.csv, nếu có). Bộ 40 mục trong results/long_v2 đã dùng để chỉnh
  quy tắc (chỉ tham khảo); bộ 50 mục trong results/main/human_eval thì độc lập.

    python scripts/factcheck_report.py --config configs/eval.yaml --results_dir results/main
    python scripts/factcheck_report.py --config configs/eval.yaml --results_dir results/long_v2

Ghi <results_dir>/factcheck.md.

Lớp thứ hai (NER đầu câu + NLI, ``vnsum.semantic_check``; tải model từ Hugging Face Hub):

    python scripts/factcheck_report.py --config configs/eval.yaml --results_dir results/main \
        --semantic configs/factcheck_semantic.yaml --out results/factcheck_semantic

chọn ngưỡng NLI trên results/long_v2/human_eval (bộ đã dùng chỉnh lớp chuỗi), rồi kiểm chứng ĐỘC LẬP trên các mục
judge đã chấm của --results_dir với ngưỡng đó, so ba tổ hợp: chỉ chuỗi / chuỗi + NER / chuỗi + NER + NLI. Ghi
<out>/report.md, tuning.csv, validation.csv, signals.jsonl (cache tín hiệu model, chạy lại không tính lại).
KHÔNG ghi đè <results_dir>/factcheck.md.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))


def _p(x: float) -> str:
    return f"{x:.1f}" if x == x else "—"


def build_report(per_sample, documents, human=None, results_dir="") -> str:
    import pandas as pd

    from vnsum.eval.metrics import unsupported_in

    df = per_sample.copy()
    df["id"] = df["id"].astype(str)
    df["document"] = df["id"].map(documents).fillna("")
    df = df[df["document"] != ""]
    df["items"] = [unsupported_in(str(p) if pd.notna(p) else "", d) for p, d in zip(df["prediction"], df["document"])]
    df["flag"] = df["items"].map(bool)
    # Cùng bộ kiểm tra nhưng KIỂM TRA CẢ tên người đầu câu (tùy chọn, mặc định tắt): đo trên dữ liệu độc lập
    # trước khi bật. Lần đo đầu (sau review lần 4): +18 bản bị đánh dấu nhưng chỉ ~28% trong số đó judge chấm ≤ 2.
    df["flag_init"] = [bool(unsupported_in(str(p) if pd.notna(p) else "", d, check_initial=True))
                       for p, d in zip(df["prediction"], df["document"])]
    ref = df.drop_duplicates("id")
    ref_flag = 100 * pd.Series([bool(unsupported_in(str(s), d)) for s, d in zip(ref["summary"], ref["document"])]).mean()

    lines = ["# Kiểm tra sự thật bề mặt (số / ngày / tên riêng)", "",
             "Sinh bởi `scripts/factcheck_report.py` từ dự đoán đã có. Một bản tóm tắt bị **đánh dấu** khi có số, ngày "
             "hoặc tên riêng không tìm thấy trong văn bản gốc (`src/vnsum/factcheck.py`). Chỉ bắt lỗi bề mặt; KHÔNG bắt "
             "lỗi quan hệ (gán nhầm lời nói, đảo ý, trộn vai trò).", "",
             "## Tỷ lệ bị đánh dấu", "", "| Hệ thống | n | Bị đánh dấu (%) |", "|---|---:|---:|"]
    for system, g in df.groupby("system", sort=False):
        lines.append(f"| `{system}` | {len(g):,} | {_p(100 * g['flag'].mean())} |")
    lines.append(f"| *reference* | {len(ref):,} | {_p(ref_flag)} |")
    lines += ["", "Reference cũng có thể bị đánh dấu: bản tóm tắt gốc của bài báo đôi khi nêu số / tên không có trong "
              "thân bài, nên con số này là mức nền chứ không phải 0."]

    if "faithfulness" in df and df["faithfulness"].notna().any():
        j = df.dropna(subset=["faithfulness"])
        lines += ["", "## Đối chiếu với điểm faithfulness của LLM judge (dữ liệu độc lập)", "",
                  "| | n | Faithfulness TB | Judge ≤ 2 (%) |", "|---|---:|---:|---:|"]
        for flag, label in ((True, "Bị đánh dấu"), (False, "Không bị đánh dấu")):
            g = j[j["flag"] == flag]
            lines.append(f"| {label} | {len(g):,} | {g['faithfulness'].mean():.2f} | {_p(100 * (g['faithfulness'] <= 2).mean())} |")
        low = j["faithfulness"] <= 2
        recall = 100 * j.loc[low, "flag"].mean() if low.any() else float("nan")
        precision = 100 * (j.loc[j["flag"], "faithfulness"] <= 2).mean() if j["flag"].any() else float("nan")
        lines += ["", f"Trong các bản judge chấm ≤ 2, bị đánh dấu: **{_p(recall)}%** (độ phủ). Trong các bản bị đánh dấu, "
                  f"judge chấm ≤ 2: **{_p(precision)}%** (độ chính xác). Judge có thể sai; đây là đối chiếu, không phải sự thật."]
        lines += ["", "### Quy tắc tên người đầu câu (tùy chọn, mặc định tắt)", "",
                  "| Chế độ | Bị đánh dấu | Độ phủ (%) | Độ chính xác (%) |", "|---|---:|---:|---:|"]
        for col, label in (("flag", "Bỏ qua từ đầu câu (mặc định)"), ("flag_init", "Kiểm tra tên người đầu câu")):
            f = j[col]
            rec = 100 * j.loc[low, col].mean() if low.any() else float("nan")
            prec = 100 * (j.loc[f, "faithfulness"] <= 2).mean() if f.any() else float("nan")
            lines.append(f"| {label} | {int(f.sum()):,} | {_p(rec)} | {_p(prec)} |")
        lines += ["", "Chỉ nên bật `check_initial=True` khi độ chính xác của nó không thấp hơn rõ chế độ mặc định."]

    if human is not None and len(human):
        h = human.copy()
        h["id"] = h["id"].astype(str)
        h = h.merge(df[["system", "id", "flag"]], on=["system", "id"], how="inner")
        if len(h):
            tuned = Path(str(results_dir)).name == "long_v2"
            lines += ["", "## Đối chiếu với người chấm" + (" (tham khảo — bộ này đã dùng để chỉnh quy tắc)" if tuned
                                                          else " (độc lập — không dùng để chỉnh quy tắc)"), "",
                      "| | n | Trung thực TB (người) |", "|---|---:|---:|"]
            for flag, label in ((True, "Bị đánh dấu"), (False, "Không bị đánh dấu")):
                g = h[h["flag"] == flag]
                lines.append(f"| {label} | {len(g)} | {g['human_score'].mean():.2f} |")

    ex = df[df["flag"]].head(10)
    if len(ex):
        lines += ["", "## Ví dụ bị đánh dấu", "", "| Hệ thống | id | Không tìm thấy trong bài |", "|---|---|---|"]
        for _, r in ex.iterrows():
            lines.append(f"| `{r['system']}` | {r['id']} | {'; '.join(r['items']).replace('|', '/')} |")
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- #
# Lớp thứ hai: NER đầu câu + NLI (--semantic)
# --------------------------------------------------------------------------- #

LAYERS = (("str", "Chỉ lớp chuỗi"), ("ner", "Chuỗi + NER"), ("nli", "Chuỗi + NER + NLI"))


def load_tuning_items(human_eval_dir) -> "pd.DataFrame":  # noqa: F821
    """40 mục người chấm của results/long_v2/human_eval: văn bản gốc + bản tóm tắt lấy từ items.md (cách đọc giống
    tests/test_factcheck.py), điểm từ merged.csv."""
    import pandas as pd

    d = Path(human_eval_dir)
    text = (d / "items.md").read_text(encoding="utf-8")
    m = pd.read_csv(d / "merged.csv", encoding="utf-8-sig", dtype={"id": str})
    docs, summs = [], []
    for item in m["item_id"]:
        block = text[text.index(f"## {item}\n"):]
        block = block[: block.index("\n---")] if "\n---" in block else block
        doc, summ = block.split("**Bản tóm tắt cần chấm:**")
        doc = doc.split("**Văn bản gốc**:", 1)[-1]
        docs.append("\n".join(line[2:] if line.startswith("> ") else line for line in doc.splitlines()).strip())
        summs.append(summ.strip().split("\n")[0].lstrip("> "))
    m["document"], m["prediction"] = docs, summs
    return m


def compute_signals(df, checker, cache_path=None) -> "pd.DataFrame":  # noqa: F821
    """Thêm cột str_flag, str_items, ner_items, max_contra, contra (theo câu), sentences cho từng dòng (prediction,
    document). Lớp thứ hai chỉ chạy trên bản tóm tắt lớp chuỗi chưa đánh dấu (giống ``SemanticChecker.extend``: bản
    đã bị đánh dấu thì đằng nào cũng bị đánh dấu). Tín hiệu được cache theo (model, văn bản gốc, bản tóm tắt)."""
    import hashlib
    import json

    import pandas as pd

    from vnsum.data.preprocess import split_sentences
    from vnsum.factcheck import SourceIndex, check_summary

    fp = json.dumps(checker.fingerprint() | {"nli_threshold": None}, sort_keys=True, ensure_ascii=False)
    cache: dict[str, dict] = {}
    if cache_path is not None and Path(cache_path).exists():
        for line in Path(cache_path).read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                cache[r["key"]] = r
    fh = open(cache_path, "a", encoding="utf-8") if cache_path is not None else None
    rows = []
    try:
        for pred, doc in zip(df["prediction"], df["document"]):
            pred = str(pred) if pd.notna(pred) else ""
            src = SourceIndex(doc)
            fc = check_summary(pred, src, split_sentences) if pred.strip() else None
            str_items = [x for u in fc.unsupported for x in u] if fc else []
            row = {"str_flag": bool(str_items), "str_items": str_items, "ner_items": [], "contra": [],
                   "sentences": fc.sentences if fc else [], "max_contra": float("nan")}
            if fc and not str_items:
                key = hashlib.sha1("\x00".join((fp, doc, pred)).encode("utf-8")).hexdigest()
                if key not in cache:
                    sig = checker.analyze(fc.sentences, src)
                    cache[key] = {"key": key, "ner": [x for s in sig for x in s.ner_items],
                                  "contra": [s.contradiction for s in sig]}
                    if fh is not None:
                        fh.write(json.dumps(cache[key], ensure_ascii=False) + "\n")
                        fh.flush()
                c = cache[key]
                vals = [v for v in c["contra"] if v is not None]
                row.update(ner_items=c["ner"], contra=c["contra"], max_contra=max(vals) if vals else float("nan"))
            rows.append(row)
    finally:
        if fh is not None:
            fh.close()
    out = df.reset_index(drop=True).copy()
    sig = pd.DataFrame(rows)
    for col in sig.columns:
        out[col] = sig[col]
    return out


def layer_flags(df, threshold: float | None) -> "pd.DataFrame":  # noqa: F821
    out = df.copy()
    out["flag_str"] = out["str_flag"]
    out["flag_ner"] = out["str_flag"] | out["ner_items"].map(bool)
    nli = (out["max_contra"] >= threshold) if threshold is not None else False
    out["flag_nli"] = out["flag_ner"] | nli
    return out


def _ci(values, stats_cfg, ids=None, strata=None) -> str:
    import numpy as np

    from vnsum.eval.stats import bootstrap_mean_ci, cluster_ids

    v = np.asarray(values, dtype=float)
    if v.size == 0:
        return "—"
    kw = {}
    if ids is not None and str(stats_cfg.get("cluster", "article")) == "article":
        kw = {"clusters": cluster_ids(list(ids)), "strata": list(strata) if strata is not None else None}
    mean, lo, hi = bootstrap_mean_ci(100 * v, int(stats_cfg.get("bootstrap_samples", 1000)),
                                     float(stats_cfg.get("confidence", 0.95)), int(stats_cfg.get("seed", 42)), **kw)
    return f"{mean:.1f} [{lo:.1f}, {hi:.1f}]"


def build_semantic_report(tuning, validation, checker, stats_cfg, *, results_dir="results/main",
                          tuning_dir="results/long_v2/human_eval", cache_path=None):
    """(report_md, tuning_grid_df, validation_df). ``tuning``: DataFrame có document, prediction, human_score;
    ``validation``: per_sample có system, id, dataset, document, prediction, faithfulness."""
    import pandas as pd

    from vnsum.eval.stats import cluster_ids, paired_bootstrap
    from vnsum.semantic_check import THRESHOLD_GRID, select_threshold

    tun = compute_signals(tuning, checker, cache_path)
    already = (tun["str_flag"] | tun["ner_items"].map(bool)).tolist()
    sel = select_threshold([None if x != x else x for x in tun["max_contra"]], tun["human_score"].tolist(), already)
    thr = sel["threshold"]
    grid = pd.DataFrame(sel["grid"])

    val = layer_flags(compute_signals(validation, checker, cache_path), thr)
    conf = int(100 * float(stats_cfg.get("confidence", 0.95)))
    fpr = checker.fingerprint()
    lines = ["# Kiểm tra sự thật: lớp chuỗi + NER đầu câu + NLI cấp câu", "",
             "Sinh bởi `scripts/factcheck_report.py --semantic` từ dự đoán đã có (không sinh lại). Lớp thứ hai "
             "(`src/vnsum/semantic_check.py`) chỉ chạy trên bản tóm tắt lớp chuỗi chưa đánh dấu.", "",
             f"* NER: `{fpr.get('ner_model', ('—',))[0]}` — đánh dấu từ viết hoa đầu câu khi NER gán PER/ORG/LOC và "
             "thực thể không có trong bài.",
             f"* NLI: `{fpr.get('nli_model', ('—',))[0]}` — premise = top-{checker.top_k} câu gốc theo BM25; đánh dấu khi "
             "P(contradiction) ≥ ngưỡng.",
             f"* Phiên bản lớp thứ hai: {fpr['semantic_version']}.", "",
             f"## 1. Chọn ngưỡng NLI trên bộ chỉnh quy tắc (`{tuning_dir}`, {len(tun)} mục người chấm)", "",
             "Ràng buộc: NLI không được đánh dấu thêm mục nào người chấm ≥ 4; trong các ngưỡng thỏa, chọn ngưỡng bắt "
             "thêm nhiều mục ≤ 2 nhất (hòa: chọn ngưỡng cao hơn). Bộ này nhỏ "
             f"({int((tun['human_score'] <= 2).sum())} mục ≤ 2, {int((tun['human_score'] >= 4).sum())} mục ≥ 4) và đã "
             "dùng để chỉnh lớp chuỗi, nên số ở đây lạc quan.", "",
             "| Ngưỡng | Đánh dấu thêm | trong đó người ≤ 2 | người = 3 | người ≥ 4 |", "|---:|---:|---:|---:|---:|"]
    for r in sel["grid"]:
        mark = " **← chọn**" if r["threshold"] == thr else ""
        lines.append(f"| {r['threshold']:.2f}{mark} | {r['new_flags']} | {r['new_low']} | {r['new_mid']} | "
                     f"{r['new_good']} |")
    n_ner_t = int((~tun["str_flag"] & tun["ner_items"].map(bool)).sum())
    lines += ["", f"NER đầu câu (không có tham số chỉnh) đánh dấu thêm {n_ner_t} mục trên bộ này"
              + (": " + ", ".join(f"{i} (người {h})" for i, h, f, n in zip(tun["item_id"], tun["human_score"],
                                                                          tun["str_flag"], tun["ner_items"])
                                 if n and not f) if n_ner_t else "") + "."]
    if thr is None:
        lines += ["", "**Không ngưỡng nào thỏa ràng buộc → không chọn ngưỡng; cột NLI bên dưới = chuỗi + NER.**"]
    elif not any(r["new_low"] for r in sel["grid"] if r["threshold"] == thr):
        lines += ["", f"Ngưỡng {thr:.2f} không bắt thêm mục ≤ 2 nào trên bộ chỉnh: không có bằng chứng NLI giúp ích; "
                  "ngưỡng chỉ là mức thận trọng nhất của lưới."]

    j = val.dropna(subset=["faithfulness"]).copy()
    j["low"] = j["faithfulness"] <= 2
    lines += ["", f"## 2. Kiểm chứng độc lập: {len(j)} mục judge đã chấm (`{results_dir}`, ngưỡng cố định "
              f"{'—' if thr is None else f'{thr:.2f}'})", "",
              f"Độ chính xác = % bản bị đánh dấu mà judge chấm ≤ 2; độ phủ = % bản judge chấm ≤ 2 bị đánh dấu. CI {conf}% "
              "bootstrap theo bài gốc, phân tầng theo dataset (như `src/vnsum/eval/stats.py`). Judge có thể sai; đây là "
              "đối chiếu, không phải sự thật.", "",
              f"Mức nền: judge ≤ 2 ở {100 * j['low'].mean():.1f}% trong {len(j)} mục.", "",
              f"| Tổ hợp | Bị đánh dấu | Độ chính xác % [CI {conf}%] | Độ phủ % [CI {conf}%] | Faithfulness TB (bị đánh dấu) |",
              "|---|---:|---:|---:|---:|"]
    low = j[j["low"]]
    for key, label in LAYERS:
        f = j[j[f"flag_{key}"]]
        lines.append(f"| {label} | {len(f)} | {_ci(f['low'], stats_cfg, f['id'], f['dataset'])} | "
                     f"{_ci(low[f'flag_{key}'], stats_cfg, low['id'], low['dataset'])} | "
                     f"{f['faithfulness'].mean():.2f} |" if len(f) else f"| {label} | 0 | — | 0.0 | — |")
    lines += ["", "### Chỉ phần đánh dấu THÊM của mỗi lớp (quyết định có nên bật, vì `drop` xóa câu)", "",
              f"| Lớp thêm | Đánh dấu thêm | Judge ≤ 2 trong phần thêm % [CI {conf}%] | Hiệu độ phủ (điểm %) [CI {conf}%] |",
              "|---|---:|---:|---:|"]
    nb, cf, sd = int(stats_cfg.get("bootstrap_samples", 1000)), float(stats_cfg.get("confidence", 0.95)),         int(stats_cfg.get("seed", 42))
    clus = {"clusters": cluster_ids(list(low["id"])), "strata": list(low["dataset"])}         if str(stats_cfg.get("cluster", "article")) == "article" else {}
    for prev, key, label in (("str", "ner", "NER (so với chỉ chuỗi)"), ("ner", "nli", "NLI (so với chuỗi + NER)")):
        add = j[j[f"flag_{key}"] & ~j[f"flag_{prev}"]]
        d = paired_bootstrap(100 * low[f"flag_{key}"].astype(float).to_numpy(),
                             100 * low[f"flag_{prev}"].astype(float).to_numpy(), nb, cf, sd, **clus)
        lines.append(f"| {label} | {len(add)} | {_ci(add['low'], stats_cfg, add['id'], add['dataset'])} | "
                     f"{d['diff']:+.1f} [{d['ci_low']:+.1f}, {d['ci_high']:+.1f}] |")

    lines += ["", "## 3. Tỷ lệ bị đánh dấu theo hệ thống (toàn bộ dự đoán, % [CI])", "",
              "| Hệ thống | n | " + " | ".join(lab for _, lab in LAYERS) + " |", "|---|---:|" + "---:|" * len(LAYERS)]
    for system, g in val.groupby("system", sort=False):
        lines.append(f"| `{system}` | {len(g):,} | " + " | ".join(
            _ci(g[f"flag_{k}"], stats_cfg, g["id"], g["dataset"]) for k, _ in LAYERS) + " |")

    if "lead3" in set(val["system"]):
        g = val[val["system"] == "lead3"]
        fp_ner, fp_nli = int((g["flag_ner"] & ~g["flag_str"]).sum()), int((g["flag_nli"] & ~g["flag_ner"]).sum())
        lines += ["", f"Lead-3 chép nguyên câu gốc nên không thể mâu thuẫn với bài: mọi bản Lead-3 lớp thứ hai đánh dấu "
                  f"là **báo nhầm chắc chắn** — NER {fp_ner}, NLI {fp_nli} trên {len(g):,} bản (mức báo nhầm tối thiểu, "
                  "đo không cần judge)."]
    lines += ["", "## 4. Độ nhạy theo ngưỡng trên tập kiểm chứng (CHỈ THAM KHẢO — không dùng để chọn ngưỡng)", "",
              "| Ngưỡng | Bị đánh dấu (chuỗi + NER + NLI) | Độ chính xác % | Độ phủ % |", "|---:|---:|---:|---:|"]
    for t in THRESHOLD_GRID:
        f = j["flag_ner"] | (j["max_contra"] >= t)
        prec = 100 * j.loc[f, "low"].mean() if f.any() else float("nan")
        lines.append(f"| {t:.2f} | {int(f.sum())} | {_p(prec)} | {_p(100 * f[j['low']].mean())} |")

    ex = j[j["flag_nli"] & ~j["flag_str"]].sort_values("faithfulness").head(12)
    if len(ex):
        lines += ["", "## 5. Ví dụ lớp thứ hai đánh dấu (judge đã chấm)", "",
                  "| Hệ thống | id | Judge | Lớp | Câu / mục |", "|---|---|---:|---|---|"]
        for _, r in ex.iterrows():
            if r["ner_items"]:
                what, layer = "; ".join(r["ner_items"]), "NER"
            else:
                k = max(range(len(r["contra"])), key=lambda i: -1 if r["contra"][i] is None else r["contra"][i])
                what, layer = f"{r['sentences'][k]} (P={r['contra'][k]:.2f})", "NLI"
            lines.append(f"| `{r['system']}` | {r['id']} | {r['faithfulness']:.0f} | {layer} | "
                         f"{what.replace('|', '/')[:220]} |")
    keep = ["system", "id", "dataset", "faithfulness", "str_flag", "flag_ner", "flag_nli", "max_contra"]
    vdf = val[[c for c in keep if c in val.columns]].copy()
    vdf["ner_items"] = val["ner_items"].map("; ".join)
    return "\n".join(lines) + "\n", grid, vdf


def _make_checker(sem_cfg: dict):
    """Bật CẢ HAI lớp để đo (bất kể enabled trong config); ngưỡng do báo cáo chọn."""
    from vnsum.semantic_check import load_semantic_checker

    cfg = {"ner": {**(sem_cfg.get("ner") or {}), "enabled": True},
           "nli": {**(sem_cfg.get("nli") or {}), "enabled": True, "threshold": 0.99}}
    return load_semantic_checker(cfg)


def main_semantic(args, documents, per_sample, eval_cfg) -> int:
    import yaml

    sem_cfg = yaml.safe_load(Path(args.semantic).read_text(encoding="utf-8")) or {}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tuning = load_tuning_items(args.tuning_dir)
    df = per_sample.copy()
    df["id"] = df["id"].astype(str)
    df["document"] = df["id"].map(documents).fillna("")
    df = df[df["document"] != ""]
    if args.judged_only:
        df = df.dropna(subset=["faithfulness"])
    checker = _make_checker(sem_cfg)
    report, grid, vdf = build_semantic_report(tuning, df, checker, eval_cfg.get("stats", {}) or {},
                                              results_dir=str(args.results_dir), tuning_dir=str(args.tuning_dir),
                                              cache_path=out / "signals.jsonl")
    (out / "report.md").write_text(report, encoding="utf-8")
    grid.to_csv(out / "tuning.csv", index=False, encoding="utf-8-sig")
    vdf.to_csv(out / "validation.csv", index=False, encoding="utf-8-sig")
    print(report)
    print(f"Đã ghi: {out / 'report.md'}")
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True)
    p.add_argument("--results_dir", default="results/main")
    p.add_argument("--semantic", default=None, help="config lớp thứ hai (configs/factcheck_semantic.yaml)")
    p.add_argument("--out", default="results/factcheck_semantic", help="thư mục ghi báo cáo lớp thứ hai")
    p.add_argument("--tuning_dir", default="results/long_v2/human_eval", help="bộ chỉnh ngưỡng NLI")
    p.add_argument("--judged_only", action="store_true", help="chỉ chạy model trên mục judge đã chấm (bỏ mục 3)")
    args = p.parse_args(argv)
    if args.semantic and Path(args.out).resolve() == Path(args.results_dir).resolve():
        p.error("--out phải khác --results_dir (không ghi đè kết quả có sẵn)")

    import pandas as pd

    from vnsum.eval.config import load_eval_config
    from vnsum.eval.dataset import load_eval_set

    results = Path(args.results_dir)
    per_sample = pd.read_csv(results / "per_sample.csv", encoding="utf-8-sig", dtype={"id": str})
    eval_cfg = load_eval_config(args.config)
    eval_df = load_eval_set(eval_cfg)
    documents = dict(zip(eval_df["id"].astype(str), eval_df["document"].fillna("")))
    if args.semantic:
        return main_semantic(args, documents, per_sample, eval_cfg)
    merged = results / "human_eval" / "merged.csv"
    human = pd.read_csv(merged, encoding="utf-8-sig", dtype={"id": str}) if merged.exists() else None
    report = build_report(per_sample, documents, human, results)
    out = results / "factcheck.md"
    out.write_text(report, encoding="utf-8")
    print(report)
    print(f"Đã ghi: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
