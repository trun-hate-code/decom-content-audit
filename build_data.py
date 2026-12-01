"""
build_data.py
Đọc output/articles.csv (do decom_scraper.py tạo ra), tính điểm SEO/AEO/GEO,
gợi ý liên kết nội bộ bằng độ tương đồng TF-IDF, rồi xuất data.json cho dashboard.

Cách chạy:
    python decom_scraper.py      # tạo output/articles.csv
    python build_data.py         # đọc output/articles.csv, tạo data.json
"""

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

SRC = sys.argv[1] if len(sys.argv) > 1 else "output/articles.csv"
OUT = sys.argv[2] if len(sys.argv) > 2 else "data.json"

if not Path(SRC).exists():
    print(f"[!] Không tìm thấy {SRC}. Hãy chạy decom_scraper.py trước.")
    sys.exit(1)

df = pd.read_csv(SRC)
if len(df) == 0:
    print("[!] File CSV không có dòng nào, dừng lại.")
    sys.exit(1)


# --- Trích ngày đăng thật từ content ---
def extract_date(txt):
    m = re.search(r"Ngày đăng:\s*([\d:]+ \d{2}/\d{2}/\d{4})", str(txt))
    return m.group(1) if m else None


df["parsed_date_raw"] = df["content"].apply(extract_date)
df["parsed_date"] = pd.to_datetime(df["parsed_date_raw"], format="%H:%M %d/%m/%Y", errors="coerce")


def extract_views(txt):
    m = re.search(r"Lượt xem:\s*(\d+)", str(txt))
    return int(m.group(1)) if m else None


df["views"] = df["content"].apply(extract_views)
df["meta_len"] = df["meta_description"].astype(str).str.len()
df["has_heading"] = df["h2_h3_h4_count"] > 0
df["question_title"] = df["title_tag"].astype(str).str.strip().str.endswith("?")
df["alt_ratio_missing"] = np.where(df["images"] > 0, df["images_without_alt"] / df["images"], 0)

# --- TF-IDF + similarity để gợi ý liên kết nội bộ ---
VN_STOP = set(
    """
là và của có cho các một những trong đến từ với khi đã sẽ được này đó nên vì nếu như
để trên dưới ra vào theo về không còn thì mà hay hoặc cũng rất nhiều ít hơn nữa lại
nhé nhá ạ nhỉ thôi chỉ cả mỗi mọi ai gì nào sao bao giờ bạn mình tôi họ chúng ta
người việc điều cách thế này đây kia ấy nó họ anh chị em quý
""".split()
)


def norm_text(s):
    s = str(s).lower()
    s = re.sub(r"ngày đăng:.*", " ", s)
    s = re.sub(r"lượt xem:.*", " ", s)
    s = re.sub(
        r"[^0-9a-zàáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđ\s]",
        " ",
        s,
    )
    return s


texts = df["content"].apply(norm_text).tolist()
N = len(df)
max_feat = min(4000, max(50, N * 20))
vec = TfidfVectorizer(max_features=max_feat, stop_words=list(VN_STOP), token_pattern=r"(?u)\b\w\w+\b")
X = vec.fit_transform(texts)
sim = cosine_similarity(X)
terms = np.array(vec.get_feature_names_out())


def top_keywords(row_idx, n=6):
    row = X[row_idx].toarray().ravel()
    idx = row.argsort()[::-1][:n]
    idx = [i for i in idx if row[i] > 0]
    return [terms[i] for i in idx]


SIM_THRESHOLD = 0.10
related_all = []
for i in range(N):
    sims = sim[i].copy()
    sims[i] = -1
    order = sims.argsort()[::-1][:5]
    rel = [{"idx": int(j), "similarity": round(float(sims[j]), 3)} for j in order if sims[j] >= SIM_THRESHOLD]
    related_all.append(rel)


# --- Điểm SEO / AEO / GEO ---
def score_row(r):
    has_h = bool(r["has_heading"])
    title_len = r["title_length"]
    meta_len = r["meta_len"]
    internal = r["internal_links"]
    external = r["external_links"]
    wc = r["word_count"]
    imgs = r["images"]
    missing_ratio = r["alt_ratio_missing"]
    listc = r["list_count"]
    qtitle = bool(r["question_title"])

    seo = 0
    seo += 25 if has_h else 0
    seo += 20 if 40 <= title_len <= 65 else 10
    seo += 20 if 50 <= meta_len <= 160 else 10
    seo += 20 if internal >= 1 else 0
    seo += 15 if (imgs == 0 or missing_ratio <= 0.3) else 0

    aeo = 0
    aeo += 30 if has_h else 0
    aeo += 25 if qtitle else 10
    aeo += 25 if listc >= 1 else 0
    aeo += 20 if wc >= 300 else 10

    geo = 0
    geo += 30 if external >= 1 else 0
    geo += 30 if wc >= 600 else (18 if wc >= 300 else 8)
    geo += 20 if has_h else 0
    geo += 20 if len(related_all[r.name]) >= 1 else 5

    total = round((seo + aeo + geo) / 3)
    return pd.Series({"score_seo": seo, "score_aeo": aeo, "score_geo": geo, "score_total": total})


scores = df.apply(score_row, axis=1)
df = pd.concat([df, scores], axis=1)


def issues_for(r):
    out = []
    if not r["has_heading"]:
        out.append("Không có thẻ heading (H2/H3/H4) ngữ nghĩa cho các đề mục")
    if r["internal_links"] == 0:
        out.append("Không có liên kết nội bộ nào tới bài khác")
    if r["external_links"] == 0:
        out.append("Không có liên kết ra nguồn ngoài để tăng độ tin cậy")
    if r["images"] > 0 and r["alt_ratio_missing"] > 0.3:
        out.append(f"{r['images_without_alt']}/{r['images']} ảnh thiếu alt text")
    if r["word_count"] < 300:
        out.append("Nội dung khá ngắn (<300 từ), khó thể hiện chiều sâu chủ đề")
    if not (50 <= r["meta_len"] <= 160):
        out.append("Meta description quá ngắn hoặc quá dài so với khuyến nghị 50-160 ký tự")
    schema = r.get("schema_types")
    if pd.isna(schema) or schema in ("", "LocalBusiness"):
        out.append("Chưa có schema Article/BlogPosting/FAQPage riêng cho bài viết")
    return out


df["issues"] = df.apply(issues_for, axis=1)

articles = []
for i, r in df.iterrows():
    rel = []
    for rr in related_all[i]:
        j = rr["idx"]
        rel.append(
            {
                "url": df.loc[j, "url"],
                "title": df.loc[j, "title_tag"],
                "similarity": rr["similarity"],
            }
        )
    articles.append(
        {
            "id": int(i),
            "url": r["url"],
            "title": r["title_tag"],
            "word_count": int(r["word_count"]),
            "has_heading": bool(r["has_heading"]),
            "heading_count": int(r["h2_h3_h4_count"]),
            "question_title": bool(r["question_title"]),
            "internal_links": int(r["internal_links"]),
            "external_links": int(r["external_links"]),
            "images": int(r["images"]),
            "images_without_alt": int(r["images_without_alt"]),
            "list_count": int(r["list_count"]),
            "table_count": int(r["table_count"]),
            "meta_len": int(r["meta_len"]),
            "published": r["parsed_date"].isoformat() if pd.notna(r["parsed_date"]) else None,
            "views": None if pd.isna(r["views"]) else int(r["views"]),
            "score_seo": int(r["score_seo"]),
            "score_aeo": int(r["score_aeo"]),
            "score_geo": int(r["score_geo"]),
            "score_total": int(r["score_total"]),
            "issues": r["issues"],
            "keywords": top_keywords(i),
            "related": rel,
        }
    )

pub_counts = df["parsed_date"].dt.date.value_counts().sort_index()
wc_labels = ["<=250", "251-400", "401-600", "601-1000", "1001-2000", ">2000"]
score_labels = ["0-39 (Yếu)", "40-59 (Trung bình)", "60-79 (Khá)", "80-100 (Tốt)"]

summary = {
    "n_articles": int(N),
    "generated_at": pd.Timestamp.now("UTC").isoformat(),
    "pct_has_heading": round(100 * df["has_heading"].mean(), 1),
    "pct_question_title": round(100 * df["question_title"].mean(), 1),
    "avg_word_count": round(df["word_count"].mean(), 1),
    "median_word_count": round(df["word_count"].median(), 1),
    "avg_internal_links": round(df["internal_links"].mean(), 2),
    "avg_external_links": round(df["external_links"].mean(), 2),
    "pct_zero_internal": round(100 * (df["internal_links"] == 0).mean(), 1),
    "pct_zero_external": round(100 * (df["external_links"] == 0).mean(), 1),
    "total_images": int(df["images"].sum()),
    "total_images_no_alt": int(df["images_without_alt"].sum()),
    "avg_score_seo": round(df["score_seo"].mean(), 1),
    "avg_score_aeo": round(df["score_aeo"].mean(), 1),
    "avg_score_geo": round(df["score_geo"].mean(), 1),
    "avg_score_total": round(df["score_total"].mean(), 1),
    "publish_dates": [str(d) for d in pub_counts.index],
    "publish_counts": [int(c) for c in pub_counts.values],
    "word_count_bins": {
        "labels": wc_labels,
        "counts": [
            int(x)
            for x in pd.cut(df["word_count"], bins=[0, 250, 400, 600, 1000, 2000, 10**9], labels=wc_labels)
            .value_counts()
            .reindex(wc_labels)
            .fillna(0)
            .values
        ],
    },
    "score_bins": {
        "labels": score_labels,
        "counts": [
            int(x)
            for x in pd.cut(df["score_total"], bins=[-1, 39, 59, 79, 100], labels=score_labels)
            .value_counts()
            .reindex(score_labels)
            .fillna(0)
            .values
        ],
    },
}

pair_seen = set()
pairs = []
for i in range(N):
    for rr in related_all[i]:
        j = rr["idx"]
        key = tuple(sorted((i, j)))
        if key in pair_seen:
            continue
        pair_seen.add(key)
        pairs.append(
            {
                "a_url": df.loc[i, "url"],
                "a_title": df.loc[i, "title_tag"],
                "b_url": df.loc[j, "url"],
                "b_title": df.loc[j, "title_tag"],
                "similarity": rr["similarity"],
            }
        )
pairs.sort(key=lambda x: -x["similarity"])
top_pairs = pairs[:30]

out = {"summary": summary, "articles": articles, "suggested_pairs": top_pairs}
Path(OUT).write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
print(f"Đã ghi {OUT} ({len(articles)} bài, {Path(OUT).stat().st_size/1024:.1f} KB)")
