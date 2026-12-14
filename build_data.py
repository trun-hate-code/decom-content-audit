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


# --- Phân cụm chủ đề (KMeans trên TF-IDF riêng, có unigram+bigram) ---
# Chạy lại mỗi ngày cùng với build_data.py để dữ liệu cụm luôn khớp với nội dung mới nhất,
# thay vì một file data.json "đông cứng" ở một thời điểm.
from sklearn.cluster import KMeans  # noqa: E402

N_CLUSTERS = min(10, max(2, N // 8))  # tự co lại nếu số bài giảm nhiều, tránh cụm rỗng

vec_cluster = TfidfVectorizer(
    max_features=max_feat, stop_words=list(VN_STOP), token_pattern=r"(?u)\b\w\w+\b", ngram_range=(1, 2), min_df=2
)
Xc = vec_cluster.fit_transform(texts)
terms_cluster = np.array(vec_cluster.get_feature_names_out())

km = KMeans(n_clusters=N_CLUSTERS, random_state=42, n_init=10)
cluster_labels_raw = km.fit_predict(Xc)

# Các chủ đề đã biết của decom.vn (đặt tên + từ khóa đặc trưng thủ công từ lần rà soát đầu).
# Mỗi lần chạy, cụm KMeans mới được khớp vào đúng tên chủ đề theo từ khóa trọng tâm của nó
# (không gán cứng theo chỉ số cụm, vì KMeans không đảm bảo thứ tự cụm giống nhau giữa các lần chạy).
CANONICAL_TOPICS = [
    ("Chính sách & affiliate TikTok Shop", ["chính sách", "affiliate", "tiktok shop", "hoa hồng", "đơn hàng"], "#2e86de"),
    ("Studio quay video & livestream", ["studio", "quay video", "livestream", "oneshot", "quay tại", "buổi quay"], "#8854d0"),
    ("Lợi ích & quy trình gia nhập Decom MCN", ["quyền lợi", "gia nhập", "tham gia", "lộ trình", "mcn là gì"], "#4834d4"),
    ("Cộng đồng KOC & hệ sinh thái Decom", ["cộng đồng", "hệ sinh thái", "kết nối creator", "vén màn"], "#20bf6b"),
    ("Hợp tác nhãn hàng & hoa hồng", ["hợp tác", "nhãn hàng", "brand", "ký kết hợp tác"], "#f7b731"),
    ("Box Store & trải nghiệm sản phẩm", ["box store", "trải nghiệm", "dùng thử", "quan sát sản phẩm"], "#eb3b5a"),
    ("Kháng nghị & vi phạm nội dung TikTok Shop", ["kháng nghị", "vi phạm", "gỡ video", "report", "vi phạm nội dung"], "#0fb9b1"),
    ("Tính năng Ẩn Giá trong LIVE", ["ẩn giá", "giá live", "ẩn giá trong", "chủ phòng"], "#fa8231"),
    ("Pháp luật & quy định thương mại điện tử", ["pháp luật", "quy định", "thương mại điện tử", "nghị định", "quảng cáo"], "#4b6584"),
    ("Xây dựng niềm tin khi review", ["niềm tin", "review", "chân thực", "chọn sản phẩm"], "#a55eea"),
    ("Hướng dẫn KOC mới & kỹ năng làm video", ["koc mới", "kỹ năng", "rèn kỹ năng", "mới bắt đầu", "chọn ngách"], "#26de81"),
]
FALLBACK_COLORS = ["#778beb", "#f8a5c2", "#63cdda", "#cf6a87", "#596275", "#574b90"]


def cluster_top_terms(cluster_idx, n=25):
    centroid = km.cluster_centers_[cluster_idx]
    top_idx = centroid.argsort()[::-1][:n]
    return [terms_cluster[i] for i in top_idx]


# Tập hợp mọi TỪ ĐƠN (không chỉ cụm từ nguyên) xuất hiện trong top-term của mỗi cụm, vì TF-IDF
# bigram đôi khi không lọt top-N dù cả 2 từ đơn đều có mặt (ví dụ "vi" và "phạm" tách rời nhau).
cluster_word_set = {
    c: set(w for term in cluster_top_terms(c) for w in term.split()) for c in range(N_CLUSTERS)
}

# Ghép từng cụm KMeans với chủ đề đã biết có nhiều từ khóa trùng nhất (greedy, điểm cao ghép trước).
# Một "marker" (có thể nhiều từ, vd "vi phạm") tính là khớp nếu toàn bộ các từ của nó đều có mặt
# trong tập từ của cụm, không cần đứng liền kề trong danh sách top-term.
scores = []
for c in range(N_CLUSTERS):
    for ti, (label, markers, color) in enumerate(CANONICAL_TOPICS):
        score = sum(1 for m in markers if all(w in cluster_word_set[c] for w in m.split()))
        if score > 0:
            scores.append((score, c, ti))
scores.sort(key=lambda x: -x[0])

cluster_label_map, cluster_color_map = {}, {}
used_topics = set()
for score, c, ti in scores:
    if c in cluster_label_map or ti in used_topics:
        continue
    cluster_label_map[c] = CANONICAL_TOPICS[ti][0]
    cluster_color_map[c] = CANONICAL_TOPICS[ti][2]
    used_topics.add(ti)

fallback_i = 0
for c in range(N_CLUSTERS):
    if c not in cluster_label_map:
        top3 = cluster_top_terms(c, n=3)
        cluster_label_map[c] = " · ".join(t.title() for t in top3)
        cluster_color_map[c] = FALLBACK_COLORS[fallback_i % len(FALLBACK_COLORS)]
        fallback_i += 1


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
            "cluster_id": int(cluster_labels_raw[i]),
            "cluster_label": cluster_label_map[int(cluster_labels_raw[i])],
        }
    )

cluster_counts = pd.Series(cluster_labels_raw).value_counts().to_dict()
clusters = [
    {
        "id": c,
        "label": cluster_label_map[c],
        "color": cluster_color_map[c],
        "count": int(cluster_counts.get(c, 0)),
    }
    for c in range(N_CLUSTERS)
]
clusters.sort(key=lambda x: -x["count"])

# --- Tổng quan liên kết GIỮA CÁC CỤM (không chỉ giữa từng cặp bài) ---
# Với mỗi cặp cụm (A, B) có ít nhất 1 cặp bài tương đồng >= SIM_THRESHOLD, gom lại:
# số cặp bài, độ tương đồng trung bình/cao nhất, và các từ khóa chung nổi bật nhất của
# các cặp bài đang kết nối 2 cụm đó (dùng để giải thích "vì sao nên liên kết").
pair_bucket = {}  # (cid_a, cid_b) sorted -> list of (sim, i, j)
for i in range(N):
    ci = int(cluster_labels_raw[i])
    for rr in related_all[i]:
        j = rr["idx"]
        cj = int(cluster_labels_raw[j])
        key = tuple(sorted((ci, cj)))
        pair_bucket.setdefault(key, []).append((rr["similarity"], i, j))

def top_keywords_phrase(row_idx, n=8):
    # Giống top_keywords nhưng dùng vector có cả cụm 2 từ (Xc), để từ khóa chung giữa 2 cụm
    # đọc được thành cụm nghĩa ("sản phẩm") thay vì tách rời từng âm tiết ("sản", "phẩm").
    row = Xc[row_idx].toarray().ravel()
    idx = row.argsort()[::-1][:n]
    idx = [i for i in idx if row[i] > 0]
    return [terms_cluster[i] for i in idx]


cluster_links = []
for (ca, cb), items in pair_bucket.items():
    items.sort(key=lambda x: -x[0])
    sims = [it[0] for it in items]
    # từ khóa chung: gộp keyword của các bài tham gia liên kết, lấy phổ biến nhất
    kw_count = {}
    seen_pairs = set()
    for sim_v, i, j in items:
        pk = tuple(sorted((i, j)))
        if pk in seen_pairs:
            continue
        seen_pairs.add(pk)
        for kw in set(top_keywords_phrase(i, 10)) & set(top_keywords_phrase(j, 10)):
            if len(kw) < 4:  # bỏ âm tiết đơn lẻ còn sót (vd "vi", "số")
                continue
            kw_count[kw] = kw_count.get(kw, 0) + 1
    shared_keywords = [k for k, _ in sorted(kw_count.items(), key=lambda x: -x[1])[:5]]
    best_i, best_j = items[0][1], items[0][2]
    cluster_links.append(
        {
            "cluster_a": ca,
            "cluster_b": cb,
            "is_internal": ca == cb,
            "pair_count": len(seen_pairs),
            "avg_similarity": round(float(np.mean(sims)), 3),
            "max_similarity": round(float(sims[0]), 3),
            "shared_keywords": shared_keywords,
            "example_pair": {
                "a_url": df.loc[best_i, "url"],
                "a_title": df.loc[best_i, "title_tag"],
                "b_url": df.loc[best_j, "url"],
                "b_title": df.loc[best_j, "title_tag"],
                "similarity": round(float(items[0][0]), 3),
            },
        }
    )
# Ưu tiên hiển thị liên kết GIỮA các cụm khác nhau trước (insight mới hơn), xếp theo số cặp bài
# rồi đến độ tương đồng trung bình.
cluster_links.sort(key=lambda x: (x["is_internal"], -x["pair_count"], -x["avg_similarity"]))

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

out = {
    "summary": summary,
    "articles": articles,
    "suggested_pairs": top_pairs,
    "clusters": clusters,
    "cluster_links": cluster_links,
}
Path(OUT).write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
print(f"Đã ghi {OUT} ({len(articles)} bài, {Path(OUT).stat().st_size/1024:.1f} KB)")
