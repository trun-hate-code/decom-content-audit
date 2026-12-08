"""
decom_scraper.py
Thu thập bài viết từ trang tin tức để phân tích SEO / AEO / GEO.

Cách chạy:
    pip install requests beautifulsoup4 lxml
    python decom_scraper.py

Kết quả nằm trong thư mục output/:
    output/articles.csv   - bảng dữ liệu (mở được bằng Excel)
    output/html/*.html    - bản HTML gốc từng bài (để kiểm tra schema, thẻ meta)
"""

import csv
import json
import re
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from urllib.parse import urldefrag, urljoin, urlparse
from urllib.robotparser import RobotFileParser

import requests
import urllib3
from bs4 import BeautifulSoup

# ===================== CẤU HÌNH (chỉnh ở đây) =====================
BASE = "https://decom.vn"

# Chọn nguồn lấy danh sách link:
#   "sitemap"  -> đọc sitemap.xml (sitemap index), tự mở các sitemap con khớp
#                 SITEMAP_CATEGORIES bên dưới để lấy URL bài viết kèm ngày cập nhật.
#                 (Khuyên dùng - sitemap.xml của decom.vn trỏ tới sitemap-news.xml,
#                 sitemap-article.xml, sitemap-about.xml, sitemap-contact.xml.)
#   "listing"  -> dò qua các trang /tin-tuc?page=1,2,3... (dùng khi không có sitemap)
LINK_SOURCE = "sitemap"

SITEMAP_URL = BASE + "/sitemap.xml"

# Chỉ lấy các sitemap con có tên chứa 1 trong các từ khóa dưới đây.
# Theo sitemap.xml của decom.vn: sitemap-news.xml và sitemap-article.xml là 2 sitemap
# chứa bài viết/tin tức. sitemap-about.xml, sitemap-contact.xml là trang giới thiệu/liên hệ, bỏ qua.
# Mở https://decom.vn/sitemap.xml để xem tên các sitemap con thật, rồi chỉnh lại danh sách này.
SITEMAP_CATEGORIES = ["news", "article"]

LIST_URL = BASE + "/tin-tuc?page={page}"   # {page} sẽ được thay bằng 1, 2, 3...
MAX_PAGES = 20                             # số trang danh sách tối đa sẽ duyệt (chỉ dùng khi LINK_SOURCE = "listing")

# Mẫu URL của một BÀI VIẾT, chỉ dùng khi LINK_SOURCE = "listing" để lọc link trong
# trang danh sách. Khi LINK_SOURCE = "sitemap", sitemap con đã tự phân loại nên
# KHÔNG cần mẫu này; để None nếu muốn tắt lọc.
ARTICLE_URL_RE = re.compile(r"^https://decom\.vn/[a-z0-9]+(?:-[a-z0-9]+){3,}/?$")

# Kiểm tra chứng chỉ SSL. Để False CHỈ KHI website báo "Không bảo mật" / lỗi chứng chỉ
# và bạn chỉ đọc nội dung công khai (không đăng nhập, không gửi mật khẩu).
# decom.vn hiện có chứng chỉ SSL đã hết hạn (xác nhận lại 2026-12-08), nên để False.
VERIFY_SSL = False

# CSS selector của khung nội dung bài viết, ví dụ "div.post-content".
# Để rỗng thì script tự đoán (thẻ <article>, <main>, hoặc <body>).
CONTENT_SELECTOR = ""

DELAY = 2.0      # giây nghỉ giữa các yêu cầu, giữ lịch sự với máy chủ
TIMEOUT = 20     # giây chờ tối đa mỗi yêu cầu
USER_AGENT = (
    "Mozilla/5.0 (compatible; InternshipResearchBot/1.0; "
    "muc dich: bao cao thuc tap; lien he: EMAIL_CUA_BAN)"
)
OUT_DIR = Path("output")
# ==================================================================


def make_session():
    s = requests.Session()
    s.headers.update({"User-Agent": USER_AGENT, "Accept-Language": "vi,en;q=0.8"})
    s.verify = VERIFY_SSL
    if not VERIFY_SSL:
        urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
        print("[!] Đang TẮT kiểm tra chứng chỉ SSL (VERIFY_SSL = False).")
    return s


def load_robots(session):
    """Đọc robots.txt. Trả về None nếu không đọc được."""
    url = BASE + "/robots.txt"
    rp = RobotFileParser()
    try:
        r = session.get(url, timeout=TIMEOUT)
    except requests.RequestException as e:
        print(f"[!] Không đọc được robots.txt ({e}).")
        print(f"    Hãy tự mở {url} trên trình duyệt để kiểm tra.")
        return None
    if r.status_code == 200:
        rp.parse(r.text.splitlines())
        return rp
    if r.status_code in (404, 410):
        rp.parse([])  # không có robots.txt = không hạn chế
        return rp
    print(f"[!] robots.txt trả về mã {r.status_code}.")
    return None


def allowed(rp, url):
    return True if rp is None else rp.can_fetch(USER_AGENT, url)


def fetch(session, url, retries=3):
    for i in range(retries):
        try:
            r = session.get(url, timeout=TIMEOUT)
            if r.status_code == 200:
                r.encoding = "utf-8"
                return r.text
            print(f"  [{r.status_code}] {url}")
            if r.status_code in (403, 404):
                return None
        except requests.RequestException as e:
            print(f"  [lỗi] {url}: {e}")
        time.sleep(DELAY * (i + 1))
    return None


def _strip_ns(tag):
    """Bỏ phần namespace '{...}' trước tên thẻ XML, ví dụ '{...}url' -> 'url'."""
    return tag.split("}", 1)[-1] if "}" in tag else tag


def parse_sitemap_xml(xml_text):
    """Phân tích 1 file sitemap XML.

    Trả về (loai, danh_sach) trong đó:
      loai = "sitemapindex" (file trỏ tới các sitemap con) hoặc "urlset" (file chứa URL thật)
      danh_sach = list các dict, mỗi dict có key 'loc' và 'lastmod' (nếu có)
    """
    root = ET.fromstring(xml_text)
    kind = _strip_ns(root.tag)
    items = []
    for child in root:
        if _strip_ns(child.tag) not in ("sitemap", "url"):
            continue
        item = {}
        for sub in child:
            item[_strip_ns(sub.tag)] = (sub.text or "").strip()
        if item.get("loc"):
            items.append(item)
    return kind, items


def extract_matching_links(html, page_url):
    """Lấy mọi href trong trang HTML khớp với ARTICLE_URL_RE (dùng cho LINK_SOURCE='listing')."""
    soup = BeautifulSoup(html, "lxml")
    links = set()
    for a in soup.find_all("a", href=True):
        link = urldefrag(urljoin(page_url, a["href"]))[0]
        if ARTICLE_URL_RE is None or ARTICLE_URL_RE.match(link):
            links.add(link)
    return links


def collect_links_from_sitemap(session, rp):
    """Đọc sitemap.xml (sitemap index), mở các sitemap con khớp SITEMAP_CATEGORIES,
    gom toàn bộ URL bài viết kèm ngày lastmod.

    Trả về dict {url: lastmod}.
    """
    if not allowed(rp, SITEMAP_URL):
        print(f"[robots.txt không cho phép] {SITEMAP_URL}")
        return {}
    xml_text = fetch(session, SITEMAP_URL)
    if not xml_text:
        print(f"Không tải được {SITEMAP_URL}")
        return {}

    try:
        kind, items = parse_sitemap_xml(xml_text)
    except ET.ParseError as e:
        print(f"[!] Không đọc được XML ({e}). Kiểm tra lại SITEMAP_URL có đúng là file .xml không.")
        return {}

    url_lastmod = {}

    if kind == "urlset":
        # sitemap.xml đã là danh sách URL trực tiếp, không phải sitemap index
        for item in items:
            url_lastmod[item["loc"]] = item.get("lastmod", "")
        print(f"sitemap.xml là urlset: lấy được {len(url_lastmod)} URL trực tiếp")
        return url_lastmod

    if kind != "sitemapindex":
        print(f"[!] Thẻ gốc lạ trong sitemap.xml: <{kind}>. Kiểm tra lại file.")
        return {}

    children = [it["loc"] for it in items]
    chosen = [u for u in children if not SITEMAP_CATEGORIES or any(c in u for c in SITEMAP_CATEGORIES)]
    print(f"sitemap.xml: {len(children)} sitemap con, chọn {len(chosen)} khớp {SITEMAP_CATEGORIES}")
    for name in children:
        tag = "✓ chọn" if name in chosen else "  bỏ qua"
        print(f"  {tag}  {name}")

    for child_url in chosen:
        if not allowed(rp, child_url):
            print(f"[robots.txt không cho phép] {child_url}")
            continue
        child_xml = fetch(session, child_url)
        if not child_xml:
            print(f"  Không tải được {child_url}")
            continue
        try:
            _, child_items = parse_sitemap_xml(child_xml)
        except ET.ParseError as e:
            print(f"  [!] Không đọc được {child_url} ({e})")
            continue
        for item in child_items:
            url_lastmod[item["loc"]] = item.get("lastmod", "")
        print(f"  {child_url}: +{len(child_items)} URL")
        time.sleep(DELAY)

    print(f"Tổng cộng thu được {len(url_lastmod)} URL từ sitemap")
    return url_lastmod


def collect_links_from_listing(session, rp):
    """Duyệt các trang danh sách /tin-tuc?page=N, gom URL bài viết. Trả về dict {url: ''}."""
    found = {}
    for page in range(1, MAX_PAGES + 1):
        url = LIST_URL.format(page=page)
        if not allowed(rp, url):
            print(f"[robots.txt không cho phép] {url}")
            break
        html = fetch(session, url)
        if not html:
            break
        new_links = extract_matching_links(html, url)
        new = 0
        for link in new_links:
            if link not in found:
                found[link] = ""
                new += 1
        print(f"Trang {page}: thêm {new} bài (tổng {len(found)})")
        if new == 0:  # hết bài mới thì dừng
            break
        time.sleep(DELAY)
    return found


def collect_links(session, rp):
    """Trả về dict {url: sitemap_lastmod}."""
    if LINK_SOURCE == "sitemap":
        return collect_links_from_sitemap(session, rp)
    if LINK_SOURCE == "listing":
        return collect_links_from_listing(session, rp)
    raise ValueError(f"LINK_SOURCE không hợp lệ: {LINK_SOURCE!r} (chỉ nhận 'sitemap' hoặc 'listing')")


def meta(soup, **attrs):
    tag = soup.find("meta", attrs=attrs)
    return (tag.get("content") or "").strip() if tag else ""


def schema_types(soup):
    types = []
    for s in soup.find_all("script", type="application/ld+json"):
        try:
            data = json.loads(s.string or "")
        except (json.JSONDecodeError, TypeError):
            continue
        items = data if isinstance(data, list) else [data]
        for item in items:
            if not isinstance(item, dict):
                continue
            nodes = item.get("@graph", [item])
            for node in nodes:
                t = node.get("@type") if isinstance(node, dict) else None
                if t:
                    types += t if isinstance(t, list) else [t]
    return sorted(set(types))


# Các từ khóa trong class/id thường là boilerplate (menu, chia sẻ, bài liên quan...),
# không phải nội dung chính. Container nào dính các từ này sẽ bị trừ điểm nặng.
NOISE_HINTS = (
    "menu", "nav", "sidebar", "side-bar", "footer", "header", "share", "social",
    "related", "lien-quan", "widget", "comment", "binh-luan", "breadcrumb",
    "thong-bao", "notification", "popup", "modal", "banner", "quang-cao", "ads",
    "pagination", "phan-trang", "search", "tim-kiem", "tag", "category-list",
)


def _class_id_text(tag):
    classes = tag.get("class") or []
    return (" ".join(classes) + " " + (tag.get("id") or "")).lower()


def find_main_content(soup):
    """Tự nhận diện khung nội dung chính của bài viết (kiểu thuật toán readability).

    Ý tưởng: bỏ các thẻ chắc chắn không phải nội dung (script, style, nav, header,
    footer, aside, form), rồi chấm điểm từng khối div/article/section/main còn lại
    theo: tổng độ dài chữ trong các thẻ <p> bên trong, trừ bớt theo mật độ link
    (link càng nhiều so với chữ thì càng giống menu/danh sách liên quan), và trừ
    điểm nặng nếu class/id chứa từ khóa boilerplate (NOISE_HINTS). Khối điểm cao
    nhất được chọn làm nội dung chính.
    """
    work = BeautifulSoup(str(soup), "lxml")
    for t in work.find_all(["script", "style", "nav", "header", "footer", "aside", "form", "noscript"]):
        t.decompose()

    candidates = work.find_all(["div", "article", "section", "main"])
    best, best_score = None, 0.0
    for cand in candidates:
        paragraphs = cand.find_all("p", recursive=True)
        text_len = sum(len(p.get_text(" ", strip=True)) for p in paragraphs)
        if text_len < 80:  # quá ít chữ, bỏ qua ngay để đỡ tốn công tính
            continue
        link_text_len = sum(len(a.get_text(" ", strip=True)) for a in cand.find_all("a"))
        link_density = link_text_len / text_len if text_len else 1.0
        score = text_len * (1 - min(link_density, 0.9))
        if any(h in _class_id_text(cand) for h in NOISE_HINTS):
            score *= 0.15
        if score > best_score:
            best, best_score = cand, score

    if best is None:
        return work.find("article") or work.find("main") or work.body
    return best


def parse_article(url, html, sitemap_lastmod=""):
    soup = BeautifulSoup(html, "lxml")

    # --- Thông tin đầu trang (head) ---
    title_tag = soup.find("title")
    canonical = soup.find("link", rel="canonical")
    h1 = soup.find("h1")
    date = (
        meta(soup, property="article:published_time")
        or meta(soup, itemprop="datePublished")
    )
    if not date:
        t = soup.find("time")
        date = (t.get("datetime") or t.get_text(strip=True)) if t else ""
    modified = meta(soup, property="article:modified_time")
    author = meta(soup, name="author") or meta(soup, property="article:author")
    types = schema_types(soup)

    # --- Khung nội dung ---
    # Ưu tiên CONTENT_SELECTOR nếu bạn đã tự xác định (chính xác nhất).
    # Nếu để trống, script tự nhận diện khung nội dung chính bằng find_main_content().
    container = soup.select_one(CONTENT_SELECTOR) if CONTENT_SELECTOR else None
    if container is None:
        container = find_main_content(soup)
    for t in container.find_all(["script", "style", "nav", "footer", "aside"]):
        t.decompose()

    text = container.get_text("\n", strip=True)
    headings = [
        (h.name.upper(), h.get_text(" ", strip=True))
        for h in container.find_all(["h2", "h3", "h4"])
    ]
    question_headings = [h for _, h in headings if "?" in h]

    host = urlparse(BASE).netloc
    internal = external = 0
    for a in container.find_all("a", href=True):
        full = urljoin(url, a["href"])
        if not full.startswith("http"):
            continue
        if urlparse(full).netloc.endswith(host):
            internal += 1
        else:
            external += 1

    imgs = container.find_all("img")
    imgs_no_alt = [i for i in imgs if not (i.get("alt") or "").strip()]

    return {
        "url": url,
        "sitemap_lastmod": sitemap_lastmod,
        "title_tag": title_tag.get_text(strip=True) if title_tag else "",
        "title_length": len(title_tag.get_text(strip=True)) if title_tag else 0,
        "h1": h1.get_text(" ", strip=True) if h1 else "",
        "meta_description": meta(soup, name="description"),
        "meta_robots": meta(soup, name="robots"),
        "canonical": canonical.get("href", "") if canonical else "",
        "date_published": date,
        "date_modified": modified,
        "author": author,
        "schema_types": " | ".join(types),
        "word_count": len(text.split()),
        "h2_h3_h4_count": len(headings),
        "headings": " | ".join(f"{n}: {h}" for n, h in headings),
        "question_heading_count": len(question_headings),
        "list_count": len(container.find_all(["ul", "ol"])),
        "table_count": len(container.find_all("table")),
        "internal_links": internal,
        "external_links": external,
        "images": len(imgs),
        "images_without_alt": len(imgs_no_alt),
        "content": text,
    }


def slugify(url):
    path = urlparse(url).path.strip("/") or "index"
    return re.sub(r"[^\w\-]+", "_", path)[:120]


def main():
    OUT_DIR.mkdir(exist_ok=True)
    (OUT_DIR / "html").mkdir(exist_ok=True)

    session = make_session()
    rp = load_robots(session)
    if rp is None:
        if sys.stdin.isatty():
            ans = input("Chưa xác nhận được robots.txt. Vẫn tiếp tục? (y/n): ")
            if ans.strip().lower() != "y":
                print("Đã dừng.")
                return
        else:
            # Chạy không tương tác (vd. GitHub Actions): không có bàn phím để xác nhận,
            # nên tự động tiếp tục thay vì treo/lỗi EOFError. Đã xin phép công ty từ trước.
            print("[!] Không có terminal tương tác (CI) — tự động tiếp tục mà không chờ xác nhận.")
    print("Bạn đã xin phép công ty / chắc chắn được phép thu thập dữ liệu này.\n")

    links = collect_links(session, rp)  # dict {url: sitemap_lastmod}
    print(f"\nTìm thấy {len(links)} bài. Bắt đầu tải nội dung...\n")

    rows = []
    for i, (url, lastmod) in enumerate(links.items(), 1):
        if not allowed(rp, url):
            print(f"[{i}/{len(links)}] bỏ qua (robots.txt): {url}")
            continue
        print(f"[{i}/{len(links)}] {url}")
        html = fetch(session, url)
        if not html:
            continue
        (OUT_DIR / "html" / f"{slugify(url)}.html").write_text(html, encoding="utf-8")
        rows.append(parse_article(url, html, sitemap_lastmod=lastmod))
        time.sleep(DELAY)

    if not rows:
        print("Không thu được bài nào. Kiểm tra lại ARTICLE_URL_RE và LIST_URL.")
        return

    out_csv = OUT_DIR / "articles.csv"
    with open(out_csv, "w", newline="", encoding="utf-8-sig") as f:  # utf-8-sig để Excel đọc đúng tiếng Việt
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\nXong. Đã lưu {len(rows)} bài vào {out_csv}")


if __name__ == "__main__":
    main()
