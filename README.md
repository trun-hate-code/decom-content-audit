# Decom Content Audit (tự động cập nhật)

Pipeline tự động: cào bài viết từ sitemap.xml của decom.vn -> tính điểm SEO/AEO/GEO
-> cập nhật dashboard. Chạy tự động mỗi ngày qua GitHub Actions.

## Cấu trúc
- `decom_scraper.py` — cào bài viết, xuất `output/articles.csv`
- `build_data.py` — đọc `output/articles.csv`, tính điểm + gợi ý liên kết nội bộ, xuất `data.json`
- `index.html` — dashboard, đọc `data.json` cùng thư mục
- `.github/workflows/update.yml` — lịch chạy tự động (GitHub Actions)

## Cài đặt (xem hướng dẫn chi tiết mình gửi kèm trong chat)
1. Tạo repo GitHub, upload toàn bộ các file này (giữ nguyên cấu trúc thư mục).
2. Vào tab Actions, bật workflow nếu GitHub hỏi.
3. Bấm "Run workflow" để chạy thử lần đầu.
4. Bật GitHub Pages (Settings > Pages > Deploy from branch > main > / (root)).
5. Mở link GitHub Pages để xem dashboard.

## Chạy thủ công trên máy
```
pip install requests beautifulsoup4 lxml pandas scikit-learn numpy
python decom_scraper.py
python build_data.py output/articles.csv data.json
```
Mở `index.html` bằng 1 local server (vd: `python -m http.server`) để xem (mở trực tiếp bằng file:// sẽ không tải được data.json).
