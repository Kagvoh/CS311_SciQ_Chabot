# SciQ RAG Chatbot Web

Ứng dụng web hỏi đáp khoa học dựa trên bộ dữ liệu **SciQ**, kết hợp **Hybrid RAG (Qdrant + BM25 → RRF → Cross-Encoder Reranker)**, **Gemini API** và **vòng lặp tự hiệu chỉnh NLI (Self-Reflection Loop)**. Dự án hỗ trợ triển khai theo 2 hướng: **Phương án A (Triển khai demo)** với **Vercel + Google Colab (GPU T4) + Pinggy**, và **Phương án B (Triển khai lâu dài)** với **VPS/Server GPU bằng Docker Compose + Nginx**.

## 1. Kiến trúc hệ thống

![Kiến trúc tổng thể & luồng xử lý vòng lặp Self-Reflective RAG + NLI](docs/Architecture.jpg)

## 2. Công cụ & mô hình sử dụng.

| Thành phần | Công cụ / Mô hình |
|---|---|
| Framework RAG | LangChain (`langchain-core`, `langchain-huggingface`, `langchain-qdrant`, `langchain-google-genai`) |
| LLM | Gemini API (`gemini-3.5-flash-lite`, đổi được qua biến `GEMINI_MODEL`) |
| Vector Database | Qdrant Cloud (Dense Search) + `rank_bm25` (BM25 dựng từ KB) |
| Embedding | `BAAI/bge-m3` |
| Reranker | `BAAI/bge-reranker-v2-m3` |
| NLI Verifier | `cross-encoder/nli-deberta-v3-base` |
| Backend | FastAPI + Uvicorn + SQLAlchemy 2 |
| Cơ sở dữ liệu lịch sử | PostgreSQL (tự động hỗ trợ cả `postgres://` và `postgresql://`) / SQLite khi dev |
| Frontend | Next.js 14 (React 18, CSS thuần) |
| Triển khai | **Demo:** Vercel (FE) + Google Colab GPU & Pinggy (BE) · **Lâu dài:** VPS/Server GPU với Docker Compose + Nginx |

Hệ thống sử dụng các mô hình ngôn ngữ tiền huấn luyện sau (tải trực tiếp từ Hugging Face Hub):

* **Embedding Model:** [BAAI/bge-m3](https://huggingface.co/BAAI/bge-m3)
* **Reranker Model:** [BAAI/bge-reranker-v2-m3](https://huggingface.co/BAAI/bge-reranker-v2-m3)
* **NLI Verifier:** [cross-encoder/nli-deberta-v3-base](https://huggingface.co/cross-encoder/nli-deberta-v3-base)

## 3. Cấu trúc thư mục

```text
CS311_SciQ_Chatbot/
├── README.md
├── .gitignore
├── docs/
│   |── Architecture.jpg
|   |── System_Design.png
├── docker-compose.yml
├── docker-compose.gpu.yml
├── colab_deploy_pinggy.ipynb
├── scienceqa-chatbot.ipynb
├── nginx/
│   └── nginx.conf
├── backend/
│   ├── Dockerfile
│   ├── .dockerignore
│   ├── .env.example
│   ├── requirements.txt
│   ├── app/
│   │   ├── main.py
│   │   ├── config.py
│   │   ├── schemas.py
│   │   ├── service.py
│   │   ├── api/routes.py
│   │   ├── db/{database,models,crud}.py
│   │   └── rag/{utils,prompts,models,knowledge_base,vectorstore,retriever,nli,llm,pipeline}.py
│   ├── scripts/
│   │   ├── build_index.py
│   │   └── download_models.py
│   └── tests/
│       ├── conftest.py
│       ├── test_utils.py
│       └── test_api.py
└── frontend/
    ├── Dockerfile
    ├── .dockerignore
    ├── .env.example
    ├── package.json
    ├── next.config.mjs
    ├── jsconfig.json
    ├── app/{layout.js,page.js,globals.css}
    ├── components/{ChatWindow,MessageBubble,QueryForm,SupportList,TraceView,StatusBadge}.js
    └── lib/api.js
```

---

## 4. Hướng dẫn triển khai lên server

### Phương án A — Triển khai demo (Google Colab GPU + Pinggy + Vercel)

Phù hợp nhất cho các buổi demo trực tiếp: tận dụng **GPU T4 miễn phí** của Google Colab (~3–6 giây/câu) và host Frontend miễn phí trên **Vercel**.

![Kiến trúc hệ thống triển khai demo — Vercel + Colab GPU + Pinggy](docs/System_Design.png)

#### Bước 1 — Tạo Qdrant Cloud và build index 1 lần

1. Tạo cluster miễn phí tại [Qdrant Cloud](https://cloud.qdrant.io/), lấy **`QDRANT_URL`** và **`QDRANT_API_KEY`**.
2. Điền `QDRANT_URL` và `QDRANT_API_KEY` vào `backend/.env`, sau đó chạy script dựng chỉ mục (chỉ cần làm **một lần**):
   ```bash
   cd backend
   python scripts/build_index.py
   ```
   *(Thêm `--recreate` nếu muốn xóa và dựng lại collection từ đầu.)*

> Khi server khởi động, nếu chưa có file `data/kb_docs.jsonl`, backend sẽ tự động đọc payload từ Qdrant Cloud để dựng chỉ mục BM25 và lưu cache cục bộ.

#### Bước 2 — Chạy Backend trên Google Colab (GPU T4) + Pinggy

1. Mở file `colab_deploy_pinggy.ipynb` trên Google Colab (hoặc VS Code + Colab Extension) và chọn runtime **T4 GPU**.
2. Chạy lần lượt **Cell 1 → Cell 4**:
   - **Cell 1:** Tự động `git clone` / `git pull` repo và cài thư viện (giữ nguyên PyTorch CUDA của Colab) + `pinggy`.
   - **Cell 2:** Nhập `GEMINI_API_KEY`, `QDRANT_URL`, `QDRANT_API_KEY` (qua Colab Secrets hoặc ô nhập ẩn) để tạo `backend/.env`.
   - **Cell 3:** Khởi động `uvicorn` ở cổng `8000` và chờ nạp 3 mô hình lên GPU cho đến khi báo `BACKEND SẴN SÀNG`.
   - **Cell 4:** Mở đường hầm HTTPS công khai bằng Pinggy và in ra **`PUBLIC_URL`** (dạng `https://xxxx.free.pinggy.net`).

#### Bước 3 — Deploy Frontend lên Vercel

1. Đẩy thư mục dự án lên GitHub.
2. Vào [Vercel](https://vercel.com/) → **Add New Project** → chọn repository GitHub.
3. Đặt **Root Directory** là `frontend` (Framework Preset: Next.js).
4. Thêm biến môi trường:
   - `NEXT_PUBLIC_API_URL=https://xxxx.free.pinggy.net` *(không có dấu `/` ở cuối)*.
5. Nhấn **Deploy**. *(Frontend đã tích hợp sẵn server-side proxy tại `frontend/app/api/[...path]/route.js` tự gửi header `X-Pinggy-No-Screen: true` nên không bị lỗi CORS hay trang cảnh báo của Pinggy.)*

> **Lưu ý khi dùng Phương án A (Demo):**
> - Pinggy bản miễn phí giữ mỗi tunnel tối đa **60 phút**; khi hết giờ chỉ cần chạy lại **Cell 4** để lấy URL mới, cập nhật `NEXT_PUBLIC_API_URL` trên Vercel rồi bấm **Redeploy**.
> - Phiên Google Colab cần giữ ở trạng thái **Running** trong suốt buổi demo.

---

### Phương án B — Triển khai lâu dài (Chạy cả Frontend + Backend trên 1 Server / VPS với Docker Compose)

Phù hợp nhất khi bạn thuê 1 VPS (tối thiểu 8–12 GB RAM) hoặc **Server GPU NVIDIA** (Chỉ khi cần triển khai lâu dài và đủ kinh phí):

```bash
cp backend/.env.example backend/.env
# Mở file backend/.env điền GEMINI_API_KEY, QDRANT_URL, QDRANT_API_KEY
```

- **Chạy trên server CPU:**
  ```bash
  docker compose up -d --build
  ```
- **Chạy trên server có GPU NVIDIA (cần `nvidia-container-toolkit`):**
  ```bash
  docker compose -f docker-compose.yml -f docker-compose.gpu.yml up -d --build
  ```
- **Nếu muốn tự host Qdrant ngay trên server thay vì Qdrant Cloud:**
  Đặt `QDRANT_URL=http://qdrant:6333` và để trống `QDRANT_API_KEY` trong `backend/.env`, rồi chạy:
  ```bash
  docker compose --profile local-qdrant up -d --build
  docker compose exec backend python scripts/build_index.py
  ```

Truy cập ứng dụng tại `http://<IP-hoặc-domain-server>` (Nginx tự định tuyến `/api/*` sang backend và `/` sang frontend).

---

## 5. Chạy thử cục bộ (Development)

**Yêu cầu môi trường (chạy cục bộ):**
- **Python 3.11** ([tải tại python.org](https://www.python.org/downloads/)) — khuyến nghị `3.11.x` (đồng bộ với Docker); tránh bản `< 3.10` hoặc `3.13+` dễ lỗi khi cài `torch`, `sentencepiece`, `psycopg2-binary`.
- **Node.js 18+** / **20 LTS** ([tải tại nodejs.org](https://nodejs.org/)) — để chạy Next.js 14.

Kiểm tra nhanh phiên bản trước khi cài:
```bash
python --version
node --version
```

> **Lưu ý:** Môi trường ảo `.venv` được đặt ở **thư mục gốc của project** để tránh lỗi giới hạn độ dài đường dẫn (260 ký tự) của Windows khi cài PyTorch, và `HF_HOME=../.hf_cache` trong `backend/.env` giữ toàn bộ mô hình HuggingFace ngay trong thư mục `.hf_cache/` của project.

**Cài đặt môi trường Backend (chạy tại thư mục gốc project):**
```bash
python -m venv .venv   # trên Windows nếu có nhiều bản Python: py -3.11 -m venv .venv
.venv\Scripts\python -m pip install -r backend\requirements.txt
```

**Chạy Backend:**
```bash
cd backend
copy .env.example .env   # điền GEMINI_API_KEY, QDRANT_URL, QDRANT_API_KEY
..\.venv\Scripts\python -m uvicorn app.main:app --port 8000
```

**Chạy Frontend (terminal khác):**
```bash
cd frontend
copy .env.example .env.local   # đặt NEXT_PUBLIC_API_URL=http://localhost:8000
npm install
npm run dev
```

---

## 6. Tài liệu API

- `GET /api/health` — Kiểm tra trạng thái tải mô hình (`idle` | `loading` | `ready` | `error`).
- `POST /api/chat` — Gửi câu hỏi tự do hoặc trắc nghiệm 4 đáp án.
- `GET /api/history/{session_id}` — Lấy lịch sử hội thoại theo phiên.
- `GET /docs` — Swagger UI tương tác.

**Ví dụ `curl` — Dạng 1 (Chỉ câu hỏi):**
```bash
curl -X POST https://<backend-host>/api/chat \
  -H "Content-Type: application/json" \
  -d '{
    "question": "Thức ăn dự trữ trong hạt được gọi là gì?",
    "lang": "vi"
  }'
```

**Ví dụ `curl` — Dạng 2 (Trắc nghiệm 4 đáp án):**
```bash
curl -X POST https://<backend-host>/api/chat \
  -H "Content-Type: application/json" \
  -d '{
    "question": "What type of organism is commonly used in the fermentation of bread and beer?",
    "options": ["Yeast", "Algae", "Moss", "Fern"],
    "lang": "en"
  }'
```

---

## 7. Xử lý sự cố thường gặp

- **API trả về `503 Service Unavailable` ngay khi vừa khởi động:** Backend mở cổng trước rồi mới tải 3 mô hình ở nền. Chờ 1–3 phút hoặc theo dõi `GET /api/health` cho đến khi `status == "ready"`.
- **API trả về `500 Internal Server Error` (*"Đã xảy ra lỗi trong quá trình suy luận. Vui lòng thử lại sau."*):** Kiểm tra log backend (trên Colab chạy `!tail -n 60 /content/backend.log`) để xem traceback cụ thể; thường do hết hạn mức (quota) ngày/phút của Gemini API, thiếu VRAM (`CUDA Out of Memory` khi chạy trùng 2 tiến trình), hoặc rớt mạng tới Qdrant Cloud.
- **Lỗi CORS / không gọi được Pinggy từ Vercel:** Frontend đã dùng server-side proxy tại `frontend/app/api/[...path]/route.js` kèm header `X-Pinggy-No-Screen: true`; nếu vẫn lỗi, kiểm tra `NEXT_PUBLIC_API_URL` (không có khoảng trắng hay dấu `/` ở cuối), chắc chắn đã **Redeploy** Vercel sau khi đổi URL Pinggy, và kiểm tra `ALLOWED_ORIGINS` trên backend.
- **Lỗi Gemini model không tồn tại:** Đổi biến `GEMINI_MODEL` (ví dụ `gemini-3.5-flash` hoặc model mới hơn mà API key của bạn được cấp quyền).
- **Lỗi kết nối PostgreSQL dạng `postgres://`:** Backend tự động chuyển `postgres://` sang `postgresql://` cho SQLAlchemy 2; nếu vẫn lỗi hãy kiểm tra firewall hoặc SSL của DB.

---

## 8. Link Google Drive (Notebook thực nghiệm, Kết quả & Qdrant Key)

* **Google Drive tổng hợp của nhóm:** [https://drive.google.com/drive/folders/15b_GgTf0owpubYhCWorOhFrXvvHWAeg2?usp=sharing](https://drive.google.com/drive/folders/15b_GgTf0owpubYhCWorOhFrXvvHWAeg2?usp=sharing)

Thư mục Drive lưu trữ đầy đủ: **file kết quả thực nghiệm (`Benchmark_Results`)**, **file notebook chạy thực nghiệm (`scienceqa-chatbot.ipynb`)** và **thông tin Qdrant URL / Key của nhóm** (dành cho trường hợp muốn tái sử dụng vector index có sẵn của nhóm mà không cần chạy lại từ đầu).

* **Về file notebook thực nghiệm (`scienceqa-chatbot.ipynb`):** Đây là file dùng để **chạy thực nghiệm** — khi bắt đầu giải quyết bài toán, nhóm xây dựng và đánh giá từng module trực tiếp trên file notebook trước; sau khi hoàn tất thực nghiệm và chốt kết quả mới tách thành các module độc lập để xây dựng hệ thống web.
* **Quyền truy cập Qdrant Key:** Vì thư mục Drive có chứa **Qdrant API Key** của nhóm nên được thiết lập giới hạn **dưới quyền Admin**. Nếu cần lấy key để tái sử dụng, vui lòng gửi yêu cầu cấp quyền truy cập (*Request access*) từ Admin.
* **Tái sử dụng `kb_docs.jsonl` (không cần chạy lại `build_index.py`):** Nếu sử dụng file notebook để kiểm thử benchmark và đã build vector index lên **Qdrant Cloud** (hoặc tái sử dụng Qdrant Cloud của nhóm), bạn **không cần chạy lại** script `scripts/build_index.py` — chỉ cần lấy file `kb_docs.jsonl` trong thư mục `Benchmark_Results` đặt vào `backend/data/kb_docs.jsonl` là hệ thống có thể khởi chạy ngay.

---

## 9. Giấy phép dữ liệu & Trích dẫn

Bộ dữ liệu **SciQ** (Welbl, Liu, Gardner, 2017 — *Crowdsourcing Multiple Choice Science Questions*, arXiv:1707.06209) được phát hành theo giấy phép **CC BY-NC 3.0** (chỉ sử dụng cho mục đích phi thương mại / nghiên cứu / học thuật).

```bibtex
@inproceedings{SciQ,
  title={Crowdsourcing Multiple Choice Science Questions},
  author={Johannes Welbl, Nelson F. Liu, Matt Gardner},
  year={2017},
  journal={arXiv:1707.06209v1}
}
```
