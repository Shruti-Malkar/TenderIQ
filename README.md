# TenderIQ – Tender Document Q&A

TenderIQ is a web application for working with GeM (Government e-Marketplace) tender PDFs. Upload a tender, and ask questions about it in natural language.

## Features

- Sign up, log in and log out
- Upload tender PDFs, with processing of linked specification documents
- Question answering over tender content, using retrieval plus Google Gemini
- Tender list and tender summary
- Saved chat history (view and delete)
- In-app bid closing notifications
- E-mail reminders, including to extra recipients you add
- Automatic removal of expired tenders when the backend starts

## Tech stack

| Layer | Technology |
|---|---|
| Frontend | React, Vite, Nginx (Docker) |
| Backend | FastAPI, Uvicorn |
| LLM | Google Gemini |
| Embeddings | Jina AI API (`jina-embeddings-v2-base-en`) |
| Vector store | ChromaDB (local) |
| Layout and entities | Docling, GLiNER (`urchade/gliner_small-v2.1`) |
| Specification OCR | GLM-OCR (`zai-org/GLM-OCR`) |
| Database | SQLite (`data/users.db`) |

## How it works

An uploaded PDF goes through these stages:

1. Layout detection (`layout_detector.py`)
2. Section detection (`section_detector.py`)
3. Entity extraction (`gliner_extractor.py`)
4. Metadata building (`metadata_builder.py`)
5. Chunking (`chunk_documents.py`)
6. Embedding generation (`generate_embeddings.py`)
7. Saving to ChromaDB and the tender database

When you ask a question, the retriever finds relevant chunks and `rag.py` produces the answer with Gemini.

## Project structure

```
.
├── backend_1/app/
│   ├── main.py              # FastAPI app and routes
│   ├── core.py              # Auth, notifications, upload pipeline
│   └── logging_config.py
├── frontend_1/              # React app, Dockerfile, nginx.conf
├── src/
│   ├── ingestion/           # PDF text extraction utilities
│   ├── processing/          # Layout and section detection
│   ├── entity_extraction/
│   ├── chunking/
│   ├── embeddings/
│   ├── vector_store/        # ChromaDB client
│   ├── retrieval/
│   ├── generation/          # RAG answer generation
│   ├── document_specification_pipeline/
│   ├── pipeline/            # Expired-tender cleanup, incremental merge
│   ├── scheduler/           # E-mail reminders
│   └── metadata_builder.py
├── data/                    # PDFs, processed files, vector DB, SQLite
├── logs/
├── Dockerfile.backend
└── docker-compose.yml
```

## Prerequisites

- Python 3.14 (the version used in the Docker image)
- Node.js 22 and npm
- A Google Gemini API key and a Jina AI API key
- Internet access (APIs, and model downloads on first use)
- A GPU is optional but helps with OCR, which is slow on CPU
- Docker and Docker Compose, if you use the Docker setup

## Configuration

Create a `.env` file in the project root. Never commit it.

```env
# Required
GEMINI_API_KEY=your_gemini_key
JINA_API_KEY=your_jina_key

# Optional: models
GEMINI_MODEL=gemini-3.6-flash
GEMINI_FALLBACK_MODELS=
EMBEDDING_MODEL=jina-embeddings-v2-base-en

# Optional: e-mail reminders
TENDERIQ_SMTP_HOST=smtp.gmail.com
TENDERIQ_SMTP_PORT=587
TENDERIQ_SMTP_EMAIL=you@example.com
TENDERIQ_SMTP_PASSWORD=your_app_password
TENDERIQ_SMTP_USE_TLS=true

# Optional: processing (1 = on, 0 = off)
TENDER_ENABLE_OCR=1
TENDER_DEDUPLICATE_EXACT_PAGES=1
TENDER_USE_CUDA=1
```

For Gmail, use an App Password rather than your account password.

## Run locally

> **Warning:** on startup the backend deletes expired tenders. Back up `data/` first. To preview what would be removed:
> `python src/pipeline/cleanup_expired_tenders.py --dry-run`

### Backend (from the project root)

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate

pip install -r requirements.txt
uvicorn backend_1.app.main:app --reload --port 8000
```

Health check: http://localhost:8000/api/health
Interactive API docs: http://localhost:8000/docs

### Frontend (second terminal)

```bash
cd frontend_1
npm ci
npm run dev
```

Open http://localhost:5173. The frontend calls `http://localhost:8000/api` unless `VITE_API_URL` is set.

## Run with Docker

Create `.env`, then:

```bash
docker compose up --build -d
docker compose logs -f backend
docker compose down
```

Open http://localhost. Nginx serves the frontend and proxies `/api` to the backend. Uploads are limited to 100 MB. `data/` and `logs/` are mounted from your machine.

The backend image installs `requirements-linux.txt`, not `requirements.txt`.

## E-mail reminders

The reminder script processes due reminders once and exits:

```bash
python src/scheduler/reminder.py
```

Schedule it daily with Windows Task Scheduler or cron. With Docker:

```bash
docker compose exec backend python src/scheduler/reminder.py
```

## API endpoints

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/health` | Health check |
| POST | `/api/auth/signup` | Create account |
| POST | `/api/auth/login` | Log in |
| POST | `/api/auth/logout` | Log out |
| GET | `/api/me` | Current user |
| GET | `/api/tenders` | List tenders |
| GET | `/api/tender-summary` | Tender summary |
| POST | `/api/tenders/upload` | Upload a tender PDF |
| POST | `/api/chat` | Ask a question |
| GET | `/api/chat-history` | List chats |
| GET, DELETE | `/api/chat-history/{chat_id}` | View or delete a chat |
| GET, POST | `/api/recipients` | List or add reminder recipients |
| DELETE | `/api/recipients/{recipient_id}` | Remove a recipient |
| GET | `/api/notifications` | List notifications |
| POST | `/api/notifications/read-all` | Mark all as read |

## Troubleshooting

| Problem | What to check |
|---|---|
| `GEMINI_API_KEY is missing` or `JINA_API_KEY is missing` | `.env` is in the project root and has both keys |
| CORS error in the browser | In local development, use port 5173 |
| Upload is slow or times out | OCR on CPU is slow; the first run also downloads models |
| Backend stops during startup | Read `logs/error.log`; the expired-tender cleanup may have failed |

## Security notes

Keep `.env`, `data/` (it holds the user database) and `logs/` out of version control.
