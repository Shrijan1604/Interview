# AI-Powered Technical Answer Evaluation System

A full-stack application that generates technical interview questions from a topic and evaluates user answers across 7 metrics.

## Tech Stack

- Frontend: React + Vite
- Backend: FastAPI
- NLP/ML: sentence-transformers + transformers (BERT)
- LLM provider: Groq API (official Python client)

## Project Structure

```text
Interview/
├── backend/
│   ├── .env
│   ├── requirements.txt
│   └── app/
│       ├── api/
│       │   └── routes.py
│       ├── core/
│       │   └── config.py
│       ├── models/
│       │   └── schemas.py
│       ├── services/
│       │   ├── evaluation_service.py
│       │   └── groq_service.py
│       ├── store/
│       │   └── session_store.py
│       └── main.py
├── frontend/
│   ├── .env.example
│   ├── index.html
│   ├── package.json
│   ├── vite.config.js
│   └── src/
│       ├── api.js
│       ├── App.jsx
│       ├── main.jsx
│       ├── styles.css
│       └── components/
│           ├── ChatBubble.jsx
│           ├── Composer.jsx
│           └── ResultsDashboard.jsx
├── .env
├── .gitignore
└── README.md
```

## Core Flow

1. User submits a topic in the chat interface.
2. Backend calls Groq to generate a high-quality technical question.
3. Question is shown in the UI.
4. User submits an answer.
5. Backend evaluates answer using NLP and BERT-based semantic analysis.
6. Dashboard shows detailed scores (0-100) for:
   - Depth
   - Structure
   - Relevance
   - Accuracy
   - Technical Specificity
   - Reasoning / Justification
   - Completeness

## Environment Setup

Create a `.env` file at project root (already included in this scaffold):

```env
GROQ_API_KEY=your_key_here
GROQ_MODEL=llama3-70b-8192
```

Backend also includes `backend/.env` with the same keys for convenience.

## Run Locally

### 1) Backend (FastAPI)

```bash
cd backend
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m spacy download en_core_web_sm
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

### 2) Frontend (React)

Open a second terminal:

```bash
cd frontend
npm install
cp .env.example .env
npm run dev
```

Frontend runs on `http://localhost:5173` and talks to backend on `http://localhost:8000`.

## API Endpoints

- `GET /api/health`
- `POST /api/question`
  - Request:
    ```json
    { "topic": "Normalization in DBMS" }
    ```
  - Response:
    ```json
    {
      "session_id": "...",
      "topic": "Normalization in DBMS",
      "question": "..."
    }
    ```
- `POST /api/evaluate`
  - Request:
    ```json
    {
      "session_id": "...",
      "answer": "Your technical answer here"
    }
    ```
  - Response includes normalized 0-100 scores and explainability:
    ```json
    {
      "depth": 78.4,
      "structure": 70.1,
      "relevance": 86.9,
      "accuracy": 74.2,
      "specificity": 72.8,
      "reasoning": 69.5,
      "completeness": 76.0,
      "overall": 75.4,
      "weaknesses": ["..."],
      "explanations": {
        "depth": "...",
        "accuracy": "..."
      }
    }
    ```

## Notes

- Groq integration is implemented in `generate_question(topic: str) -> str` in `backend/app/services/groq_service.py`.
- The evaluation service is modular and isolated in `backend/app/services/evaluation_service.py`.
- Hybrid evaluation uses sentence-transformers, BERT embeddings, spaCy parsing, concept extraction, and rule-based contradiction penalties.
- API route handlers are async and UI includes loading states for generation and evaluation.
