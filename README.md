# AI-Powered Healthcare Assistant for Medical Query & Report Understanding

**Python · LangChain · LangGraph · ChromaDB · sentence-transformers · scikit-learn · FastAPI · Groq**

A healthcare AI assistant for **medical question answering** and **symptom interpretation**.
A LangGraph workflow runs each message through several steps (intent classification, symptom
extraction, disease classification, knowledge retrieval and grounded generation) so answers stay
consistent and tied to source text.

> ⚠️ For academic and learning purposes only. **Not for clinical use.**

## Workflow

<p align="center"><img src="docs/agent_graph.png" alt="LangGraph agent graph" width="480"></p>

```
User message → Intent classifier (LLM)
  ├─ symptom_report   → Extract symptoms → Disease classifier (RandomForest) → Grounded explanation
  ├─ medical_question → Retrieve from Gale Encyclopedia (ChromaDB) → Grounded answer + sources
  └─ chitchat         → Plain reply
```

| Step | Code |
|---|---|
| Intent classification (`symptom_report` / `medical_question` / `chitchat`) | `backend/models/intent_classifier.py` |
| LangGraph `StateGraph` with conditional routing | `backend/models/agent_graph.py` |
| Symptom extraction: free text → fixed symptom labels | `backend/models/symptom_extractor.py` |
| Disease classifier: scikit-learn RandomForest, 41 diseases | `backend/models/predictor.py` |
| Retrieval + grounded generation (answers only from retrieved context) | `backend/models/rag_chain.py` |
| FastAPI `POST /chat` and SSE streaming `POST /chat/stream` | `backend/main.py` |

## Status

- ✅ Medical question answering (RAG over a medical encyclopedia)
- ✅ Symptom interpretation (symptoms → likely condition → grounded explanation)
- ✅ Retrieved sources returned with every grounded answer
- 🚧 **Report summarization of clinical documents is not implemented yet** (see Next steps)

## Setup

Requires Python 3.10+.

```bash
git clone https://github.com/bvattem/Agentic-Rag-Healthcare.git
cd Agentic-Rag-Healthcare
python -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                   # Windows: copy .env.example .env
```

Set `GROQ_API_KEY` in `.env` (free key at https://console.groq.com). Then download the data
described in [`data/README.md`](data/README.md) and build the model and vector stores:

```bash
python -m backend.training.train_predictor            # RandomForest classifier
python -m backend.training.build_vectorstore_symptom  # disease cards -> ChromaDB
python -m backend.training.build_vectorstore_pdf      # encyclopedia -> ChromaDB (slow)
```

## Run

```bash
uvicorn backend.main:app --host 0.0.0.0 --port 8000
```

Open http://localhost:8000/docs to try it in the browser, or:

```bash
curl -X POST http://localhost:8000/chat -H "Content-Type: application/json" \
  -d '{"message": "I have high fever, chills, headache and I keep vomiting"}'
```

```json
{
  "answer": "...grounded explanation...",
  "intent": "symptom_report",
  "disease": "Malaria",
  "symptoms": ["high_fever", "chills", "headache", "vomiting"],
  "sources": [{ "disease": "Malaria" }]
}
```

## Tests

```bash
pytest                                  # unit + API tests (LLM tests skip without a key)
python -m backend.training.evaluate     # classifier CV + retrieval recall@k
```

## Data

Public data only, no real patient records: the Kaggle *Disease Symptom Prediction* dataset
(41 diseases) and *The Gale Encyclopedia of Medicine, 3rd ed.* for retrieval. Training is augmented
with partial symptom subsets, which raised top-1 accuracy on 3–4-symptom inputs from about 77% to
about 93%.

## Limitations & next steps

- [ ] **Report summarization:** upload clinical notes / patient documents and add a `report_summary` branch for grounded, structured summaries
- [ ] **Context filtering:** relevance thresholds and re-ranking (retrieval is plain top-k today)
- [ ] Inline citations in the answer text
- [ ] Multi-turn memory (LangGraph checkpointer)
- [ ] Docker + cloud deployment
