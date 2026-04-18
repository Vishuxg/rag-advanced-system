# 🚀 Advanced RAG System (Hybrid Retrieval + Fine-Tuning)

An end-to-end **Retrieval-Augmented Generation (RAG)** system built with a production-style architecture.
This project combines **semantic search, keyword retrieval, reranking, and fine-tuned LLMs** to generate accurate, context-aware answers.

---

## 🧠 Overview

This system answers user queries by retrieving relevant information from documents and generating responses using a language model.

Unlike basic RAG implementations, this project includes:

* 🔍 Hybrid Retrieval (FAISS + BM25)
* 🧠 Cross-Encoder Reranking
* ✂️ Context Compression
* 🤖 Fine-Tuned GPT2 (LoRA)
* 📊 Evaluation Pipeline (F1, Recall@K, MRR)
* ⚡ FastAPI Deployment

---

## 🏗️ Architecture

```
User Query
   ↓
Query Processing
   ↓
Hybrid Retrieval (FAISS + BM25)
   ↓
Reranker (Cross-Encoder)
   ↓
Context Compression
   ↓
LLM (Fine-tuned GPT2 / Base Model)
   ↓
Answer + Sources
```

---

## 📂 Project Structure

```
rag-advanced-system/
│
├── app/
│   ├── api/                # FastAPI routes
│   ├── core/               # Pipeline + config
│   ├── retrieval/          # FAISS + BM25 + Hybrid
│   ├── reranker/           # Cross-encoder reranker
│   ├── llm/                # Base + fine-tuned model
│   ├── processing/         # Chunking, cleaning, compression
│   └── utils/
│
├── data/
│   ├── raw/                # Input PDFs
│   ├── processed/          # Chunked data
│   ├── embeddings/         # FAISS index
│
├── scripts/
│   ├── ingest.py
│   ├── build_index.py
│   ├── finetune.py
│
├── evaluation/
│   ├── eval_pipeline.py
│   ├── metrics.py
│
├── notebooks/              # (optional experimentation)
├── models/                 # fine-tuned models
├── README.md
├── requirements.txt
└── .env.example
```

---

## ⚙️ Setup Instructions

### 1. Clone Repository

```bash
git clone <your-repo-link>
cd rag-advanced-system
```

---

### 2. Create Virtual Environment

```bash
python -m venv venv
venv\Scripts\activate   # Windows
```

---

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

---

### 4. Configure Environment

Create `.env`:

```
BASE_LLM_MODEL=gpt2
```

---

## 📊 Running the Pipeline

### Step 1: Ingest Data

```bash
python -m scripts.ingest
```

---

### Step 2: Build Index

```bash
python -m scripts.build_index
```

---

### Step 3: Evaluate System

```bash
python -m evaluation.eval_pipeline
```

---

## 🤖 Fine-Tuning (LoRA)

Train GPT2 on custom dataset:

```bash
python -m scripts.finetune data/train.jsonl
```

Update `.env` after training:

```
BASE_LLM_MODEL=models/finetuned-gpt2
```

---

## 🌐 Run API

```bash
uvicorn app.main:app --reload
```

Open:

```
http://127.0.0.1:8000/docs
```

---

## 🧪 Example API Request

```json
POST /api/query

{
  "query": "What is volatility?"
}
```

---

## 📤 Example Response

```json
{
  "answer": "Volatility measures how much prices fluctuate over time.",
  "sources": ["sample.pdf"]
}
```

---

## 📈 Evaluation Metrics

The system is evaluated using:

* **F1 Score** → Answer quality
* **Recall@K** → Retrieval effectiveness
* **MRR (Mean Reciprocal Rank)** → Ranking quality

---

## 🔥 Key Features

* Hybrid search (semantic + keyword)
* Reranking for better relevance
* Context-aware answer generation
* Fine-tuning with LoRA
* Modular, scalable architecture

---

## ⚠️ Limitations

* GPT2 has limited reasoning capability
* Performance depends heavily on retrieval quality
* Small fine-tuning dataset

---

## 🚀 Future Improvements

* Upgrade to Mistral / LLaMA
* Better embedding models
* Automatic dataset generation from PDFs
* UI (Streamlit / React)
* Caching & latency optimization

---

## 🧠 Key Learnings

This project demonstrates:

* End-to-end RAG system design
* Handling real-world ML issues (token limits, retrieval failures)
* Model fine-tuning with LoRA
* Evaluation-driven improvement

---

## 📌 Conclusion

This project goes beyond a basic RAG setup by integrating:

* Retrieval optimization
* Model fine-tuning
* Evaluation pipeline

It reflects **real-world ML system design and engineering practices**.

---

## 📬 Contact

If you found this useful or want to collaborate, feel free to reach out.

---
