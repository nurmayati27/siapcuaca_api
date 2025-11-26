# sim_api.py
import os
import time
import numpy as np
import pandas as pd
import faiss

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from supabase import create_client
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv

# ====== LOAD .env ======
load_dotenv()

SUPABASE_URL = os.getenv("SUPABASE_URL")
SUPABASE_KEY = os.getenv("SUPABASE_ANON_KEY")

if not SUPABASE_URL or not SUPABASE_KEY:
    raise RuntimeError("SUPABASE_URL atau SUPABASE_ANON_KEY belum ada di file .env!")

sb = create_client(SUPABASE_URL, SUPABASE_KEY)

# ====== LOAD MODEL ======
print("🔁 Loading semantic model...")
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
print("✅ Model loaded.")

def encode_batch(texts):
    return model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True
    ).astype("float32")

# ====== LOAD DATA DARI SUPABASE ======
def load_questions():
    print("⏳ Mengambil data dari Supabase...")
    all_rows = []
    offset = 0
    batch = 5000

    while True:
        q = (
            sb.table("questions")
            .select("id,question,answer,session_time,timestamp")
            .order("session_time", desc=True)
            .range(offset, offset + batch - 1)
            .execute()
        )

        rows = q.data or []
        if not rows:
            break

        all_rows.extend(rows)
        if len(rows) < batch:
            break

        offset += batch
        time.sleep(0.2)

    df = pd.DataFrame(all_rows)
    if df.empty:
        return df

    df["question"] = df["question"].fillna("")
    return df

# ====== FAISS INDEX ======
corpus_df = None
corpus_vecs = None
faiss_index = None

def build_index():
    global corpus_df, corpus_vecs, faiss_index
    corpus_df = load_questions()

    if corpus_df.empty:
        faiss_index = faiss.IndexFlatIP(384)
        corpus_vecs = np.zeros((0, 384), dtype="float32")
        print("⚠️ Korpus kosong.")
        return

    print(f"📚 Total data: {len(corpus_df)}")
    corpus_vecs = encode_batch(corpus_df["question"].tolist())
    faiss_index = faiss.IndexFlatIP(384)
    faiss_index.add(corpus_vecs)

    print("🔥 FAISS index siap dipakai.")

build_index()

# ====== SIMILARITY FUNCTION ======
def find_similar(question, top_k=2):
    if not question.strip():
        return []

    q_vec = encode_batch([question])
    scores, idxs = faiss_index.search(q_vec, top_k)

    results = []
    for score, idx in zip(scores[0], idxs[0]):
        row = corpus_df.iloc[idx]
        results.append({
            "id": int(row["id"]),
            "score": float(score),
            "question": row["question"],
            "answer": row["answer"],
            "sesi_dt": str(row.get("session_time") or row.get("timestamp"))
        })

    return results

# ====== FASTAPI SERVER ======
app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

class SimRequest(BaseModel):
    question: str
    top_k: int = 2

@app.get("/")
def home():
    return {"status": "Similarity API online"}

@app.post("/similar")
def similar(req: SimRequest):
    return find_similar(req.question, req.top_k)
