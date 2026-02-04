import os
import glob
from dataclasses import dataclass
from typing import List, Dict
from dotenv import load_dotenv
from pypdf import PdfReader

import chromadb
from chromadb.utils import embedding_functions

from openai import OpenAI

# -------------------------
# Setup
# -------------------------
load_dotenv()
client = OpenAI()

DATA_DIR = "./data"
DB_DIR = "./chroma_db"
COLLECTION_NAME = "wine_notes"

# -------------------------
# Data structures
# -------------------------
@dataclass
class Chunk:
    id: str
    text: str
    meta: Dict

# -------------------------
# Document loading
# -------------------------
def read_text_files(data_dir: str) -> List[Dict]:
    docs = []
    for path in glob.glob(os.path.join(data_dir, "**/*.txt"), recursive=True):
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            docs.append({"path": path, "text": f.read()})

    for path in glob.glob(os.path.join(data_dir, "**/*.md"), recursive=True):
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            docs.append({"path": path, "text": f.read()})
    return docs

def read_pdfs(data_dir: str) -> List[Dict]:
    docs = []
    for path in glob.glob(os.path.join(data_dir, "**/*.pdf"), recursive=True):
        reader = PdfReader(path)
        pages = [page.extract_text() or "" for page in reader.pages]
        docs.append({"path": path, "text": "\n".join(pages)})
    return docs

# -------------------------
# Chunking
# -------------------------
def chunk_text(text: str, chunk_size: int = 900, overlap: int = 150) -> List[str]:
    text = " ".join(text.split())
    chunks = []
    start = 0

    while start < len(text):
        end = min(len(text), start + chunk_size)
        chunks.append(text[start:end])
        start = end - overlap
        if start < 0:
            start = 0
        if end == len(text):
            break
    return chunks

def make_chunks() -> List[Chunk]:
    raw_docs = read_text_files(DATA_DIR) + read_pdfs(DATA_DIR)
    chunks: List[Chunk] = []

    for doc in raw_docs:
        parts = chunk_text(doc["text"])
        for i, part in enumerate(parts):
            cid = f"{os.path.basename(doc['path'])}::chunk_{i}"
            chunks.append(
                Chunk(
                    id=cid,
                    text=part,
                    meta={"source": doc["path"], "chunk_index": i},
                )
            )
    return chunks

# -------------------------
# Vector DB
# -------------------------
def get_collection():
    embedding_fn = embedding_functions.OpenAIEmbeddingFunction(
        api_key=os.environ["OPENAI_API_KEY"],
        model_name="text-embedding-3-small",
    )
    client_db = chromadb.PersistentClient(path=DB_DIR)
    return client_db.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=embedding_fn,
    )

def index_docs():
    collection = get_collection()
    chunks = make_chunks()

    if not chunks:
        print("No documents found in ./data")
        return

    existing_ids = set()
    try:
        existing_ids = set(collection.get(include=[])["ids"])
    except Exception:
        pass

    new_chunks = [c for c in chunks if c.id not in existing_ids]
    if not new_chunks:
        print("Nothing new to index.")
        return

    collection.add(
        ids=[c.id for c in new_chunks],
        documents=[c.text for c in new_chunks],
        metadatas=[c.meta for c in new_chunks],
    )

    print(f"Indexed {len(new_chunks)} chunks.")

# -------------------------
# Retrieval bias (the “wine smarts”)
# -------------------------
def add_retrieval_bias(user_query: str) -> str:
    q = user_query.lower()
    bias = []

    if any(w in q for w in ["no oak", "unoaked", "hate oak", "not oaky"]):
        bias += ["unoaked", "crisp", "high acid", "avoid oak"]

    if any(w in q for w in ["not sweet", "dry only", "no sweetness", "hate sweet"]):
        bias += ["dry", "high acid", "no sweetness"]

    if any(w in q for w in ["spicy", "thai", "sichuan", "heat"]):
        bias += ["spicy food", "high acid", "low tannin"]

    if any(w in q for w in ["steak", "burger", "bbq", "red meat"]):
        bias += ["high tannin", "cabernet", "red meat"]

    return " | ".join(bias + [user_query])

def retrieve(query: str, k: int = 5):
    collection = get_collection()
    biased_query = add_retrieval_bias(query)
    res = collection.query(query_texts=[biased_query], n_results=k)

    hits = []
    for i in range(len(res["ids"][0])):
        hits.append(
            {
                "id": res["ids"][0][i],
                "text": res["documents"][0][i],
                "meta": res["metadatas"][0][i],
            }
        )
    return hits

# -------------------------
# Answer generation
# -------------------------
def answer(query: str, k: int = 5):
    hits = retrieve(query, k)

    context = ""
    for i, h in enumerate(hits, start=1):
        src = h["meta"]["source"]
        ci = h["meta"]["chunk_index"]
        context += f"[{i}] {src} (chunk {ci})\n{h['text']}\n\n"

    prompt = f"""
You are a friendly sommelier assistant.
Answer using ONLY the context below.
If the context is insufficient, say so.
Structure your answer as:

1. Recommendation
2. Why this works
3. Food pairing notes
4. What to avoid
5. Sources (cite like [1], [2])

Question: {query}

Context:
{context}
""".strip()

    response = client.responses.create(
        model="gpt-4.1-mini",
        input=prompt,
    )

    return response.output_text

# -------------------------
# CLI
# -------------------------
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Wine RAG Demo")
    parser.add_argument("--index", action="store_true", help="Index documents")
    parser.add_argument("--ask", type=str, help="Ask a wine question")
    parser.add_argument("--k", type=int, default=5)

    args = parser.parse_args()

    if args.index:
        index_docs()

    if args.ask:
        result = answer(args.ask, args.k)
        print("\nANSWER:\n")
        print(result)