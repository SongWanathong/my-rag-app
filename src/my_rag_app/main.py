from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from numpy.linalg import norm
from openai import OpenAI
from pydantic import BaseModel
from pypdf import PdfReader

load_dotenv()
client = OpenAI()


class RagAnswer(BaseModel):
    answer: str
    cited_chunk_ids: list[int]
    has_enough_context: bool


def load_pdf(file_path: str) -> str:
    reader = PdfReader(Path(file_path))
    pages = [page.extract_text() or "" for page in reader.pages]
    return "\n\n".join(pages)


def split_text(text: str, chunk_size: int = 800, overlap: int = 150) -> list[str]:
    step = chunk_size - overlap
    # stop before a tail that would sit entirely inside the previous chunk's overlap
    starts = range(0, max(len(text) - overlap, 1), step)
    return [c for i in starts if (c := text[i : i + chunk_size]).strip()]


def embed_texts(texts: list[str]) -> list[np.ndarray]:
    res = client.embeddings.create(model="text-embedding-3-small", input=texts)
    return [np.array(item.embedding, dtype=np.float32) for item in res.data]


def cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    return float(np.dot(vec_a, vec_b) / (norm(vec_a) * norm(vec_b)))


def search(
    query: str, chunks: list[str], vectors: list[np.ndarray], top_k: int = 4
) -> list[tuple[int, str, float]]:
    query_vec = embed_texts([query])[0]
    scored = [
        (i, chunk, cosine_similarity(query_vec, vec))
        for i, (chunk, vec) in enumerate(zip(chunks, vectors))
    ]
    scored.sort(key=lambda item: item[2], reverse=True)
    return scored[:top_k]


def ask_rag(query: str, chunks: list[str], vectors: list[np.ndarray]) -> RagAnswer:
    hits = search(query, chunks, vectors)
    context = "\n\n".join(f"[chunk {i}]\n{chunk}" for i, chunk, _ in hits)
    completion = client.chat.completions.parse(
        model="gpt-4o-mini",
        messages=[
            {
                "role": "system",
                "content": (
                    "Answer using only the context below. Cite the chunk ids you used. "
                    "If the context is not enough, set has_enough_context to false.\n\n"
                    f"Context:\n{context}"
                ),
            },
            {"role": "user", "content": query},
        ],
        response_format=RagAnswer,
    )
    parsed = completion.choices[0].message.parsed
    if parsed is None:
        raise RuntimeError(completion.choices[0].message.refusal or "model returned no answer")
    return parsed


def main() -> None:
    raw_text = load_pdf("data/handbook.pdf")
    print(f"อ่าน PDF ได้ {len(raw_text)} ตัวอักษร")

    chunks = split_text(raw_text)
    print(f"ตัดได้ {len(chunks)} chunks")

    vectors = embed_texts(chunks)

    while True:
        q = input("\nคำถาม (พิมพ์ exit เพื่อออก): ").strip()
        if q.lower() in {"exit", "quit", ""}:
            break
        res = ask_rag(q, chunks, vectors)
        print(res.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
