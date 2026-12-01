import os
import sqlite3
from pathlib import Path

import sqlite_vec
from google import genai
from dotenv import load_dotenv

load_dotenv(".env")

client = genai.Client(
    api_key=os.environ["GEMINI_API_KEY"]
)

LLM_MODEL = "gemini-3.5-flash-lite"

# Discover an available embedding model
models = [
    m.name for m in client.models.list()
    if "embedcontent" in [
        a.lower().replace("_", "")
        for a in (m.supported_actions or [])
    ]
]

if not models:
    raise RuntimeError("No embedding model available.")

EMBED_MODEL = next(
    (m for m in models
     if m.endswith("/gemini-embedding-001")),
    models[0]
)

print("Embedding model:", EMBED_MODEL)


# 1. Load documents and create chunks
chunks = []

for path in sorted(Path("documents").glob("*.txt")):
    for paragraph in path.read_text().split("\n\n"):
        if paragraph.strip():
            chunks.append({
                "source": path.name,
                "text": paragraph.strip()
            })

print("Total chunks:", len(chunks))


# 2. Generate embeddings
def embed(text):
    response = client.models.embed_content(
        model=EMBED_MODEL,
        contents=text
    )
    return response.embeddings[0].values


vectors = [embed(chunk["text"]) for chunk in chunks]

dimension = len(vectors[0])
print("Embedding dimension:", dimension)


# 3. Store embeddings in a vector database
db = sqlite3.connect("furniture.db")

db.enable_load_extension(True)
sqlite_vec.load(db)
db.enable_load_extension(False)

db.execute("DROP TABLE IF EXISTS vectors")
db.execute("DROP TABLE IF EXISTS chunks")

db.execute("""
    CREATE TABLE chunks (
        id INTEGER PRIMARY KEY,
        source TEXT,
        content TEXT
    )
""")

db.execute(f"""
    CREATE VIRTUAL TABLE vectors USING vec0(
        embedding float[{dimension}]
        distance_metric=cosine
    )
""")

for i, (chunk, vector) in enumerate(
    zip(chunks, vectors), start=1
):
    db.execute(
        "INSERT INTO chunks VALUES (?, ?, ?)",
        (i, chunk["source"], chunk["text"])
    )

    db.execute(
        "INSERT INTO vectors(rowid, embedding) VALUES (?, ?)",
        (i, sqlite_vec.serialize_float32(vector))
    )

db.commit()

print("Vector database created.")


# 4. Semantic retrieval
def retrieve(question, k=2):

    query_vector = embed(question)

    matches = db.execute("""
        SELECT rowid, distance
        FROM vectors
        WHERE embedding MATCH ?
        AND k = ?
        ORDER BY distance
    """, (
        sqlite_vec.serialize_float32(query_vector),
        k
    )).fetchall()

    results = []

    for rowid, distance in matches:
        source, content = db.execute(
            "SELECT source, content FROM chunks WHERE id = ?",
            (rowid,)
        ).fetchone()

        results.append({
            "source": source,
            "text": content,
            "distance": distance
        })

    return results


# 5. Generate grounded answers
def ask(question):

    results = retrieve(question)

    print("\nQuestion:", question)
    print("\nRetrieved chunks:")

    for item in results:
        print(
            item["source"],
            "Distance:",
            round(item["distance"], 4)
        )
        print(item["text"])

    context = "\n\n".join(
        f'Source: {r["source"]}\n{r["text"]}'
        for r in results
    )

    prompt = f"""
Answer the question using only the context below.
Do not invent information.
If the answer is not in the context,
say that the information is not available.
Mention the source filename when answering.

Context:
{context}

Question:
{question}
"""

    response = client.models.generate_content(
        model=LLM_MODEL,
        contents=prompt
    )

    print("\nAnswer:", response.text)
    print("-" * 50)


# 6. Test the RAG application
if __name__ == "__main__":

    questions = [
        "How much does the beige sofa cost?",
        "Can I return furniture after delivery?",
        "What is the furniture warranty period?"
    ]

    for question in questions:
        ask(question)

    db.close()
