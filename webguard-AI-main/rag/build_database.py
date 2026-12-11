import chromadb
from sentence_transformers import SentenceTransformer
from pathlib import Path

# STEP 1: Define project folders

BASE_DIR = Path(__file__).resolve().parent

KNOWLEDGE_DIR = BASE_DIR / "knowledge_base"

DB_DIR = BASE_DIR / "chroma_db"


# STEP 2: Load the embedding model

print("Loading embedding model...")

model = SentenceTransformer("all-MiniLM-L6-v2")


# STEP 3: Create ChromaDB client

client = chromadb.PersistentClient(
    path=str(DB_DIR)
)


# STEP 4: Create a collection

collection = client.get_or_create_collection(
    name="historical_incidents",
    metadata={"hnsw:space": "cosine"}
)


# STEP 5: Read incident documents

documents = []

ids = []

metadatas = []

for file in sorted(KNOWLEDGE_DIR.glob("*.txt")):

    text = file.read_text(encoding="utf-8")

    documents.append(text)

    ids.append(file.stem)

    metadatas.append({
        "incident_id": file.stem,
        "source": file.name
    })


print("Total documents loaded:", len(documents))


# STEP 6: Generate embeddings

print("Generating embeddings...")

embeddings = model.encode(
    documents,
    normalize_embeddings=True,
    show_progress_bar=True
).tolist()


# STEP 7: Store documents and embeddings

collection.upsert(
    ids=ids,
    documents=documents,
    embeddings=embeddings,
    metadatas=metadatas
)


# STEP 8: Verify database

print("\nDatabase creation completed!")

print("Total stored incidents:", collection.count())

print("Embedding dimensions:", len(embeddings[0]))

print("Database location:", DB_DIR)