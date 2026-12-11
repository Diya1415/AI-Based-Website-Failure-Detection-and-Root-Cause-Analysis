
from pathlib import Path
from functools import lru_cache

import chromadb
from sentence_transformers import SentenceTransformer


# --------------------------------------------------
# PATH CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
DB_DIR = BASE_DIR / "chroma_db"

COLLECTION_NAME = "historical_incidents"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"


# --------------------------------------------------
# LOAD EMBEDDING MODEL ONLY WHEN REQUIRED
# --------------------------------------------------

@lru_cache(maxsize=1)
def load_embedding_model():
    print("Loading RAG embedding model...")

    return SentenceTransformer(EMBEDDING_MODEL)


# --------------------------------------------------
# CONNECT TO CHROMADB
# --------------------------------------------------

@lru_cache(maxsize=1)
def get_collection():

    client = chromadb.PersistentClient(
        path=str(DB_DIR)
    )

    collection = client.get_collection(
        name=COLLECTION_NAME
    )

    return collection


# --------------------------------------------------
# RETRIEVE SIMILAR HISTORICAL INCIDENTS
# --------------------------------------------------

def retrieve_incidents(query, top_k=3):
    """
    Retrieve historical incidents similar to the
    supplied anomaly description.

    Returns a list of dictionaries containing:
    incident_id, source, similarity_distance,
    and historical_incident.
    """

    if not isinstance(query, str) or not query.strip():
        return []

    if not isinstance(top_k, int) or top_k <= 0:
        raise ValueError("top_k must be a positive integer.")

    # Connect to existing database
    collection = get_collection()

    total_incidents = collection.count()

    if total_incidents == 0:
        print("No historical incidents found in database.")
        return []

    # Load embedding model
    model = load_embedding_model()

    # Convert anomaly description into embedding
    query_embedding = model.encode(
        query,
        normalize_embeddings=True
    ).tolist()

    # Search for similar incidents
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(top_k, total_incidents),
        include=[
            "documents",
            "metadatas",
            "distances"
        ]
    )

    # Format results for LLM integration
    retrieved_incidents = []

    ids = results.get("ids", [[]])[0]
    documents = results.get("documents", [[]])[0]
    metadatas = results.get("metadatas", [[]])[0]
    distances = results.get("distances", [[]])[0]

    for i in range(len(documents)):

        metadata = metadatas[i] or {}

        incident = {
            "incident_id": ids[i],
            "source": metadata.get("source", "Unknown"),
            "similarity_distance": (
                float(distances[i])
                if distances and distances[i] is not None
                else None
            ),
            "historical_incident": documents[i]
        }

        retrieved_incidents.append(incident)

    print(
        f"Retrieved {len(retrieved_incidents)} "
        "historical incidents."
    )

    return retrieved_incidents
