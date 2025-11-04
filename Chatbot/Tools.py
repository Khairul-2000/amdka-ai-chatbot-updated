# ---------------------------
# Product search tool
# ---------------------------
from langchain_core.tools import tool
import requests
import json
import os
from typing import List, Dict, Any

# Optional local vector store for RAG
try:
    import chromadb
    from chromadb.utils import embedding_functions
    # Optional local embedding fallback
    try:
        from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction  # type: ignore
    except Exception:
        SentenceTransformerEmbeddingFunction = None  # type: ignore
except Exception:
    chromadb = None
    embedding_functions = None
    SentenceTransformerEmbeddingFunction = None  # type: ignore




# ---------------------------
# RAG product search tool (Chroma + OpenAI embeddings)
# ---------------------------

VECTOR_DIR = os.environ.get("PRODUCT_VECTOR_DIR", os.path.join(os.path.dirname(os.path.dirname(__file__)), "vectorstore", "products"))
CHROMA_COLLECTION = os.environ.get("PRODUCT_COLLECTION", "products")
EMBED_MODEL = os.environ.get("EMBED_MODEL", "text-embedding-3-small")
PRODUCT_API = os.environ.get("PRODUCT_API", "http://10.10.7.108:3000/api/product/all?limit=10000")



# Setup the embedding model 
def _get_embedding_function():
    """Choose OpenAI embeddings if key is set, else fallback to SentenceTransformers."""
    if embedding_functions is None:
        raise RuntimeError("chromadb embedding_functions missing")

    openai_key = os.environ.get("OPENAI_API_KEY")
    force_local = os.environ.get("PRODUCT_EMBED_LOCAL", "false").lower() in {"1", "true", "yes"}

    if openai_key and not force_local:
        return embedding_functions.OpenAIEmbeddingFunction(
            api_key=openai_key,
            model_name=EMBED_MODEL,
        )

    if SentenceTransformerEmbeddingFunction is None:
        raise RuntimeError("SentenceTransformers not available. Set OPENAI_API_KEY or install 'sentence-transformers'.")

    st_model = os.environ.get("SENTENCE_TRANSFORMER_MODEL", "all-MiniLM-L6-v2")
    return SentenceTransformerEmbeddingFunction(model_name=st_model)



# Get or create Chroma collection
def _get_chroma_collection():
    if chromadb is None or embedding_functions is None:
        raise RuntimeError("chromadb is not installed. Please add 'chromadb' to requirement.txt and install dependencies.")

    os.makedirs(VECTOR_DIR, exist_ok=True)
    client = chromadb.PersistentClient(path=VECTOR_DIR)
    emb_fn = None
    conflict_msg = "Embedding function already exists"
    try:
        # Prefer to respect persisted embedding function if collection exists
        try:
            emb_fn = _get_embedding_function()
            collection = client.get_or_create_collection(name=CHROMA_COLLECTION, embedding_function=emb_fn)
        except Exception as e:
            # If there's a conflict with a persisted embedding function, reopen without overriding it
            if conflict_msg in str(e):
                collection = client.get_or_create_collection(name=CHROMA_COLLECTION)
                emb_fn = None  # rely on persisted config
            else:
                # fallback without embedding function if new signature mismatches
                collection = client.get_or_create_collection(name=CHROMA_COLLECTION)
    except TypeError:
        # Some chroma versions require passing embedding_function during add/query only
        collection = client.get_or_create_collection(name=CHROMA_COLLECTION)
        # only attach embedding function if we intentionally want to override
        if emb_fn is not None:
            collection._embedding_function = emb_fn  # type: ignore[attr-defined]
    return collection


def _build_product_document(p: Dict[str, Any]) -> str:
    name = p.get("product_name", "")
    desc = p.get("description", "")
    colors = ", ".join(p.get("colors", []) or [])
    sizes = ", ".join(p.get("sizes", []) or [])
    tags = ", ".join(p.get("tags", []) or []) if isinstance(p.get("tags"), list) else ""
    category = p.get("category", "")
    return f"Name: {name}\nDescription: {desc}\nColors: {colors}\nSizes: {sizes}\nTags: {tags}\nCategory: {category}"


def _fetch_all_products(max_limit: int = 10000) -> List[Dict[str, Any]]:
    """Fetch all products once for ingestion. Adjust params if your API supports paging."""
    try:
        resp = requests.get(
            PRODUCT_API,
            params={"limit": max_limit},
            timeout=30,
            headers={'Accept': 'application/json', 'Content-Type': 'application/json'}
        )

        print(f"Fetched products for ingestion. Status code: {resp.status_code}")
        print(f"Response size: {len(resp.content) if resp.content else 0} bytes")
        if resp.status_code != 200:
            return []
        data = resp.json()
        return data.get('data', []) or []
    except Exception:
        return []


def _ensure_index_populated(min_count: int = 1) -> int:
    """Ensure the vector index has data; if empty, ingest from API. Returns item count after ingestion."""
    collection = _get_chroma_collection()
    try:
        count = collection.count()  # type: ignore[attr-defined]
    except Exception:
        # Fallback if .count() is not available in older versions
        count = len(collection.get()["ids"])  # type: ignore[index]

    if count and count >= min_count:
        return count

    products = _fetch_all_products()
    if not products:
        return 0

    ids = []
    docs = []
    metas = []
    for p in products:
        pid = p.get("id") or p.get("_id") or p.get("uid")
        if not pid:
            continue
        ids.append(str(pid))
        docs.append(_build_product_document(p))
        # Chroma metadata must be scalars; store full product as JSON string
        try:
            product_json = json.dumps(p)
        except Exception:
            product_json = json.dumps({"id": pid})
        metas.append({
            "id": str(pid),
            "product_name": str(p.get("product_name", ""))[:512],
            "colors": ", ".join((p.get("colors") or []))[:256] if isinstance(p.get("colors"), list) else str(p.get("colors", ""))[:256],
            "sizes": ", ".join((p.get("sizes") or []))[:256] if isinstance(p.get("sizes"), list) else str(p.get("sizes", ""))[:256],
            "category": str((p.get("category", {}) or {}).get("category_name", p.get("category", "")))[:256],
            "product_json": product_json,
        })

    if not ids:
        return 0

    # Some chroma versions require embedding_function on add(); try both
    try:
        collection.add(ids=ids, documents=docs, metadatas=metas)  # type: ignore[arg-type]
    except Exception as e:
        # If add fails due to missing embedding function attachment, try re-open with the chosen embedding fn
        client = chromadb.PersistentClient(path=VECTOR_DIR)
        # If there is an embedding conflict, respect persisted config
        if "Embedding function already exists" in str(e):
            collection = client.get_or_create_collection(name=CHROMA_COLLECTION)
            collection.add(ids=ids, documents=docs, metadatas=metas)  # type: ignore[arg-type]
        else:
            try:
                emb_fn = _get_embedding_function()
                collection = client.get_or_create_collection(name=CHROMA_COLLECTION, embedding_function=emb_fn)
            except Exception:
                collection = client.get_or_create_collection(name=CHROMA_COLLECTION)
            collection.add(ids=ids, documents=docs, metadatas=metas)  # type: ignore[arg-type]

    try:
        return collection.count()  # type: ignore[attr-defined]
    except Exception:
        return len(collection.get()["ids"])  # type: ignore[index]


@tool
def product_search_rag(query: str) -> str:
    """Search products with RAG. Retrieves only the top relevant products instead of sending the full database."""
    print(f"RAG query: '{query}'")
    try:
        count = _ensure_index_populated(min_count=1)
        if count == 0:
            return json.dumps({
                "success": False,
                "error": "Product index is empty and ingestion failed. Please check the product API or try again later.",
                "data": []
            })

        collection = _get_chroma_collection()

        # Query top-k similar items
        k = int(os.environ.get("PRODUCT_RAG_K", "6"))
        # Some chroma versions support query with 'query_texts'
        try:
            results = collection.query(query_texts=[query], n_results=k)
        except Exception as e:
            # If query fails due to missing embedding function, try again using a re-open with persisted or chosen embedding fn
            client = chromadb.PersistentClient(path=VECTOR_DIR)
            if "Embedding function already exists" in str(e):
                collection = client.get_or_create_collection(name=CHROMA_COLLECTION)
            else:
                try:
                    emb_fn2 = _get_embedding_function()
                    collection = client.get_or_create_collection(name=CHROMA_COLLECTION, embedding_function=emb_fn2)
                except Exception:
                    collection = client.get_or_create_collection(name=CHROMA_COLLECTION)
            results = collection.query(query_texts=[query], n_results=k)

        metadatas: List[List[Dict[str, Any]]] = results.get("metadatas", [])  # type: ignore[assignment]
        if not metadatas or not metadatas[0]:
            return json.dumps({
                "success": True,
                "message": "No similar products found for your query.",
                "query": query,
                "data": []
            })

        # Extract embedded product dicts from metadata
        retrieved_products: List[Dict[str, Any]] = []
        for m in metadatas[0]:
            p = None
            if isinstance(m, dict):
                pj = m.get("product_json")
                if isinstance(pj, str) and pj:
                    try:
                        p = json.loads(pj)
                    except Exception:
                        p = None
            if p:
                retrieved_products.append(p)

        # Optionally, de-duplicate by id
        seen = set()
        unique_products = []
        for p in retrieved_products:
            pid = p.get("id") or p.get("_id") or p.get("uid")
            if not pid:
                continue
            if pid in seen:
                continue
            seen.add(pid)
            unique_products.append(p)

        print(f"RAG retrieved {len(unique_products)} unique products for query '{query}'")
        print(f"Products : {unique_products}")
        return json.dumps({
            "success": True,
            "message": f"RAG fetched {len(unique_products)} top products.",
            "query": query,
            "data": unique_products
        })
    except Exception as e:
        print(f"RAG error: {e}")
        return json.dumps({
            "success": False,
            "error": f"RAG search failed: {str(e)}",
            "data": []
        })