import os
from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient, models

load_dotenv()

COLLECTION_NAME = "multi_doc_workshop"
QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
LOCAL_QDRANT_PATH = os.path.join(os.path.dirname(__file__), "qdrant_local")

def get_qdrant_client():
    try:
        client = QdrantClient(url=QDRANT_URL, timeout=3.0)
        client.get_collections()
        return client
    except Exception:
        return QdrantClient(path=LOCAL_QDRANT_PATH)

def get_vector_store():
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise ValueError("GOOGLE_API_KEY environment variable is missing.")

    embeddings = GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-001",
        google_api_key=api_key
    )

    client = get_qdrant_client()
    if not client.collection_exists(COLLECTION_NAME):
        raise ValueError(f"Collection '{COLLECTION_NAME}' not found.")

    return QdrantVectorStore(
        client=client,
        collection_name=COLLECTION_NAME,
        embedding=embeddings
    )

def get_segmented_context(query: str, k: int = 3) -> str:
    try:
        vector_store = get_vector_store()
        
        # 1. Similarity search for Document 1 (6ay)
        filter_6ay = models.Filter(
            must=[
                models.FieldCondition(
                    key="metadata.doc_id",
                    match=models.MatchValue(value="6ay")
                )
            ]
        )
        results_6ay = vector_store.similarity_search(query, k=k, filter=filter_6ay)
        
        # 2. Similarity search for Document 2 (nutuk)
        filter_nutuk = models.Filter(
            must=[
                models.FieldCondition(
                    key="metadata.doc_id",
                    match=models.MatchValue(value="nutuk")
                )
            ]
        )
        results_nutuk = vector_store.similarity_search(query, k=k, filter=filter_nutuk)
        
        # If filtered search returns empty due to metadata wrapper format, fallback to general search
        if not results_6ay and not results_nutuk:
            all_results = vector_store.similarity_search(query, k=k*2)
            results_6ay = [d for d in all_results if d.metadata.get("doc_id") == "6ay"]
            results_nutuk = [d for d in all_results if d.metadata.get("doc_id") == "nutuk"]
        
        context_6ay = "\n\n---\n\n".join([doc.page_content for doc in results_6ay]) if results_6ay else "Bu dokümandan ilgili bölüm bulunamadı."
        context_nutuk = "\n\n---\n\n".join([doc.page_content for doc in results_nutuk]) if results_nutuk else "Bu dokümandan ilgili bölüm bulunamadı."
        
        formatted_context = f"""=== DOKÜMAN 1: Samsun'dan Önce Bilinmeyen 6 Ay (Alev Coşkun) ===
{context_6ay}

=== DOKÜMAN 2: Nutuk (Mustafa Kemal Atatürk) ===
{context_nutuk}"""

        return formatted_context

    except Exception as e:
        print(f"RAG Retrieval notice: {e}")
        return "Vektör veritabanı bulunamadı veya henüz oluşturulmadı. Lütfen önce 'python3 ingest.py' çalıştırın."

def get_rag_user_prompt(user_query: str, k: int = 3) -> str:
    context = get_segmented_context(user_query, k=k)
    return f"""İki farklı tarihi dokümandan alınan kontekst aşağıda sunulmuştur:

{context}

[KULLANICI SORUSU]
{user_query}"""

if __name__ == "__main__":
    test_query = "Mustafa Kemal İstanbul'daki faaliyetleri hakkında ne anlatıyor?"
    print("Testing Multi-Document RAG retrieval for query:", test_query)
    print(get_rag_user_prompt(test_query))
