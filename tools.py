from langchain_core.tools import tool
from rag import get_segmented_context, get_vector_store
from qdrant_client import models

@tool
def search_samsun_6_ay(query: str) -> str:
    """Alev Coşkun'un 'Samsun'dan Önce Bilinmeyen 6 Ay' adlı kitabında arama yapar.
    Mustafa Kemal'in İstanbul'daki 6 aylık siyasi ve gizli faaliyetleri için bu aracı kullanın."""
    try:
        vector_store = get_vector_store()
        filter_6ay = models.Filter(
            must=[
                models.FieldCondition(
                    key="metadata.doc_id",
                    match=models.MatchValue(value="6ay")
                )
            ]
        )
        results = vector_store.similarity_search(query, k=4, filter=filter_6ay)
        if not results:
            return "Samsun'dan Önce Bilinmeyen 6 Ay dokümanında ilgili içerik bulunamadı."
        return "\n\n---\n\n".join([d.page_content for d in results])
    except Exception as e:
        return f"Arama hatası: {e}"

@tool
def search_nutuk(query: str) -> str:
    """Mustafa Kemal Atatürk'ün 'Nutuk' eserinde arama yapar.
    Milli Mücadele, Samsun'a çıkış ve sonrası gelişmelere dair doğrudan Atatürk'ün kendi anlatımı için bu aracı kullanın."""
    try:
        vector_store = get_vector_store()
        filter_nutuk = models.Filter(
            must=[
                models.FieldCondition(
                    key="metadata.doc_id",
                    match=models.MatchValue(value="nutuk")
                )
            ]
        )
        results = vector_store.similarity_search(query, k=4, filter=filter_nutuk)
        if not results:
            return "Nutuk dokümanında ilgili içerik bulunamadı."
        return "\n\n---\n\n".join([d.page_content for d in results])
    except Exception as e:
        return f"Arama hatası: {e}"

@tool
def compare_both_documents(query: str) -> str:
    """Hem 'Samsun'dan Önce Bilinmeyen 6 Ay' hem de 'Nutuk' dokümanlarında eşzamanlı arama yapar.
    İki dokümanı karşılaştırmak, ortak veya farklı bilgileri tespit etmek için bu aracı kullanın."""
    return get_segmented_context(query, k=3)
