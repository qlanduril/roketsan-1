import os
from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient, models

load_dotenv()

RAW_DATA_DIR = os.path.join(os.path.dirname(__file__), "raw_data")
DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
COLLECTION_NAME = "multi_doc_workshop"
QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
LOCAL_QDRANT_PATH = os.path.join(os.path.dirname(__file__), "qdrant_local")

def extract_pdf_text(pdf_path):
    try:
        from pypdf import PdfReader
        reader = PdfReader(pdf_path)
        pages = []
        for i, page in enumerate(reader.pages):
            text = page.extract_text()
            if text:
                pages.append(text)
        return "\n\n".join(pages)
    except Exception as e:
        print(f"Error reading PDF {pdf_path}: {e}")
        return ""

def load_all_documents():
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150,
        separators=["\n\n", "\n", ". ", " ", ""]
    )

    all_docs = []

    # Document 1: Samsun'dan Önce Bilinmeyen 6 Ay
    doc1_path = os.path.join(DATA_DIR, "samsundan_once_6_ay.txt")
    if os.path.exists(doc1_path):
        with open(doc1_path, "r", encoding="utf-8") as f:
            text1 = f.read()
    else:
        text1 = extract_pdf_text(os.path.join(RAW_DATA_DIR, "alevcoskun6ay.pdf"))

    if text1:
        docs1 = splitter.create_documents(
            [text1],
            metadatas=[{"doc_id": "6ay", "source": "Samsun'dan Önce Bilinmeyen 6 Ay"}] * 1
        )
        for doc in docs1:
            doc.metadata["doc_id"] = "6ay"
            doc.metadata["source"] = "Samsun'dan Önce Bilinmeyen 6 Ay"
        print(f"Loaded {len(docs1)} chunks from 'Samsun'dan Önce Bilinmeyen 6 Ay'.")
        all_docs.extend(docs1)

    # Document 2: Nutuk
    doc2_pdf = os.path.join(RAW_DATA_DIR, "nutuk.pdf")
    if os.path.exists(doc2_pdf):
        print("Extracting text from nutuk.pdf...")
        text2 = extract_pdf_text(doc2_pdf)
        if text2:
            docs2 = splitter.create_documents(
                [text2],
                metadatas=[{"doc_id": "nutuk", "source": "Nutuk"}] * 1
            )
            for doc in docs2:
                doc.metadata["doc_id"] = "nutuk"
                doc.metadata["source"] = "Nutuk"
            print(f"Loaded {len(docs2)} chunks from 'Nutuk'.")
            all_docs.extend(docs2)
        else:
            print("Warning: Could not extract text from nutuk.pdf.")
    else:
        print("Warning: nutuk.pdf not found in raw_data/")

    return all_docs

def get_qdrant_client():
    try:
        client = QdrantClient(url=QDRANT_URL, timeout=3.0)
        client.get_collections()
        print(f"Connected to Qdrant Docker container at {QDRANT_URL}")
        return client
    except Exception:
        print(f"Qdrant server not accessible at {QDRANT_URL}. Using local persistent storage at {LOCAL_QDRANT_PATH}")
        return QdrantClient(path=LOCAL_QDRANT_PATH)

def ingest():
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise ValueError("GOOGLE_API_KEY environment variable is missing.")

    docs = load_all_documents()
    if not docs:
        raise ValueError("No document content could be loaded for ingestion.")

    embeddings = GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-001",
        google_api_key=api_key
    )

    client = get_qdrant_client()

    # Re-create collection to index both documents cleanly
    if client.collection_exists(COLLECTION_NAME):
        print(f"Re-creating collection '{COLLECTION_NAME}' for multi-document ingestion...")
        client.delete_collection(COLLECTION_NAME)

    sample_vec = embeddings.embed_query("test")
    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=models.VectorParams(
            size=len(sample_vec),
            distance=models.Distance.COSINE
        )
    )

    print(f"Indexing {len(docs)} document chunks into Qdrant collection '{COLLECTION_NAME}'...")
    vector_store = QdrantVectorStore(
        client=client,
        collection_name=COLLECTION_NAME,
        embedding=embeddings
    )
    vector_store.add_documents(docs)
    print("Multi-document ingestion completed successfully!")
    return vector_store

if __name__ == "__main__":
    ingest()
