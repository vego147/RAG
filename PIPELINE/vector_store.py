from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from pathlib import Path
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

vectorstore = Chroma(
    collection_name="Docs",
    embedding_function=embeddings,
    persist_directory="storage/chroma"
)

def search_vector_db(user_query):

    return vectorstore.similarity_search(
        user_query,
        k=5
    )



def get_sources(docs):
    sources = []
    
    for doc in docs:
        full_source = doc.metadata.get("source", "Unknown")
        filename = Path(full_source).name if full_source != "Unknown" else "Unknown"

        if "_" in filename:
            filename = filename.split("_", 1)[1]
        sources.append({
            "source": filename,
            "relevance_score": doc.metadata.get("rerank_score"),
            "page": doc.metadata.get("page", 0) + 1 
        })
    return sources