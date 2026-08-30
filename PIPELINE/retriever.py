from langchain_classic.retrievers import EnsembleRetriever, BM25Retriever, ContextualCompressionRetriever
from langchain_classic.retrievers.document_compressors import FlashrankRerank
from PIPELINE import vector_store


# from langchain_classic.retrievers.contextual_compression import ContextualCompressionRetriever
# from langchain_classic.retrievers.document_compressors import CrossEncoderReranker
# from langchain_community.cross_encoders import HuggingFaceCrossEncoder

# all_chunks = []

# def register_chunks(chunks):
#     all_chunks.extend(chunks)

import os
from dotenv import load_dotenv 
import cohere

load_dotenv()

co = cohere.Client(os.getenv("COHERE_API_KEY"))


def set_hybrid_retriever(
        chunk_data,
        top_n: int = 5,
        k: int = 10,
        bm25_weight: float = 0.5,
        vector_weight:float = 0.5
        ):
    
    bm25 = BM25Retriever.from_documents(chunk_data)
    bm25.k = k

    vector = vector_store.vectorstore.as_retriever(search_kwargs={"k": k})

    
    hybrid =  EnsembleRetriever(
        retrievers=[bm25, vector],
        weights=[bm25_weight,vector_weight]
    )

    # reranker= ContextualCompressionRetriever(
    #     base_compressor=FlashrankRerank(top_n=3, model="rank-T5-flan"),
    #     base_retriever=hybrid
    # )

    return hybrid


def rerank_documents(query, docs, top_n=3):
    documents = rerank_doc = [
    doc.page_content.strip()
    for doc in docs
    if doc.page_content and doc.page_content.strip()
]

    results = co.rerank(
        query=query,
        documents=documents,
        top_n=top_n,
        model="rerank-v4.0-pro"
    )
    reranked_docs = []

    for result in results.results:

        doc = docs[result.index]

        doc.metadata["rerank_score"] = result.relevance_score

        reranked_docs.append(doc)
        
    return reranked_docs
    
    