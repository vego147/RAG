# Hybrid RAG Document Q&A

A Retrieval-Augmented Generation (RAG) application that allows users to upload documents and ask questions about their content through a FastAPI API.

The system combines semantic search, keyword-based search, and Cohere reranking to improve retrieval quality before generating an answer with an LLM.

## Features

- PDF and TXT document upload
- Multiple file uploads
- Document ingestion and chunking
- Semantic search using Chroma
- Keyword search using BM25
- Hybrid retrieval using EnsembleRetriever
- Cohere document reranking
- Top-K document selection before LLM generation
- Source and page metadata preservation
- LLM-based question answering
- FastAPI REST API
- Persistent Chroma vector database

## RAG Architecture

```text
                    User Query
                        |
                        v
                FastAPI /query
                        |
                        v
              Hybrid Retrieval
                /           \
               /             \
            BM25            Chroma
        Keyword Search   Semantic Search
               \             /
                \           /
                 v         v
              EnsembleRetriever
                      |
                      v
              Candidate Documents
                      |
                      v
                Cohere Reranker
                      |
                    Top 3
                      |
                      v
                     LLM
                      |
              +-------+-------+
              |               |
              v               v
           Answer          Sources
```

## How It Works

### 1. Document Upload

Users can upload PDF or TXT files through the `/uploadfile` endpoint.

Uploaded files are stored in:

```text
storage/uploads/
```

Each uploaded file is given a unique ID to prevent filename collisions.

### 2. Document Ingestion

Uploaded documents are loaded and converted into LangChain `Document` objects.

The documents are then split into smaller chunks for retrieval.

Basic metadata such as source file and page number is preserved with each chunk.

### 3. Vector Search

Document chunks are converted into embeddings and stored in Chroma.

Chroma performs semantic similarity search, allowing documents to be retrieved based on meaning.

### 4. BM25 Search

The document chunks are also indexed using BM25.

BM25 is useful for exact keyword and terminology matching, especially for policies, numbers, names, dates, and specific phrases.

### 5. Hybrid Retrieval

BM25 and Chroma are combined using LangChain's `EnsembleRetriever`.

```text
BM25
  |
  |----\
  |     \
  |      EnsembleRetriever
  |     /
Chroma /
```

The retrievers use configurable weights:

```python
bm25_weight = 0.5
vector_weight = 0.5
```

### 6. Cohere Reranking

Documents retrieved by the hybrid retriever are passed to Cohere's reranking model.

The reranker evaluates document relevance against the user's query and selects the most relevant documents.

Current configuration:

```python
k = 10
top_n = 3
```

```text
Hybrid Retrieval
       |
       v
Candidate Documents
       |
       v
Cohere Reranker
       |
       v
    Top 3
       |
       v
      LLM
```

### 7. LLM Generation

Only the top-ranked documents are provided to the LLM as context.

```python
answer = chain.document_chain.invoke({
    "input": question,
    "context": docs
})
```

This reduces unnecessary context and allows the LLM to focus on the most relevant information.

## Project Structure

```text
RAG/
│
├── PIPELINE/
│   ├── chain.py
│   ├── ingestion.py
│   ├── retriever.py
│   └── vector_store.py
│
├── storage/
│   ├── uploads/
│   └── chroma/
│
├── main.py
├── requirements.txt
├── .env
├── .gitignore
└── README.md
```

## Tech Stack

| Component | Technology |
|---|---|
| Language | Python |
| API Framework | FastAPI |
| LLM Framework | LangChain |
| Vector Database | Chroma |
| Keyword Retrieval | BM25 |
| Hybrid Retrieval | EnsembleRetriever |
| Reranking | Cohere Rerank |
| Document Processing | LangChain Document Loaders |
| API Server | Uvicorn |

## Installation

### Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/YOUR_REPOSITORY.git
cd YOUR_REPOSITORY
```

### Create a virtual environment

```bash
python -m venv .venv
```

Linux/macOS:

```bash
source .venv/bin/activate
```

Windows:

```bash
.venv\Scripts\activate
```

### Install dependencies

```bash
pip install -r requirements.txt
```

## Environment Variables

Create a `.env` file in the project root:

```env
COHERE_API_KEY=your_cohere_api_key
```

Add any additional API keys required by your LLM and embedding configuration.

Never commit your `.env` file or API keys to GitHub.

Example `.gitignore`:

```gitignore
.env
.venv/
storage/uploads/
storage/chroma/
__pycache__/
```

## Running the Application

```bash
uvicorn main:app --reload
```

The API will be available at:

```text
http://127.0.0.1:8000
```

Interactive API documentation:

```text
http://127.0.0.1:8000/docs
```

## API Endpoints

### GET `/`

Checks whether the application is running.

### POST `/uploadfile`

Uploads one or more PDF/TXT documents.

The documents are:

1. Saved locally
2. Loaded
3. Split into chunks
4. Added to Chroma
5. Used to build the hybrid retriever

### POST `/query`

Ask a question about the uploaded documents.

Example request:

```json
{
    "question": "How many days can I take leave for being sick?"
}
```

Query pipeline:

```text
Question
   |
   v
BM25 + Vector Search
   |
   v
Hybrid Retrieval
   |
   v
Cohere Reranking
   |
   v
Top 3 Documents
   |
   v
LLM
   |
   v
Answer + Sources
```

## Why Hybrid Retrieval?

Semantic search and keyword search have different strengths.

Semantic search is useful when the query and document use different wording but refer to the same concept.

BM25 is useful when the query contains specific terms or phrases.

For example:

```text
Query:
"What is the notice period?"
```

BM25 can strongly benefit from an exact match such as:

```text
"notice period"
```

while semantic search can retrieve related content even when the wording differs.

Combining both approaches provides more robust retrieval.

## Current Limitations

- Limited document format support
- Primarily text-based document processing
- Limited handling of images and tables
- Basic chunking strategy
- BM25 index is maintained in memory
- External API dependency for reranking and LLM generation
- Limited error handling
- No authentication
- No retrieval evaluation framework
- No relevance threshold for unanswered questions

## Scope of Improvement

### More File Formats

Support additional formats such as:

- DOCX
- PPTX
- CSV
- HTML
- Markdown
- Scanned documents

### Complex Document Understanding

Integrate tools such as Docling to handle:

- Tables
- Images
- Charts
- Research papers
- Technical documentation
- Equations
- Complex layouts
- Scanned pages

### Improved Chunking

Improve chunking by preserving:

- Section
- Subsection
- Heading
- Page
- Document hierarchy

Each chunk can also receive a deterministic Chunk ID for duplicate detection.

### Duplicate Detection

Use document and chunk hashes to prevent duplicate content from being inserted into the vector database.

```text
File
 |
 v
Hash
 |
 v
Already Indexed?
 |          |
Yes        No
 |          |
Skip      Process
```

### Persistent BM25 Index

Persist the BM25 corpus/index locally so the retriever does not need to be completely rebuilt whenever the application restarts.

### Local Model Fallback

Implement local models as a fallback when external APIs are unavailable.

```text
External API
     |
     v
Available?
  /     \
Yes      No
 |       |
API    Local Model
```

This can be implemented for the LLM, embeddings, and reranking.

### Improved Source Handling

Sources should only be displayed when the retrieved context is sufficiently relevant to the final answer.

If the system cannot answer a question from the uploaded documents, it should clearly state that the information was not found instead of displaying unrelated sources.

### Relevance Threshold

Use reranking scores to determine whether retrieved documents are relevant enough to answer the query.

```text
Query
  |
  v
Reranking
  |
  v
Relevance Score
  |
  +---- High ----> Generate Answer
  |
  +---- Low -----> Information Not Found
```

### Better Error Handling

Implement structured error handling and logging for:

- File upload failures
- Invalid files
- Document parsing errors
- Chunking errors
- Embedding failures
- Vector database errors
- Reranking API failures
- LLM API failures

### RAG Evaluation

Create a benchmark dataset containing:

```text
Question
Expected Answer
Expected Source
Expected Page
```

Compare:

- BM25
- Vector Search
- Hybrid Search
- Hybrid + Reranking

Useful metrics include:

- Recall@K
- Precision@K
- MRR
- Answer correctness
- Citation accuracy

## Roadmap

```text
[x] PDF/TXT ingestion
[x] Document chunking
[x] Vector search
[x] BM25 retrieval
[x] Hybrid retrieval
[x] Cohere reranking
[x] Source metadata

[ ] More document formats
[ ] Complex document processing
[ ] Improved chunking
[ ] Chunk/document deduplication
[ ] Persistent BM25 index
[ ] Local model fallback
[ ] Relevance thresholds
[ ] Better error handling
[ ] RAG evaluation
[ ] Authentication
[ ] Docker deployment
[ ] Production deployment
```

## License

This project is intended for educational and internship purposes.
