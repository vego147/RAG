from uuid import uuid4
from fastapi import FastAPI, UploadFile as UF, File, HTTPException
from pathlib import Path
from typing import Annotated
from pydantic import WithJsonSchema, BaseModel
from PIPELINE import vector_store, ingestion, chain, retriever
import os
from dotenv import load_dotenv

load_dotenv()

app = FastAPI()

app.state.retriever = None 

UPLOAD_DIR = Path("storage/uploads")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


UploadFiles = Annotated[UF, WithJsonSchema({"type": "string", "format": "binary"})]


class Question(BaseModel):
    question: str



@app.get("/")
async def read_root():
    return {"message": "(╥﹏╥)RAG APP.... Please use /docs in url"}


@app.post("/uploadfile")
async def upload_document(files: Annotated[list[UploadFiles], File()]):
    allowed_types = [
    "application/pdf",
    "text/plain"
    ]

    uploaded_files = []
    uploaded_paths = []

    for f in files:
        if f.content_type not in allowed_types:
            raise HTTPException(
                status_code=400,
                detail="File type not allowed. ONLY PDF and TXT files are allowed.")

        file_id = uuid4().hex[:5]

        filename = f"{file_id}_{f.filename}"

        file_path = UPLOAD_DIR / filename


        with open(file_path, "wb") as buffer:
            buffer.write(await f.read())

        uploaded_paths.append(file_path)
            
        uploaded_files.append({
            "message": "File uploaded successfully",
            "filename": f.filename,
            "content_type": f.content_type,
            "saved_as": str(file_path)
        })

    documents = ingestion.load_document(uploaded_paths)   

    chunks = ingestion.split_documents(documents)  

    vector_store.vectorstore.add_documents(chunks)
    all_documents = ingestion.load_document(
        list(UPLOAD_DIR.iterdir())
    )

    all_chunks = ingestion.split_documents(
        all_documents
    )

    hybrid = retriever.set_hybrid_retriever(chunk_data=all_chunks)

    app.state.retriever = hybrid

    return {
        "message":"Documents Uploaded Sucessfully.",
        "files": uploaded_files
    }



@app.post("/query")
async def ask(request:Question):
    if app.state.retriever is None:
        raise HTTPException(
            status_code=400,
            detail="Please upload a document before asking questions."
        )
    
    docs = app.state.retriever.invoke(request.question)
    docs = retriever.rerank_documents(
        query=request.question,
        docs=docs,
        top_n=3
    )
    sources = vector_store.get_sources(docs)
    answer = chain.document_chain.invoke({
        "input": request.question,
        "context": docs
    })


    return{
        "questions": request.question,
        "answer": answer,
        "citations": sources
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)