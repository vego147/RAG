from langchain_community.document_loaders import TextLoader, PyMuPDFLoader
from pathlib import Path
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document



def load_document(file_paths):

    documents = []
    for file_path in file_paths:

        extension = file_path.suffix.lower()

        if extension == '.pdf':
            loader = PyMuPDFLoader(str(file_path))
            loaded_docs = loader.load()
            for doc in loaded_docs:
                documents.append(
                    Document(
                        page_content=doc.page_content.strip(),
                        metadata={
                            "source": doc.metadata["source"],
                            "page": doc.metadata["page"]

                        }
                    )
                )
        elif extension == ".txt":
            loader = TextLoader(str(file_path), encoding="utf-8")
            loaded_docs = loader.load()
            for doc in loaded_docs:
                documents.append(
                    Document(
                        page_content=doc.page_content.strip(),
                        metadata={
                            "source": doc.metadata["source"],

                        }
                    )
                )
        else:
            continue


    return documents

# def load_document(upload_dir: Path):
#     documents = []
#     for file_path in upload_dir.iterdir():

#         if not file_path.is_file():
#             continue

#         extension = file_path.suffix.lower()

#         if extension == '.pdf':
#             loader = PyMuPDFLoader(str(file_path))
#             loaded_docs = loader.load()
#             for doc in loaded_docs:
#                 documents.append(
#                     Document(
#                         page_content=doc.page_content.strip(),
#                         metadata={
#                             "source": doc.metadata["source"],
#                             "page": doc.metadata["page"]

#                         }
#                     )
#                 )
#         elif extension == ".txt":
#             loader = TextLoader(str(file_path), encoding="utf-8")
#             loaded_docs = loader.load()
#             for doc in loaded_docs:
#                 documents.append(
#                     Document(
#                         page_content=doc.page_content.strip(),
#                         metadata={
#                             "source": doc.metadata["source"],

#                         }
#                     )
#                 )
#         else:
#             continue


#     return documents


def split_documents(documents:Document):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1200,
        chunk_overlap=200,
        length_function=len
    )

    chunks = text_splitter.split_documents(documents)
    return chunks


    

