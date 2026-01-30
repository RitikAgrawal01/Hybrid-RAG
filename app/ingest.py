from langchain_community.document_loaders import CSVLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_community.vectorstores import FAISS
import os


def ingest_docs():
    loader = CSVLoader(file_path='data/test.csv',
                    encoding="utf-8")

    documents = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=100
    )

    chunks = splitter.split_documents(documents)

    print("Initializing embeddings...", flush=True)
    embeddings = OllamaEmbeddings(model="nomic-embed-text")

    # vectordb = FAISS.from_documents(
    #     chunks,
    #     embedding=embeddings
    # )
    
    print("Building FAISS index...", flush=True)
    vectordb = FAISS.from_documents(chunks[:500], embeddings)

    
    for i in range(500, len(chunks), 500):
        vectordb.add_documents(chunks[i:i+500])
        print(f"Embedded {i}/{len(chunks)} chunks", flush=True)


    os.makedirs("faiss_index", exist_ok=True)
    vectordb.save_local("faiss_index")

    print("✅ FAISS index built successfully", flush=True)
    
# if __name__ == "__main__":
import multiprocessing
multiprocessing.freeze_support()  # Windows fix
ingest_docs()