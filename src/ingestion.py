import os

from dotenv import load_dotenv
from langchain_ollama import OllamaEmbeddings
from langchain_unstructured import UnstructuredLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_pinecone import PineconeVectorStore

load_dotenv()

if __name__ == "__main__":
    print("Starting ingestion process...")

    loader = UnstructuredLoader(
        file_path="data/prophet_mohammed.txt",
        chunking_strategy="basic",
        max_characters=10000000,
        overlap=100
    )

    # Load the document
    document = loader.load()

    print("Document loaded successfully. Splitting into chunks...")
    # print(document)

    text_splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=0)
    chunks = text_splitter.split_documents(document)

    print("Chunks created successfully. Number of chunks:", len(chunks))
    # print(chunks)

    print("Embedding chunks...")
    embeddings = OllamaEmbeddings(model="nomic-embed-text")

    print("Inserting chunks into vector store...")
    PineconeVectorStore.from_documents(chunks, embeddings, index_name=os.getenv("INDEX_NAME"))

    print("Ingestion process completed successfully.")