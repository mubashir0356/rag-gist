# Code to get the dimension of the embeddings from the model(ollama)
# from langchain_ollama import OllamaEmbeddings
# embeddings = OllamaEmbeddings(model="nomic-embed-text:latest")
# sample_vector = embeddings.embed_query("Hello world")
# print(len(sample_vector))  # Should print the length of the embedding vector

import os
from dotenv import load_dotenv
from pinecone import Pinecone,ServerlessSpec

load_dotenv()

if __name__ == "__main__":
    # Initialize Pinecone
    pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
    index_name = os.getenv("INDEX_NAME")

    # Check if the index already exists
    if pc.has_index(index_name):
        print(f"Index '{index_name}' already exists. Deleting...")
        pc.delete_index(index_name)

    # Create a new index with the specified name and dimension
    pc.create_index(
        name=index_name,
        dimension=768,  # Dimension of the embeddings from the model
        metric="cosine",
        vector_type="dense",
        spec=ServerlessSpec(cloud="aws", region="us-east-1")
    )

    print(f"Index '{index_name}' created successfully.")