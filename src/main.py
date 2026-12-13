import os
from dotenv import load_dotenv
from operator import itemgetter

from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_pinecone import PineconeVectorStore
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.messages import HumanMessage
from langchain_core.output_parsers import StrOutputParser
load_dotenv()

print("Initializing LangChain RAG components...")

# Initialize embeddings
embeddings = OllamaEmbeddings(model="nomic-embed-text:latest")

# Initialize llm
llm = ChatOllama(model="qwen3:8b", temperature=0)

# Initialize vector store
vector_store = PineconeVectorStore(index_name=os.getenv("INDEX_NAME"),
                                   embedding=embeddings,
                                   )

# Initialize retriever - get the top 3 most relevant documents
retriever = vector_store.as_retriever(search_kwargs={"k": 3})

prompt_template = ChatPromptTemplate.from_template(
    """
        Answer the question strictly based on the following context:
        {context},
        Question: {question}
        Provide a detailed answer based on the context.
    """
)

def format_context(docs):
    """Format the context documents into a single string for the prompt"""
    return "\n\n".join(doc.page_content for doc in docs)

def retrieval_chain_without_lcel(query: str) -> str:
    """
    Simple retrieval chain without LCEL.
    Manually retrieves documents, formats them, and generates a response.

    Limitations:
    - Manual step-by-step execution
    - No built-in streaming support
    - No async support without additional code
    - Harder to compose with other chains
    - More verbose and error-prone
    """

    # step 1: retrieve the most relevant documents
    docs = retriever.invoke(query)

    # step 2: format the context into a single string for the prompt
    context = format_context(docs)

    # step 3: format the prompt for the llm
    messages = prompt_template.format_messages(context=context, question=query)

    # step 4: generate the response
    response = llm.invoke(messages)

    return response.content

def retrieval_chain_with_lcel():

    """
    Create a retrieval chain using LCEL (LangChain Expression Language).
    Returns a chain that can be invoked with {"question": "..."}

    Advantages over non-LCEL approach:
    - Declarative and composable: Easy to chain operations with pipe operator (|)
    - Built-in streaming: chain.stream() works out of the box
    - Built-in async: chain.ainvoke() and chain.astream() available
    - Batch processing: chain.batch() for multiple inputs
    - Type safety: Better integration with LangChain's type system
    - Less code: More concise and readable
    - Reusable: Chain can be saved, shared, and composed with other chains
    - Better debugging: LangChain provides better observability tools
    """

    chain = (RunnablePassthrough.assign(
        context= itemgetter("question") 
        | retriever 
        | format_context
       )
       | prompt_template 
       | llm 
       | StrOutputParser()
    )

    return chain






if __name__ == "__main__":
    # question = "Which part of a sheep did Prophet Muhammad s.a.w. favor eating, according to Sayyidatina Aisyah r.a.?"
    # response = retrieval_chain_without_lcel(question)

    # print(f"Answer: {response}")
    
    # question = "Who are buried alongside Prophet Muhammad s.a.w. under the Green Dome in Masjid An-Nabawi?"
    question = "How did Prophet Muhammad s.a.w. interact with his daughter Fatimah and his grandchildren Hassan and Hussein?"
    response_chain = retrieval_chain_with_lcel()
    response = response_chain.invoke({"question": question})
    print(f"Answer: {response}")
