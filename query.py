import sys
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from config import (
    GROQ_API_KEY, LLM_MODEL, EMBEDDING_MODEL,
    CHROMA_DB_PATH, COLLECTION_NAME
)
load_dotenv()
from config import (
    GROQ_API_KEY, LLM_MODEL, EMBEDDING_MODEL,
    CHROMA_DB_PATH, COLLECTION_NAME
)

print(f"DEBUG key loaded: {GROQ_API_KEY[:10] if GROQ_API_KEY else 'NOT FOUND'}")
PROMPT_TEMPLATE = """
You are a helpful assistant. Answer the question using ONLY the context provided below.
If the answer is not in the context, say "I don't have enough information to answer that."

Context:
{context}

Question:
{question}

Answer:
"""

def query_documents(question: str):
    # Step 1: Load embedding model
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)

    # Step 2: Connect to existing ChromaDB
    db = Chroma(
        persist_directory=CHROMA_DB_PATH,
        embedding_function=embeddings,
        collection_name=COLLECTION_NAME
    )

    # Step 3: Set up retriever — fetch top 3 relevant chunks
    retriever = db.as_retriever(search_kwargs={"k": 3})

    # Step 4: Set up Groq
    llm = ChatGroq(
        model=LLM_MODEL,
        groq_api_key=GROQ_API_KEY,
        temperature=0.2
    )

    # Step 5: Build the prompt template
    prompt = PromptTemplate(
        template=PROMPT_TEMPLATE,
        input_variables=["context", "question"]
    )

    # Step 6: Build the chain using LCEL pipe operator
    # Flow: question → {retrieve context + pass question} → prompt → LLM → parse output
    chain = (
        {"context": retriever, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

    # Step 7: Run it
    print(f"\n Question: {question}")
    print(" Searching and generating answer...\n")
    result = chain.invoke(question)
    print(f" Answer: {result}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python query.py \"your question here\"")
        sys.exit(1)

    question = " ".join(sys.argv[1:])
    query_documents(question)