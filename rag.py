
# ==============================
# IMPORT LIBRARIES
# ==============================

from uuid import uuid4
from pathlib import Path
from dotenv import load_dotenv
import os

from langchain_community.document_loaders import UnstructuredURLLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_groq import ChatGroq
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings


# ==============================
# ENVIRONMENT CONFIGURATION
# ==============================

load_dotenv()

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 100

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

VECTORSTORE_DIR = Path(__file__).parent / "resources" / "vectorstore"

COLLECTION_NAME = "web_assistant"

llm = None
vector_store = None


# ==============================
# INITIALIZE LLM AND VECTOR DB
# ==============================

def initialize_components():

    global llm, vector_store

    # Initialize Groq LLM
    if llm is None:

        if not os.getenv("GROQ_API_KEY"):
            raise ValueError(
                "GROQ_API_KEY is missing. Configure it in .env or Streamlit Secrets."
            )

        llm = ChatGroq(
            model="openai/gpt-oss-120b",
            temperature=0.7,
            max_tokens=1000
        )

    # Initialize embeddings and ChromaDB
    if vector_store is None:

        embeddings = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL
        )

        # Verify embedding generation
        test_embedding = embeddings.embed_documents(
            ["Testing embedding generation"]
        )

        if not test_embedding or not test_embedding[0]:
            raise ValueError("Embedding generation failed.")

        print(
            "Embedding dimensions:",
            len(test_embedding[0])
        )

        # Create vectorstore directory
        VECTORSTORE_DIR.mkdir(
            parents=True,
            exist_ok=True
        )

        # Initialize ChromaDB
        vector_store = Chroma(
            collection_name=COLLECTION_NAME,
            embedding_function=embeddings,
            persist_directory=str(VECTORSTORE_DIR)
        )

    return llm, vector_store


# ==============================
# PROCESS WEBSITE URLS
# ==============================

def process_urls(urls):

    yield "Initializing components..."

    initialize_components()

    # Validate URLs
    urls = [
        url.strip()
        for url in urls
        if url and url.strip()
    ]

    if not urls:
        raise ValueError("Please provide at least one valid URL.")

    yield "Loading data from websites..."

    loader = UnstructuredURLLoader(urls=urls)

    documents = loader.load()

    if not documents:
        raise ValueError("No content extracted from the given URLs.")

    # Remove empty documents
    documents = [
        doc for doc in documents
        if doc.page_content and doc.page_content.strip()
    ]

    if not documents:
        raise ValueError("Website content is empty.")

    yield "Splitting website content into chunks..."

    # Text splitter
    splitter = RecursiveCharacterTextSplitter(
        separators=["\n\n", "\n", ".", " "],
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP
    )

    docs = splitter.split_documents(documents)

    # Remove empty chunks
    docs = [
        doc for doc in docs
        if doc.page_content and doc.page_content.strip()
    ]

    if not docs:
        raise ValueError("No text chunks generated.")

    # Generate unique IDs
    ids = [
        str(uuid4())
        for _ in range(len(docs))
    ]

    print("Loaded documents:", len(documents))
    print("Generated chunks:", len(docs))
    print("Generated IDs:", len(ids))

    if len(docs) != len(ids):
        raise ValueError("Document and ID counts do not match.")

    yield "Generating embeddings and storing data..."

    # Store documents in ChromaDB
    vector_store.add_documents(
        documents=docs,
        ids=ids
    )

    yield "Website data successfully stored in ChromaDB!"


# ==============================
# GENERATE ANSWER USING RAG
# ==============================

def generate_answer(query):

    if not query or not query.strip():
        raise ValueError("Please enter a valid question.")

    # Initialize components if necessary
    initialize_components()

    # Check vector database
    if vector_store._collection.count() == 0:
        raise RuntimeError(
            "Vector database is empty. Please process website URLs first."
        )

    # Retrieve relevant documents
    retriever = vector_store.as_retriever(
        search_kwargs={"k": 4}
    )

    docs = retriever.invoke(query)

    if not docs:
        return "I don't know. No relevant information was found."

    # Combine retrieved chunks
    total_content = "\n\n".join(
        doc.page_content
        for doc in docs
        if doc.page_content.strip()
    )

    if not total_content:
        return "I don't know. No relevant information was found."

    # Create RAG prompt
    prompt = f"""
You are a helpful website analysis assistant.

Answer the user's question using ONLY the
provided website content.

Instructions:
1. Give clear and concise answers.
2. Do not hallucinate or invent information.
3. Do not use outside knowledge.
4. If the answer is unavailable, reply:
   "I don't know based on the provided website content."

Question:
{query}

Website Content:
{total_content}

Answer:
"""

    # Generate response
    response = llm.invoke(prompt)

    return response.content.strip()
