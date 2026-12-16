
# ==========================================
# SMART WEBSITE ANALYSIS USING RAG
# ==========================================

import os
from uuid import uuid4
from pathlib import Path
from dotenv import load_dotenv

import requests
from bs4 import BeautifulSoup

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_groq import ChatGroq
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings


# ==========================================
# CONFIGURATION
# ==========================================

load_dotenv()

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 100

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

COLLECTION_NAME = "web_assistant"

BASE_DIR = Path(__file__).parent

VECTORSTORE_DIR = BASE_DIR / "resources" / "vectorstore"

llm = None
vector_store = None
embeddings = None


# ==========================================
# INITIALIZE COMPONENTS
# ==========================================

def initialize_components():

    global llm, vector_store, embeddings

    # Initialize Groq LLM
    if llm is None:

        groq_api_key = os.getenv("GROQ_API_KEY")

        if not groq_api_key:
            raise ValueError(
                "GROQ_API_KEY is missing. "
                "Add it to Streamlit Cloud Secrets."
            )

        llm = ChatGroq(
            model="openai/gpt-oss-120b",
            temperature=0.7,
            max_tokens=1000,
            api_key=groq_api_key
        )

    # Initialize Hugging Face embeddings
    if embeddings is None:

        embeddings = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL
        )

        # Test embedding generation
        test_embedding = embeddings.embed_documents(
            ["Testing embedding generation"]
        )

        if not test_embedding or not test_embedding[0]:
            raise ValueError(
                "Hugging Face embedding generation failed."
            )

        print(
            "Embedding dimensions:",
            len(test_embedding[0])
        )

    # Initialize ChromaDB
    if vector_store is None:

        VECTORSTORE_DIR.mkdir(
            parents=True,
            exist_ok=True
        )

        vector_store = Chroma(
            collection_name=COLLECTION_NAME,
            embedding_function=embeddings,
            persist_directory=str(VECTORSTORE_DIR)
        )

    return llm, vector_store


# ==========================================
# WEBSITE CONTENT EXTRACTION
# ==========================================

def load_website_content(urls):

    documents = []

    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/131.0.0.0 Safari/537.36"
        )
    }

    for url in urls:

        try:

            url = url.strip()

            if not url.startswith(("http://", "https://")):
                print(f"Invalid URL: {url}")
                continue

            print(f"Loading website: {url}")

            response = requests.get(
                url,
                headers=headers,
                timeout=30
            )

            response.raise_for_status()

            # Parse HTML
            soup = BeautifulSoup(
                response.content,
                "html.parser"
            )

            # Remove unnecessary elements
            for element in soup([
                "script",
                "style",
                "nav",
                "footer",
                "header",
                "noscript",
                "svg",
                "iframe"
            ]):
                element.decompose()

            # Extract title
            title = (
                soup.title.get_text(strip=True)
                if soup.title else url
            )

            # Extract website text
            text = soup.get_text(
                separator="\n",
                strip=True
            )

            # Clean empty lines
            lines = [
                line.strip()
                for line in text.splitlines()
                if line.strip()
            ]

            cleaned_text = "\n".join(lines)

            if len(cleaned_text) < 50:
                print(f"Insufficient content: {url}")
                continue

            # Create LangChain document
            document = Document(
                page_content=cleaned_text,
                metadata={
                    "source": url,
                    "title": title
                }
            )

            documents.append(document)

            print(f"Successfully extracted: {url}")

        except requests.exceptions.Timeout:
            print(f"Website timeout: {url}")

        except requests.exceptions.RequestException as e:
            print(f"Website request failed: {url} - {e}")

        except Exception as e:
            print(f"Website extraction error: {url} - {e}")

    return documents


# ==========================================
# PROCESS WEBSITE URLS
# ==========================================

def process_urls(urls):

    yield "Initializing AI components..."

    initialize_components()

    # Validate URLs
    urls = [
        url.strip()
        for url in urls
        if url and url.strip()
    ]

    if not urls:
        raise ValueError(
            "Please provide at least one website URL."
        )

    yield "Extracting website content..."

    documents = load_website_content(urls)

    if not documents:
        raise ValueError(
            "No website content could be extracted. "
            "Check the URLs or try another website."
        )

    yield "Splitting website content into chunks..."

    # Text splitting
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
        raise ValueError(
            "No valid text chunks were generated."
        )

    # Generate unique IDs
    ids = [
        str(uuid4())
        for _ in docs
    ]

    print("Websites loaded:", len(documents))
    print("Total chunks:", len(docs))
    print("Total IDs:", len(ids))

    yield "Generating embeddings and storing data..."

    # Validate embeddings
    test_embedding = embeddings.embed_documents(
        [docs[0].page_content]
    )

    if not test_embedding or not test_embedding[0]:
        raise ValueError(
            "Unable to generate document embeddings."
        )

    # Store documents in ChromaDB
    vector_store.add_documents(
        documents=docs,
        ids=ids
    )

    yield (
        f"Successfully stored {len(docs)} chunks "
        "in ChromaDB!"
    )


# ==========================================
# GENERATE ANSWER USING RAG
# ==========================================

def generate_answer(query):

    if not query or not query.strip():
        raise ValueError(
            "Please enter a valid question."
        )

    # Initialize components
    initialize_components()

    # Check vector database
    collection_count = vector_store._collection.count()

    if collection_count == 0:
        raise RuntimeError(
            "Vector database is empty. "
            "Please process website URLs first."
        )

    # Create retriever
    retriever = vector_store.as_retriever(
        search_kwargs={"k": 4}
    )

    # Retrieve relevant documents
    docs = retriever.invoke(query)

    if not docs:
        return (
            "I don't know based on the provided "
            "website content."
        )

    # Combine retrieved content
    total_content = "\n\n".join(
        doc.page_content
        for doc in docs
        if doc.page_content.strip()
    )

    if not total_content:
        return (
            "I don't know based on the provided "
            "website content."
        )

    # RAG prompt
    prompt = f"""
You are an intelligent website analysis assistant.

Answer the user's question using ONLY the
website content provided below.

Instructions:
1. Give accurate and clear answers.
2. Do not hallucinate information.
3. Do not use external knowledge.
4. If the answer is not available, say:
   "I don't know based on the provided website content."
5. Keep answers concise and relevant.

User Question:
{query}

Website Content:
{total_content}

Answer:
"""

    # Generate response
    response = llm.invoke(prompt)

    return response.content.strip()
