# libraries
from uuid import uuid4 # assign unique id to each chunk if data
from dotenv import load_dotenv # to load the API key from .env
from pathlib import Path
from langchain_community.document_loaders import UnstructuredURLLoader # helps to load the data from the given url
from langchain_text_splitters import RecursiveCharacterTextSplitter # used for chunks
from langchain_groq import ChatGroq
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

# intialization (LLM, Vector db)
load_dotenv() # load the API key from the .env file

CHUNK_SIZE = 1000 # each chunk size will be 1000 characters
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2" # convert the text to vectors

# creating resources folder then vectorstore subfolder inside the CWD
VECTORSTORE_DIR = Path(__file__).parent/"resources"/"vectorstore" 
COLLECTION_NAME = "web_assistant"
llm = None
vector_store = None

# initialize the LLM & Vector database
def initialize_components():
    global llm, vector_store
    
    if llm is None:
        llm = ChatGroq(
            model = "openai/gpt-oss-120b",
            temperature = 0.7,
            max_tokens = 1000  # generate max 1000 tokens for each query
        )
    if vector_store is None:
        embeddings = HuggingFaceEmbeddings(
            model_name = EMBEDDING_MODEL,
            model_kwargs = {"trust_remote_code" : True}  # mark this library as trusted
        )
        
        # initialize the vector database
        vector_store = Chroma(
            collection_name = COLLECTION_NAME,  # collections are just like Tables in mysql
            embedding_function = embeddings,  # coverting words to vectors
            persist_directory = "VECTORSTORE_DIR"  # keep the data in the system even app is closed
        )

# this will help to process the data
# 1. Retrive the unstructure data from the website
# 2. Chunk the data
# 3. embedding : convert to vector
# 4. store the embedded vector data in the chromadb
def process_urls(urls):
    # yield is similar to return statement in python
    # yield start execution of function from the same place where it left/return
    # Once "Return" from function, you need to start from the starting itself
    yield "initialize the components...."  # to show progress msg on screen
    initialize_components() # LLM & Vector DB is initilize
    
    yield "Loading data from web URLs..."
    loader = UnstructuredURLLoader(urls = urls) # created the object to load the data
    documents = loader.load() # loaded data will store in the documents
    
    yield "Chunking the data..."
    splitter = RecursiveCharacterTextSplitter(
        # \n\n : paragraph, \n : new line, "." : end of sentence, " " : word
        separators = ["\n\n","\n","."," "],  # make the chunking meaningful
        chunk_size = CHUNK_SIZE,  # passing the chunk size
        chunk_overlap = 100  # 100 character will be common between every chunk
    )
    
    docs = splitter.split_documents(documents)
    
    # storing the data into the chromadb
    # created a unique ID for every chunk using list comprehension
    # Number of unique ID = number of chunks is docs
    ids = [str(uuid4()) for i in range(len(docs))]
    vector_store.add_documents(docs, ids= ids)

    yield "Data Store successfully in the ChromaDB"

def generate_answer(query):
    if not vector_store: # checking if the vector database is empty
        raise RuntimeError("Vector database is Empty")  # raise error if empty
    
    # retrive the data from the vector database
    retriever = vector_store.as_retriever()  # create object for retriving data
    docs = retriever.invoke(query)  # invoking/retriving data based upon the Query
    
    # combine the all the chunks together
    # .join() will help to join multiple strings
    # "\n\n" : double new line : paragraph: Every chunk will be joined after 2 new lines
    # doc.page_content : doc can contain may information. page_content will retrive only
    # take every sub-document (chunk) and combine together
    total_content = "\n\n".join([doc.page_content for doc in docs])
    
    # combine the data and Query in a LLM prompt
    prompt = f"""
                You are a helpful document analyzer and assistant.
                Answer the Query in One line.
                I am sharing below Query as well as Document.
                Don't Hallucinate, just give the answer from the shared document.
                If you don't have answer then simple reply I don't know
                
                Query: {query}
                
                Document : {total_content}
    """
    
    response = llm.invoke(prompt)
    return response.content.strip()
    