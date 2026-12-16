# Project name : Website Assistant using RAG

# In this project, mention the URL of any website,
# this project will help to answer your questions related to that web link.

import streamlit as st

from rag import process_urls, generate_answer  # importing the process_url and process_query functions from user defined rag

st.title("Website Assistant using RAG")

url1 = st.sidebar.text_input("webpage-1 link")
url2 = st.sidebar.text_input("webpage-2 link")
url3 = st.sidebar.text_input("webpage-3 link")

process_url_button = st.sidebar.button("Process URLs")

placeholder = st.empty()  # reserve some space on the page to write the content

# click button to start processing the URLs
if process_url_button:
    # consider only the url which are not empty
    urls = [url for url in (url1,url2,url3) if url !=""]
    
    # process the URLs
    # Here process_urls function will process the data on the given url
    for status in process_urls(urls):
        placeholder.text(status)

query = placeholder.text_input("Enter Query")

# 1. Based upon question extract the data from chromadb
# 2. Send the data and question to LLM for processing
# 3. Show the final results
if query:
    answer = generate_answer(query)
    
    st.subheader("Answer")
    st.write(answer)