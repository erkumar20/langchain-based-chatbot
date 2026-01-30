# langchain-based-chatbot
An interactive PDF Question-Answering chatbot built using LangChain, FAISS, and Streamlit.
The application allows users to upload PDF documents and ask natural language questions, with answers generated using a Retrieval-Augmented Generation (RAG) pipeline.

# Problem Statement
Organizations deal with large volumes of PDF documents (reports, manuals, research papers), making information retrieval slow and inefficient.

#Objective:
Build an AI system that can understand document context and answer user questions accurately without manual searching.

#Solution Overview:
Developed an interactive PDF chatbot that:
Extracts and processes PDF content
Converts text into vector embeddings
Retrieves the most relevant document chunks
Generates precise, context-aware answers using an LLM
