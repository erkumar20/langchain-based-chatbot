import streamlit as st
import torch
from transformers import pipeline
from langchain_community.llms import HuggingFacePipeline
from langchain.memory import ConversationBufferMemory
from langchain.chains import ConversationalRetrievalChain
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.text_splitter import RecursiveCharacterTextSplitter
from PyPDF2 import PdfReader


def get_pdf_text(pdf_docs):
    text = ""
    for pdf in pdf_docs:
        pdf_reader = PdfReader(pdf)
        for page in pdf_reader.pages:
            if page.extract_text():
                text += page.extract_text() + "\n"
    return text


def get_text_chunks(text):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=150
    )
    return splitter.split_text(text)


def get_vectorstore(text_chunks):
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vectorstore = FAISS.from_texts(texts=text_chunks, embedding=embeddings)
    return vectorstore

def get_conversation_chain(vectorstore, model_id):
    device = 0 if torch.cuda.is_available() else -1

    if model_id.startswith("google/flan") or model_id.startswith("facebook/mbart"):
        pipe = pipeline(
            "text2text-generation",
            model=model_id,
            max_new_tokens=256,
            temperature=0.3,
        )

    else:
        pipe = pipeline(
            "text2text-generation",
            model=model_id,
            max_new_tokens=256,
            temperature=0.3,
        )

    llm = HuggingFacePipeline(pipeline=pipe)

    memory = ConversationBufferMemory(
        memory_key="chat_history",
        return_messages=True
    )

    conversation_chain = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=vectorstore.as_retriever(search_kwargs={"k": 3}),
        memory=memory
    )

    return conversation_chain





def main():
    st.set_page_config(page_title="PDF Chatbot", page_icon="📄")

    st.header("📄 LangChain PDF Chatbot")

    if "conversation" not in st.session_state:
        st.session_state.conversation = None

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

  
    with st.sidebar:
        st.subheader("Models")
        model_option = st.selectbox(
            "Select Model",
            [
                "google/flan-t5-small",
                "google/flan-t5-base",
                "google/flan-t5-large",
                "facebook/mbart-large-50",
            ]
        )

        st.subheader("Your PDFs")
        pdf_docs = st.file_uploader(
            "Upload your PDFs",
            accept_multiple_files=True,
            type=["pdf"]
        )

        if st.button("Process PDFs"):
            with st.spinner("Processing..."):
                raw_text = get_pdf_text(pdf_docs)
                text_chunks = get_text_chunks(raw_text)
                vectorstore = get_vectorstore(text_chunks)
                st.session_state.conversation = get_conversation_chain(vectorstore, model_option)
                st.success("PDFs processed successfully ✅")


    user_question = st.text_input("Ask a question about your PDFs:")

    if user_question:
        if st.session_state.conversation is None:
            st.warning("⚠️ Upload and process PDFs first")
        else:
            response = st.session_state.conversation({"question": user_question})
            st.session_state.chat_history = response["chat_history"]

            for i, msg in enumerate(st.session_state.chat_history):
                if i % 2 == 0:
                    st.markdown(f"**You:** {msg.content}")
                else:
                    st.markdown(f"**Bot:** {msg.content}")


if __name__ == "__main__":
    main()
