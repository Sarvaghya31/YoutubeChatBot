import streamlit as st
from youtube_transcript_api import YouTubeTranscriptApi, TranscriptsDisabled
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
import os
from dotenv import load_dotenv

# -------------------------------
# CONFIG
# -------------------------------
st.set_page_config(page_title="YouTube RAG Chatbot", page_icon="🎥", layout="wide")

# -------------------------------
# Load your own API key
# -------------------------------
load_dotenv()


st.title(" YouTube Conversational Chatbot")
st.markdown("Enter a **YouTube Video ID** to chat with its transcript using Generative AI.")

# -------------------------------
# Input video ID
# -------------------------------
video_id = st.text_input("🎥 Enter YouTube Video ID (e.g. `Gfr50f6ZBvo`):")

if st.button("Generate Knowledge Base"):
    if not video_id:
        st.error("Please enter a YouTube Video ID.")
    else:
        with st.spinner("Fetching transcript..."):
            try:
                transcript_list = YouTubeTranscriptApi().fetch(video_id,languages=['en'])
                transcript_text = " ".join([t.text for t in transcript_list])
                st.success("Transcript successfully fetched!")

                # -------------------------------
                # Split transcript into chunks
                # -------------------------------
                splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
                chunks = splitter.create_documents([transcript_text])

                # -------------------------------
                # Create embeddings & FAISS store
                # -------------------------------
                st.info("Generating embeddings... This might take a few seconds.")
                embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
                vector_store = FAISS.from_documents(chunks, embeddings)

                st.session_state.vector_store = vector_store
                st.success(" Knowledge base created successfully! You can now ask questions.")

            except TranscriptsDisabled:
                st.error(" This video has no transcripts available.")
            except Exception as e:
                st.error(f"Error: {str(e)}")

# -------------------------------
# Conversational Q&A
# -------------------------------
if "vector_store" in st.session_state:
    query = st.text_input("Ask a question about the video:")
    if query:
        with st.spinner("Generating answer..."):
            vector_store = st.session_state.vector_store

            # Retrieve relevant chunks
            docs = vector_store.similarity_search(query, k=3)
            context = " ".join([d.page_content for d in docs])

            # Prompt template
            prompt = PromptTemplate(
                template=(
                    "You are a helpful assistant. "
                    "Answer the following question using only the context below:\n\n"
                    "Context: {context}\n\n"
                    "Question: {question}\n\n"
                    "Answer:"
                ),
                input_variables=["context", "question"],
            )

            # Build final prompt
            formatted_prompt = prompt.format(context=context, question=query)

            # Use Gemini model (via GoogleGenerativeAI)
            model = ChatGoogleGenerativeAI(model="gemini-flash-latest")
            response = model.invoke(formatted_prompt)

            st.markdown(" Answer:")
            st.write(response.content)

            # Maintain chat history
            if "chat_history" not in st.session_state:
                st.session_state.chat_history = []
            st.session_state.chat_history.append((query, response.content))

# -------------------------------
# Display previous conversation
# -------------------------------
if "chat_history" in st.session_state and len(st.session_state.chat_history) > 0:
    st.markdown("---")
    st.subheader(" Conversation History")
    for i, (q, a) in enumerate(st.session_state.chat_history[::-1]):
        st.markdown(f"**You:** {q}")
        st.markdown(f"**Bot:** {a}")
        st.markdown("---")
