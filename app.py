
import streamlit as st
from youtube_transcript_api import YouTubeTranscriptApi, TranscriptsDisabled
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.docstore.document import Document
import os
from dotenv import load_dotenv


# CONFIG
st.set_page_config(page_title="YouTube RAG Chatbot", page_icon="🎥", layout="wide")
load_dotenv()

st.title("🎥 YouTube Conversational Chatbot with Timestamps")
st.markdown("Enter a **YouTube Video ID** to chat with its transcript using Generative AI and get the timestamps of relevant sections.")

# Function for creating timestamp-aware chunks
def create_transcript_chunks(transcript, chunk_size=1000):
    chunks = []
    current_chunk = ""
    current_start = None

    for entry in transcript:
        # Handles both dict and object transcript formats
        text = getattr(entry, "text", entry.get("text") if isinstance(entry, dict) else "")
        start = getattr(entry, "start", entry.get("start") if isinstance(entry, dict) else 0)
        duration = getattr(entry, "duration", entry.get("duration") if isinstance(entry, dict) else 0)

        if current_start is None:
            current_start = start

        if len(current_chunk) + len(text) < chunk_size:
            current_chunk += " " + text
        else:
            chunks.append(Document(
                page_content=current_chunk.strip(),
                metadata={"start": current_start, "end": start + duration}
            ))
            current_chunk = text
            current_start = start

    if current_chunk:
        chunks.append(Document(
            page_content=current_chunk.strip(),
            metadata={"start": current_start, "end": current_start + duration}
        ))
    return chunks


# Input video ID
video_id = st.text_input("🎬 Enter YouTube Video ID (e.g. `Gfr50f6ZBvo`):")

if st.button("Generate Knowledge Base"):
    if not video_id:
        st.error("Please enter a YouTube Video ID.")
    else:
        with st.spinner("Fetching transcript..."):
            try:
                transcript_list = YouTubeTranscriptApi().fetch(video_id,languages=['en'])
                st.success("Transcript successfully fetched!")

                # Create timestamp-aware chunks
                chunks = create_transcript_chunks(transcript_list)

                # Create embeddings & FAISS store
                st.info("Generating embeddings... This might take a few seconds.")
                embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
                vector_store = FAISS.from_documents(chunks, embeddings)

                st.session_state.vector_store = vector_store
                st.session_state.video_id = video_id
                st.success("Knowledge base created successfully! You can now ask questions.")

            except TranscriptsDisabled:
                st.error("This video has no transcripts available.")
            except Exception as e:
                st.error(f"Error: {str(e)}")



# Conversational Q&A
if "vector_store" in st.session_state:
    query = st.text_input("💬 Ask a question about the video:")

    if query:
        with st.spinner("Generating answer..."):
            vector_store = st.session_state.vector_store
            docs = vector_store.similarity_search(query, k=3)

            # Combine relevant text
            context = " ".join([d.page_content for d in docs])

            # Collect timestamps
            timestamps = []
            for d in docs:
                start, end = d.metadata.get("start", 0), d.metadata.get("end", 0)
                start_min, start_sec = divmod(int(start), 60)
                end_min, end_sec = divmod(int(end), 60)
                ts = f"{start_min}:{start_sec:02d} - {end_min}:{end_sec:02d}"
                timestamps.append({"range": ts, "start": int(start)})

            # Create prompt
            prompt = PromptTemplate(
                template=(
                    "You are a helpful assistant. "
                    "Answer the following question using only the context below:\n\n"
                    "Context: {context}\n\n"
                    "Question: {question}\n\n"
                    "Answer concisely, and mention if the answer is uncertain."
                ),
                input_variables=["context", "question"],
            )
            formatted_prompt = prompt.format(context=context, question=query)

            # Generate response
            model = ChatGoogleGenerativeAI(model="gemini-flash-latest")
            response = model.invoke(formatted_prompt)

            # Display answer
            st.markdown("### 🧠 Answer:")
            st.write(response.content)

            # Display timestamps with clickable links
            st.markdown("### ⏱ Relevant Video Sections:")
            video_url = f"https://www.youtube.com/watch?v={st.session_state.video_id}"
            for ts in timestamps:
                start_link = f"{video_url}&t={ts['start']}s"
                st.markdown(f"- Around **{ts['range']}** → [Watch here ▶️]({start_link})")

            # Save chat history
            if "chat_history" not in st.session_state:
                st.session_state.chat_history = []
            st.session_state.chat_history.append((query, response.content, timestamps))


# Display previous conversations
if "chat_history" in st.session_state and len(st.session_state.chat_history) > 0:
    st.markdown("---")
    st.subheader("️Conversation History")
    for i, (q, a, ts) in enumerate(st.session_state.chat_history[::-1]):
        st.markdown(f"**You:** {q}")
        st.markdown(f"**Bot:** {a}")
        if ts:
            st.markdown("**Timestamps:**")
            for t in ts:
                link = f"https://www.youtube.com/watch?v={st.session_state.video_id}&t={t['start']}s"
                st.markdown(f"- {t['range']} → [Watch here ▶️]({link})")
        st.markdown("---")
