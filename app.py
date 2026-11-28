import os
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_cohere import CohereEmbeddings
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

load_dotenv()

PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"


def load_docs():
    docs = []

    if not DATA_DIR.exists():
        return docs

    for path in sorted(DATA_DIR.rglob("*")):
        if path.suffix.lower() == ".pdf":
            for page_number, page in enumerate(PdfReader(str(path)).pages, start=1):
                text = page.extract_text() or ""
                if text.strip():
                    docs.append(
                        Document(
                            page_content=text,
                            metadata={
                                "source": str(path.relative_to(PROJECT_DIR)),
                                "page": page_number,
                            },
                        )
                    )
        elif path.suffix.lower() == ".txt":
            text = path.read_text(encoding="utf-8", errors="ignore")
            if text.strip():
                docs.append(
                    Document(
                        page_content=text,
                        metadata={"source": str(path.relative_to(PROJECT_DIR))},
                    )
                )

    return docs


@st.cache_resource(show_spinner="Indexing documents...")
def build_store():
    docs = load_docs()
    if not docs:
        return None

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150,
    )
    chunks = splitter.split_documents(docs)

    embeddings = CohereEmbeddings(
        model="embed-multilingual-v3.0",
        cohere_api_key=os.getenv("COHERE_API_KEY"),
    )
    store = InMemoryVectorStore(embeddings)
    store.add_documents(chunks)
    return store


st.title("Hindi RAG")
st.caption("Ask questions about PDF and TXT files in the data folder.")

groq_api_key = os.getenv("GROQ_API_KEY")
cohere_api_key = os.getenv("COHERE_API_KEY")
if not groq_api_key or not cohere_api_key:
    st.warning("Set GROQ_API_KEY and COHERE_API_KEY in your environment to continue.")
    st.stop()

try:
    vector_store = build_store()
except Exception:
    st.error("Could not index the documents. Check your API key and PDF/TXT files.")
    st.stop()

if vector_store is None:
    st.info("Add PDF or TXT documents to the data folder, then restart the app.")
    st.stop()

user_question = st.chat_input("Ask a question about your documents")
if user_question:
    matches = vector_store.similarity_search(user_question, k=4)
    context = "\n\n".join(doc.page_content for doc in matches)

    model = init_chat_model(
        "groq:llama-3.1-8b-instant",
        api_key=groq_api_key,
    )
    answer = model.invoke(
        [
            SystemMessage(
                content=(
                    "Answer using only the context below. If it does not contain "
                    "the answer, say you do not know. Reply in the user's language.\n\n"
                    f"Context:\n{context}"
                )
            ),
            HumanMessage(content=user_question),
        ]
    )

    st.markdown(answer.content)
    sources = sorted({doc.metadata["source"] for doc in matches})
    st.caption("Sources: " + ", ".join(sources))