import streamlit as st
from pathlib import Path
import os
import asyncio
from llama_parse import LlamaParse
from langchain_community.document_loaders import TextLoader, UnstructuredWordDocumentLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain.chains import RetrievalQA
from langchain.memory import ConversationBufferMemory
from langchain_groq import ChatGroq
from langchain.prompts import PromptTemplate
from langchain.schema import Document
from dotenv import load_dotenv

load_dotenv()

input_folder = Path("input_folder")
input_folder.mkdir(exist_ok=True)
output_folder = Path("parsed_output")
output_folder.mkdir(exist_ok=True)

llama_parser = LlamaParse(
    api_key=os.getenv("LLAMA_API_KEY"),
    result_type="markdown",
    verbose=False
)

def load_file(file):
    ext = Path(file.name).suffix.lower()
    input_path = input_folder / file.name
    with open(input_path, "wb") as f:
        f.write(file.getbuffer())

    try:
        if ext == ".pdf":
            raw_docs = asyncio.run(llama_parser.aload_data(str(input_path)))
            docs = [Document(page_content=d.text, metadata=d.metadata) for d in raw_docs]
            for i, doc in enumerate(docs):
                out_file = output_folder / f"{file.name.replace(ext, '')}_{i+1}.md"
                with open(out_file, "w", encoding="utf-8") as f:
                    f.write(doc.page_content)
        elif ext == ".txt":
            docs = TextLoader(str(input_path)).load()
        elif ext == ".docx":
            docs = UnstructuredWordDocumentLoader(str(input_path)).load()
        else:
            st.error(f"Unsupported file type: {ext}")
            return []
        return docs
    except Exception as e:
        st.error(f"Failed to parse {file.name}: {e}")
        return []

st.title("📚 Multi-document RAG Chatbot")

uploaded_files = st.sidebar.file_uploader("Upload PDF, TXT, or DOCX files", accept_multiple_files=True)

if "docs_per_file" not in st.session_state:
    st.session_state.docs_per_file = {}
if "chunks_per_file" not in st.session_state:
    st.session_state.chunks_per_file = {}
if "vector_store" not in st.session_state:
    st.session_state.vector_store = None
if "qa_chain" not in st.session_state:
    st.session_state.qa_chain = None
if "memory" not in st.session_state:
    st.session_state.memory = ConversationBufferMemory(
        memory_key="chat_history",
        input_key="query",
        output_key="result",
        return_messages=True,
    )
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
    # button to clear chat history
if st.sidebar.button("Clear Chat History"):
    st.session_state.chat_history = []
    if st.session_state.qa_chain:
        st.session_state.qa_chain.memory.clear()

if uploaded_files:
    st.session_state.docs_per_file = {}
    st.session_state.chunks_per_file = {}
    all_docs = []

    for file in uploaded_files:
        with st.spinner(f"Parsing {file.name}..."):
            docs = load_file(file)
            if not isinstance(docs, list):
                docs = [docs]

            for doc in docs:
                if not hasattr(doc, "metadata") or doc.metadata is None:
                    doc.metadata = {}
                doc.metadata["source"] = file.name

            st.session_state.docs_per_file[file.name] = docs
            all_docs.extend(docs)

    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    for filename, docs in st.session_state.docs_per_file.items():
        chunks = text_splitter.split_documents(docs)
        st.session_state.chunks_per_file[filename] = chunks

    st.success("✅ Files parsed and chunked.")

    embeddings = HuggingFaceEmbeddings(model="sentence-transformers/all-MiniLM-L6-v2")
    st.session_state.vector_store = Chroma(
        embedding_function=embeddings,
        persist_directory="vector_store",
        collection_name="multi_doc_chatbot",
    )

    all_chunks = []
    for chunk_list in st.session_state.chunks_per_file.values():
        all_chunks.extend([chunk for chunk in chunk_list if chunk.page_content.strip() != ""])

    if all_chunks:
        st.session_state.vector_store.add_documents(all_chunks)
        st.session_state.vector_store.persist()

        retriever = st.session_state.vector_store.as_retriever(
            search_type="mmr", search_kwargs={"k": 5, "lambda_mult": 0.5}
        )
        model = ChatGroq(
            model="llama-3.1-8b-instant",
            temperature=0.2,
            api_key=os.getenv("GROQ_API_KEY"),
        )
        prompt = PromptTemplate(
            input_variables=["context", "question"],
            template="""
You are a helpful assistant. Use the following context to answer the question.
Only use the information in the context. If the answer is not found, say \"I don't know.\"

Context:
{context}

Question:
{question}

Answer:
""",
        )
        st.session_state.qa_chain = RetrievalQA.from_chain_type(
            llm=model,
            retriever=retriever,
            chain_type="stuff",
            memory=st.session_state.memory,
            chain_type_kwargs={"prompt": prompt},
            input_key="query",
            output_key="result",
        )

sidebar = st.sidebar
sidebar.subheader("💬 Chat History")
for speaker, message in st.session_state.chat_history:
    sidebar.markdown(f"**{speaker}:** {message}")

tab1, tab2, tab3 = st.tabs(["💬 Chat", "📄 Parsed Data", "🔍 Chunked Data"])

with tab1:
    if st.session_state.qa_chain:
        query = st.text_input("Ask a question about your documents:")
        if query:
            with st.spinner("Getting answer..."):
                result = st.session_state.qa_chain.invoke({"query": query})
                st.session_state.chat_history.append(("You", query))
                st.session_state.chat_history.append(("Bot", result["result"]))

        for speaker, message in st.session_state.chat_history:
            st.markdown(f"**{speaker}:** {message}")
    else:
        st.info("Upload documents to get started!")

with tab2:
    st.subheader("📄 Parsed Content")
    if st.session_state.docs_per_file:
        file_choices = list(st.session_state.docs_per_file.keys())
        selected_file = st.selectbox("Select a file to view parsed content:", file_choices)
        docs = st.session_state.docs_per_file[selected_file]
        for i, doc in enumerate(docs):
            st.markdown(f"**[{selected_file} - Parsed Doc {i+1}]**")
            st.write(doc.page_content)
    else:
        st.info("Upload files to see parsed content.")

with tab3:
    st.subheader("🔍 Chunked Content")
    if st.session_state.chunks_per_file:
        file_choices = list(st.session_state.chunks_per_file.keys())
        selected_file = st.selectbox("Select a file to view chunked content:", file_choices, key="chunk_select")
        chunks = st.session_state.chunks_per_file[selected_file]
        for i, chunk in enumerate(chunks):
            st.markdown(f"**[Chunk {i+1} - {selected_file}]**")
            st.write(chunk.page_content)
    else:
        st.info("Upload files to generate and see chunks.")
