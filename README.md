# Multi-Document Chatbot using LlamaParse, LangChain & Groq

This project is a fully functional multi-document chatbot pipeline that processes documents in `.pdf`, `.txt`, and `.docx` formats using **LlamaParse**, splits them into chunks, embeds them with **HuggingFace**, stores them in a **Chroma vector database**, and enables conversational question-answering via **Groq's LLaMA-3.1 model**.

---

## - Supports PDF, TXT, and DOCX formats

- Uses **LlamaParse** for accurate parsing
- Splits documents into manageable chunks
- Embeds text with `sentence-transformers/all-MiniLM-L6-v2`
- Stores embeddings in Chroma DB
- Conversational QA powered by **Groq** and **LangChain**
- Maintains chat history with memory

## Screenshots

![Screenshot 1](screenshot1.png)
![Screenshot 2](screenshot2.png)
![Screenshot 3](screenshot3.png)
![Screenshot 4](screenshot4.png)
![Screenshot 5](screenshot5.png)

## Flowchart

![Flowchart](flowchart_multipledoc.png)

## 🔐 Environment Variables

Create a `.env` file in your root directory with the following:

```env
LLAMA_API_KEY=your_llama_api_key_here
GROQ_API_KEY=your_groq_api_key_here
```

## Clone the repository

```bash
git clone https://github.com/BinCha1/multi-doc-chatbot.git
cd multi-doc-chatbot
```

## Install Dependencies

```bash
pip install -r requirements.txt
```
