# HBL Excel Chatbot

An AI-powered Excel/CSV analysis chatbot built with **FastAPI**, **Ollama**, **ChromaDB**, and **Sentence Transformers**.

This application allows users to upload Excel/CSV files and interact with their data using natural language queries through a modern web-based chat interface.

---

## Features

- Upload **.xlsx**, **.xls**, or **.csv** files
- Automatic data chunking and preprocessing
- Vector embeddings using **Sentence Transformers**
- Semantic search powered by **ChromaDB**
- AI-generated answers via **Ollama (Llama 3)**
- Clean modern 2-page web interface
- Markdown-to-HTML formatted AI responses
- Fully local/private processing (no cloud uploads)

---

## Tech Stack

### Backend
- FastAPI
- Uvicorn

### AI / Machine Learning
- Ollama
- Llama 3 8B
- Sentence Transformers (`all-MiniLM-L6-v2`)

### Database / Retrieval
- ChromaDB Vector Store

### Data Processing
- Pandas
- OpenPyXL

---

## Project Structure

```bash
excel_chatbot.py
README.md
/chroma_excel_db