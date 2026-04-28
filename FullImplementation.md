# Chat with YouTube Video — Full Implementation Guide

> Zero-to-finished guide. No prior knowledge of LangChain, RAG, vector databases, or Python needed. Follow every step in order.

---

## Table of Contents

1. [What You Will Build](#1-what-you-will-build)
2. [Prerequisites — Software to Install](#2-prerequisites--software-to-install)
3. [Project Folder Setup](#3-project-folder-setup)
4. [Virtual Environment & Dependencies](#4-virtual-environment--dependencies)
5. [Get Your Groq API Key (Free)](#5-get-your-groq-api-key-free)
6. [Understanding the Concepts (Quick Primer)](#6-understanding-the-concepts-quick-primer)
7. [File 1 — `.env`](#7-file-1--env)
8. [File 2 — `requirements.txt`](#8-file-2--requirementstxt)
9. [File 3 — `ingest.py` (Fetch Transcript + Chunk + Embed + Store)](#9-file-3--ingestpy-fetch-transcript--chunk--embed--store)
10. [File 4 — `retriever.py` (Search ChromaDB + Call Groq LLM)](#10-file-4--retrieverpy-search-chromadb--call-groq-llm)
11. [File 5 — `main.py` (FastAPI App with 2 Endpoints)](#11-file-5--mainpy-fastapi-app-with-2-endpoints)
12. [Running the App](#12-running-the-app)
13. [Testing with cURL or Postman](#13-testing-with-curl-or-postman)
14. [How the Whole System Works Together (End-to-End Walkthrough)](#14-how-the-whole-system-works-together-end-to-end-walkthrough)
15. [Common Errors & Fixes](#15-common-errors--fixes)
16. [What Each Dependency Does](#16-what-each-dependency-does)

---

## 1. What You Will Build

An app where you paste a YouTube URL, and then ask questions about that video. The app fetches the video's transcript, stores it smartly in a vector database, and uses an AI model to answer your questions based only on what was actually said in the video.

**Two API endpoints only:**

| Endpoint | What it does |
|---|---|
| `POST /load-video` | Fetch transcript, chunk it, embed it, store in ChromaDB |
| `POST /ask` | Find relevant chunks, send them + your question to Groq LLM, return answer |

---

## 2. Prerequisites — Software to Install

### Step 2.1 — Install Python 3.10 or higher

Check if you already have it:

```bash
python3 --version
```

If the version is 3.10 or above, you're good. If not, install it:

```bash
# Ubuntu/Debian
sudo apt update && sudo apt install python3 python3-pip python3-venv

# macOS (using Homebrew)
brew install python3

# Arch Linux
sudo pacman -S python python-pip
```

### Step 2.2 — Install pip (Python package manager)

```bash
pip3 --version
```

If missing:

```bash
sudo apt install python3-pip   # Ubuntu/Debian
```

You should be set now.

---

## 3. Project Folder Setup

Create the project folder and navigate into it:

```bash
mkdir -p ~/Coding/Projects/AI/chatWithYtVideo
cd ~/Coding/Projects/AI/chatWithYtVideo
```

Your project folder is now at `~/Coding/Projects/AI/chatWithYtVideo`. All files will be created inside this folder.

---

## 4. Virtual Environment & Dependencies

A virtual environment keeps your project's Python packages separate from your system packages. Always use one.

### Step 4.1 — Create a virtual environment

```bash
cd ~/Coding/Projects/AI/chatWithYtVideo
python3 -m venv venv
```

This creates a folder called `venv/` inside your project directory.

### Step 4.2 — Activate the virtual environment

```bash
source venv/bin/activate
```

You will see `(venv)` appear at the start of your terminal prompt. This means the virtual environment is active.

> **Important:** Every time you open a new terminal to work on this project, run `source venv/bin/activate` again.

### Step 4.3 — Verify the virtual environment

```bash
which python
```

It should point to `.../chatWithYtVideo/venv/bin/python`, not your system Python.

---

## 5. Get Your Groq API Key (Free)

Groq provides free API access to fast LLMs like LLaMA 3.

1. Go to [https://console.groq.com](https://console.groq.com)
2. Sign up for a free account
3. Go to **API Keys** section in the dashboard
4. Click **Create API Key**
5. Copy the key. It looks like: `gsk_abc123xyz...`

You will use this key in the `.env` file.

> The free tier has rate limits but is more than enough for this project.

---

## 6. Understanding the Concepts (Quick Primer)

Before writing code, here is what each concept means in plain language.

### What is RAG?

**RAG = Retrieval-Augmented Generation.**

Normally, an LLM answers from its training data. With RAG, you first **retrieve** relevant information from your own data (the YouTube transcript), then **augment** the LLM's prompt with that information, and then the LLM **generates** an answer grounded in that real data.

Without RAG: LLM might hallucinate answers.
With RAG: LLM answers based on what was actually said in the video.

### What is a Vector Embedding?

Text like "the cat sat on the mat" gets converted into a list of numbers (a vector). Similar text gets similar numbers. This lets us do math to find "which pieces of text are most similar to my question."

Example: The embedding for "climate change is real" and "global warming exists" will be close together in number-space, even though the words are different.

### What is a Vector Database (ChromaDB)?

A database that stores these number-vectors and can quickly find the most similar ones. When you ask a question, your question is also converted to a vector, and ChromaDB finds the chunks with the closest vectors.

### What is Chunking?

A 30-minute video transcript is too long to send to an LLM all at once. So we split it into smaller pieces (chunks) — each about 500 characters. Each chunk gets its own embedding stored in ChromaDB.

### What is LangChain?

A Python library that provides ready-made tools for RAG pipelines — text splitters, embedding wrappers, vector store connectors, and LLM interfaces. Instead of writing everything from scratch, you use LangChain's components.

### The Full Flow in Simple Terms

```
1. YouTube URL → fetch transcript (subtitles)
2. Transcript → split into chunks of ~500 characters
3. Each chunk → convert to embedding (a list of numbers)
4. Embeddings → store in ChromaDB (vector database)

Later, when user asks a question:
5. Question → convert to embedding
6. ChromaDB → find the 3-5 chunks whose embeddings are closest to the question's embedding
7. Those chunks + the question → send to Groq LLM
8. LLM → generates answer based on those chunks
```

---

## 7. File 1 — `.env`

This file stores your Groq API key. It should **never** be committed to git.

Create the file `.env` inside your project folder:

```bash
cd ~/Coding/Projects/AI/chatWithYtVideo
touch .env
```

Put this content in `.env`:

```
GROQ_API_KEY=gsk_your_actual_key_here
```

Replace `gsk_your_actual_key_here` with the actual key you got from Step 5.

---

## 8. File 2 — `requirements.txt`

This file lists all Python packages your project needs. Create it in the project folder:

```bash
cd ~/Coding/Projects/AI/chatWithYtVideo
touch requirements.txt
```

Put this content in `requirements.txt`:

```
fastapi==0.115.0
uvicorn==0.30.6
youtube-transcript-api==0.6.2
langchain==0.3.0
langchain-community==0.3.0
langchain-groq==0.2.0
langchain-huggingface==0.1.0
chromadb==0.5.5
sentence-transformers==3.1.1
python-dotenv==1.0.1
pydantic==2.9.2
```

### Install all dependencies

Make sure your virtual environment is active, then run:

```bash
cd ~/Coding/Projects/AI/chatWithYtVideo
source venv/bin/activate
pip install -r requirements.txt
```

This will take a few minutes. It downloads all the packages including the HuggingFace embedding model (~90MB).

> **Note on `sentence-transformers`:** When you first run the app, the `all-MiniLM-L6-v2` model will be automatically downloaded from HuggingFace (~90MB). This happens once. After that, it's cached locally.

---

## 9. File 3 — `ingest.py` (Fetch Transcript + Chunk + Embed + Store)

This file does the "loading" part: given a YouTube URL, it fetches the transcript, splits it into chunks, creates embeddings, and stores them in ChromaDB.

Create the file:

```bash
cd ~/Coding/Projects/AI/chatWithYtVideo
touch ingest.py
```

Put this full code in `ingest.py`:

```python
"""
ingest.py — Fetch transcript from a YouTube video, chunk it,
embed each chunk, and store in ChromaDB.
"""

import re
from youtube_transcript_api import YouTubeTranscriptApi
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma


def extract_video_id(url: str) -> str:
    """
    Extract the video ID from a YouTube URL.

    Supports formats like:
      - https://www.youtube.com/watch?v=abc123
      - https://youtu.be/abc123
      - https://www.youtube.com/watch?v=abc123&t=10s
    """
    # Pattern for youtu.be short links
    short_match = re.match(r"https?://youtu\.be/([a-zA-Z0-9_-]+)", url)
    if short_match:
        return short_match.group(1)

    # Pattern for standard youtube.com links
    long_match = re.search(r"[?&]v=([a-zA-Z0-9_-]+)", url)
    if long_match:
        return long_match.group(1)

    raise ValueError(f"Could not extract video ID from URL: {url}")


def fetch_transcript(video_id: str) -> str:
    """
    Fetch the transcript (subtitles) for a YouTube video.
    Returns the full transcript as a single string.
    """
    transcript_data = YouTubeTranscriptApi.get_transcript(video_id)

    # Each entry has 'text' and 'start' and 'duration'
    # We join all the text pieces together
    full_text = " ".join([entry["text"] for entry in transcript_data])
    return full_text


def chunk_text(text: str) -> list[str]:
    """
    Split a long text into smaller chunks.

    Why? LLMs have context limits. We can't send the entire transcript
    at once. We split into ~500 character chunks with 100 character
    overlap so we don't lose context at chunk boundaries.

    RecursiveCharacterTextSplitter tries to split at paragraph breaks,
    then sentence breaks, then word breaks — keeping the text natural.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,       # Each chunk is ~500 characters
        chunk_overlap=100,    # 100 characters overlap between chunks
        length_function=len,  # Use Python's len() to measure size
    )
    chunks = splitter.split_text(text)
    return chunks


def create_embeddings():
    """
    Create the embedding model.

    Embeddings convert text into vectors (lists of numbers).
    We use 'all-MiniLM-L6-v2' — a small, fast, free model from
    HuggingFace that works well for semantic search.

    No API key needed. The model downloads automatically on first use.
    """
    embeddings = HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2"
    )
    return embeddings


def ingest_video(url: str) -> dict:
    """
    The full ingestion pipeline.

    Step 1: Extract video ID from URL
    Step 2: Fetch transcript from YouTube
    Step 3: Split transcript into chunks
    Step 4: Create embeddings for each chunk
    Step 5: Store everything in ChromaDB

    Returns a dict with status and chunk count.
    """
    # Step 1 — Extract video ID
    video_id = extract_video_id(url)

    # Step 2 — Fetch transcript
    transcript = fetch_transcript(video_id)

    if not transcript or len(transcript.strip()) < 10:
        raise ValueError("Transcript is empty or too short. The video may not have subtitles.")

    # Step 3 — Chunk the transcript
    chunks = chunk_text(transcript)

    # Step 4 — Create the embedding model
    embeddings = create_embeddings()

    # Step 5 — Store chunks + embeddings in ChromaDB
    # ChromaDB persists data to a folder called "chroma_db" on disk
    vectorstore = Chroma.from_texts(
        texts=chunks,
        embedding=embeddings,
        persist_directory="./chroma_db",
        collection_name="youtube_transcript",
    )

    return {
        "status": "success",
        "video_id": video_id,
        "chunks_stored": len(chunks),
        "message": f"Video loaded! {len(chunks)} chunks stored. You can now ask questions.",
    }


# Allow running this file directly for testing
if __name__ == "__main__":
    test_url = input("Enter a YouTube URL: ")
    result = ingest_video(test_url)
    print(result)
```

### What each function does:

| Function | Purpose |
|---|---|
| `extract_video_id()` | Pulls the video ID (like `abc123`) from various YouTube URL formats |
| `fetch_transcript()` | Calls YouTube's transcript API and returns the full subtitle text |
| `chunk_text()` | Splits the full transcript into ~500 character overlapping pieces |
| `create_embeddings()` | Loads the HuggingFace embedding model (free, local, no API needed) |
| `ingest_video()` | Runs the full pipeline: extract ID → fetch → chunk → embed → store |

---

## 10. File 4 — `retriever.py` (Search ChromaDB + Call Groq LLM)

This file handles the "question answering" part: given a question, it finds relevant chunks from ChromaDB, constructs a prompt with context, and sends it to Groq's LLM.

Create the file:

```bash
cd ~/Coding/Projects/AI/chatWithYtVideo
touch retriever.py
```

Put this full code in `retriever.py`:

```python
"""
retriever.py — Search ChromaDB for relevant chunks,
then send them + the question to Groq LLM for an answer.
"""

import os
from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_groq import ChatGroq
from langchain.prompts import ChatPromptTemplate

# Load the GROQ_API_KEY from .env file
load_dotenv()


def load_vectorstore():
    """
    Load the existing ChromaDB vector store from disk.

    We must use the SAME embedding model that was used during ingestion
    (all-MiniLM-L6-v2), otherwise the vectors won't match.
    """
    embeddings = HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2"
    )

    vectorstore = Chroma(
        persist_directory="./chroma_db",
        embedding_function=embeddings,
        collection_name="youtube_transcript",
    )
    return vectorstore


def retrieve_chunks(question: str, k: int = 4) -> list[str]:
    """
    Given a question, find the k most relevant chunks from ChromaDB.

    How it works:
    1. The question is converted to an embedding vector
    2. ChromaDB compares this vector against all stored chunk vectors
    3. It returns the k chunks with the closest (most similar) vectors

    k=4 means we fetch the top 4 most relevant chunks.
    """
    vectorstore = load_vectorstore()

    # similarity_search returns LangChain Document objects
    # Each document has .page_content (the text) and .metadata
    results = vectorstore.similarity_search(query=question, k=k)

    # Extract just the text from each result
    chunks = [doc.page_content for doc in results]
    return chunks


def build_prompt(context: str, question: str) -> list[tuple]:
    """
    Build the prompt that will be sent to the LLM.

    The prompt has two parts:
    - System message: Tells the LLM its role and rules
    - Human message: Provides the context and the question

    The context is the retrieved chunks joined together.
    The LLM is instructed to answer ONLY from the context.
    If the context doesn't contain the answer, it should say so.
    """
    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "You are a helpful assistant that answers questions about YouTube videos. "
            "Use ONLY the provided context to answer the question. "
            "If the context does not contain enough information to answer the question, "
            "say 'I could not find the answer in the video transcript.' "
            "Do not make up information. Keep your answer concise and relevant.",
        ),
        (
            "human",
            "Context from the video transcript:\n\n{context}\n\n"
            "Question: {question}",
        ),
    ])
    return prompt


def get_llm():
    """
    Create the Groq LLM instance.

    We use 'llama3-8b-8192' — LLaMA 3 8B model via Groq.
    It's fast, free-tier eligible, and good for Q&A tasks.

    The API key is read from the GROQ_API_KEY environment variable
    (loaded from .env file).
    """
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError("GROQ_API_KEY not found. Set it in your .env file.")

    llm = ChatGroq(
        model="llama3-8b-8192",
        api_key=api_key,
        temperature=0.2,  # Low temperature = more focused, less creative answers
    )
    return llm


def ask_question(question: str) -> dict:
    """
    The full RAG query pipeline.

    Step 1: Retrieve relevant chunks from ChromaDB
    Step 2: Join chunks into a single context string
    Step 3: Build the prompt with context + question
    Step 4: Send the prompt to Groq LLM
    Step 5: Return the LLM's answer

    Returns a dict with the answer and the number of chunks used.
    """
    # Step 1 — Retrieve relevant chunks
    chunks = retrieve_chunks(question, k=4)

    if not chunks:
        return {
            "answer": "No relevant information found. Make sure you have loaded a video first.",
            "chunks_used": 0,
        }

    # Step 2 — Join chunks into context
    context = "\n\n---\n\n".join(chunks)

    # Step 3 — Build the prompt
    prompt = build_prompt(context, question)

    # Step 4 — Send to Groq LLM
    llm = get_llm()

    # Chain: prompt | llm means "format the prompt, then pass it to the LLM"
    chain = prompt | llm
    response = chain.invoke({"context": context, "question": question})

    # Step 5 — Return the answer
    return {
        "answer": response.content,
        "chunks_used": len(chunks),
    }


# Allow running this file directly for testing
if __name__ == "__main__":
    test_question = input("Ask a question about the loaded video: ")
    result = ask_question(test_question)
    print("\nAnswer:", result["answer"])
    print(f"(Used {result['chunks_used']} chunks from transcript)")
```

### What each function does:

| Function | Purpose |
|---|---|
| `load_vectorstore()` | Loads ChromaDB from disk with the same embedding model used during ingestion |
| `retrieve_chunks()` | Converts the question to a vector and finds the top-k most similar chunks |
| `build_prompt()` | Creates a system + human prompt that instructs the LLM to answer from context only |
| `get_llm()` | Creates a Groq LLM instance using your API key from `.env` |
| `ask_question()` | Runs the full pipeline: retrieve → build prompt → call LLM → return answer |

---

## 11. File 5 — `main.py` (FastAPI App with 2 Endpoints)

This is the main entry point. It creates the FastAPI server with two POST endpoints.

Create the file:

```bash
cd ~/Coding/Projects/AI/chatWithYtVideo
touch main.py
```

Put this full code in `main.py`:

```python
"""
main.py — FastAPI application with 2 endpoints:
  POST /load-video  →  Ingest a YouTube video transcript
  POST /ask         →  Ask a question about the loaded video
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from ingest import ingest_video
from retriever import ask_question

# Create the FastAPI app
app = FastAPI(
    title="Chat with YouTube Video",
    description="Load a YouTube video transcript and ask questions about it using RAG.",
    version="1.0.0",
)


# ---- Request/Response Models ----
# These define what JSON the API expects and returns.
# Pydantic validates the input automatically.


class LoadVideoRequest(BaseModel):
    """Request body for POST /load-video"""
    url: str  # The YouTube video URL


class LoadVideoResponse(BaseModel):
    """Response body for POST /load-video"""
    status: str
    video_id: str
    chunks_stored: int
    message: str


class AskRequest(BaseModel):
    """Request body for POST /ask"""
    question: str  # The question in plain English


class AskResponse(BaseModel):
    """Response body for POST /ask"""
    answer: str
    chunks_used: int


# ---- Endpoints ----


@app.post("/load-video", response_model=LoadVideoResponse)
def load_video(request: LoadVideoRequest):
    """
    Load a YouTube video transcript into the vector database.

    Send a JSON body like: {"url": "https://youtube.com/watch?v=abc123"}

    This will:
    1. Extract the video ID from the URL
    2. Fetch the transcript (subtitles)
    3. Split into chunks
    4. Embed each chunk
    5. Store in ChromaDB
    """
    try:
        result = ingest_video(request.url)
        return LoadVideoResponse(**result)
    except ValueError as e:
        # Errors like: invalid URL, no transcript available
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        # Unexpected errors like: network issues, API failures
        raise HTTPException(status_code=500, detail=f"Error loading video: {str(e)}")


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest):
    """
    Ask a question about the loaded video.

    Send a JSON body like: {"question": "What are the main points?"}

    This will:
    1. Find the most relevant transcript chunks from ChromaDB
    2. Send chunks + question to Groq LLM
    3. Return the LLM's answer
    """
    try:
        result = ask_question(request.question)
        return AskResponse(**result)
    except Exception as e:
        # Errors like: ChromaDB not initialized, Groq API failure
        raise HTTPException(status_code=500, detail=f"Error answering question: {str(e)}")


@app.get("/")
def root():
    """Health check endpoint."""
    return {"message": "Chat with YouTube Video API is running. Use /load-video and /ask endpoints."}


# ---- Run the server ----

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
```

### What each part does:

| Part | Purpose |
|---|---|
| `LoadVideoRequest` | Validates that the incoming JSON has a `url` field |
| `AskRequest` | Validates that the incoming JSON has a `question` field |
| `POST /load-video` | Calls `ingest_video()` and returns chunk count |
| `POST /ask` | Calls `ask_question()` and returns the LLM answer |
| `GET /` | Simple health check to verify the server is running |
| `uvicorn.run()` | Starts the server on port 8000 |

---

## 12. Running the App

### Step 12.1 — Make sure you're in the project folder with venv active

```bash
cd ~/Coding/Projects/AI/chatWithYtVideo
source venv/bin/activate
```

### Step 12.2 — Start the server

```bash
python main.py
```

You should see output like:

```
INFO:     Started server process
INFO:     Waiting for application startup.
INFO:     Application startup complete.
INFO:     Uvicorn running on http://0.0.0.0:8000
```

The server is now running at `http://localhost:8000`.

> **Note:** The first time you call `/load-video`, the HuggingFace model will download (~90MB). After that it's cached.

### Step 12.3 — Open the auto-generated API docs

FastAPI automatically creates interactive documentation. Open your browser and go to:

```
http://localhost:8000/docs
```

You can test both endpoints directly from this webpage — no need for cURL or Postman.

---

## 13. Testing with cURL or Postman

### Test 1 — Load a video

Choose any YouTube video that has subtitles (most popular videos do). For example, a tech talk or tutorial.

```bash
curl -X POST http://localhost:8000/load-video \
  -H "Content-Type: application/json" \
  -d '{"url": "https://www.youtube.com/watch?v=dQw4w9WgXcQ"}'
```

Expected response:

```json
{
  "status": "success",
  "video_id": "dQw4w9WgXcQ",
  "chunks_stored": 15,
  "message": "Video loaded! 15 chunks stored. You can now ask questions."
}
```

> `chunks_stored` will vary depending on video length.

### Test 2 — Ask a question

```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What is this video about?"}'
```

Expected response:

```json
{
  "answer": "This video is a music video featuring...",
  "chunks_used": 4
}
```

### Testing with the FastAPI Docs UI (Easier)

1. Go to `http://localhost:8000/docs`
2. Click on `POST /load-video`
3. Click **Try it out**
4. Enter a YouTube URL in the `url` field
5. Click **Execute**
6. See the response

Then do the same for `POST /ask` with your question.

---

## 14. How the Whole System Works Together (End-to-End Walkthrough)

Here is exactly what happens when you use the app:

### When you call `/load-video`:

```
1. You send: {"url": "https://youtube.com/watch?v=abc123"}

2. main.py receives it → calls ingest_video(url)

3. ingest.py runs:
   a. extract_video_id() → gets "abc123" from the URL
   b. fetch_transcript("abc123") → calls YouTube's transcript API
      → YouTube returns: [{"text": "Hello everyone", "start": 0, ...}, ...]
      → We join all text pieces → "Hello everyone today we will talk about..."
   c. chunk_text(transcript) → splits into ~500 char chunks:
      → Chunk 1: "Hello everyone today we will talk about AI..."
      → Chunk 2: "...AI is transforming industries in many ways..."
      → Chunk 3: "...the role of governments in regulation is..."
      → (etc.)
   d. create_embeddings() → loads all-MiniLM-L6-v2 model
   e. Chroma.from_texts(chunks, embeddings) → for EACH chunk:
      → Converts chunk text to a 384-dimensional vector
      → Stores the vector + the original text in ChromaDB
      → Saves to ./chroma_db/ folder on disk

4. Response: {"status": "success", "chunks_stored": 15, ...}
```

### When you call `/ask`:

```
1. You send: {"question": "What did the speaker say about AI?"}

2. main.py receives it → calls ask_question(question)

3. retriever.py runs:
   a. retrieve_chunks(question) →
      → Loads ChromaDB from ./chroma_db/
      → Converts "What did the speaker say about AI?" to a 384-dim vector
      → ChromaDB compares this vector against ALL stored chunk vectors
      → Returns the 4 chunks with the highest similarity scores
      → Example: [chunk_2, chunk_5, chunk_8, chunk_11]

   b. Joins chunks into context:
      → "AI is transforming industries in many ways\n\n---\n\n..."

   c. build_prompt(context, question) → creates:
      → System: "You are a helpful assistant... Use ONLY the provided context..."
      → Human: "Context: [chunks] Question: What did the speaker say about AI?"

   d. get_llm() → creates Groq ChatGroq instance with your API key

   e. chain.invoke() → sends the prompt to Groq's LLaMA 3 model
      → Groq processes the prompt and returns an answer

4. Response: {"answer": "The speaker discussed how AI is...", "chunks_used": 4}
```

---

## 15. Common Errors & Fixes

### Error: `Could not extract video ID from URL`

**Cause:** The URL format is not recognized.
**Fix:** Use standard YouTube URLs like:
- `https://www.youtube.com/watch?v=VIDEO_ID`
- `https://youtu.be/VIDEO_ID`

### Error: `No transcript found` or `Transcript is empty`

**Cause:** The video has no subtitles/captions.
**Fix:** Try a different video. Most popular videos and TED talks have transcripts. Live streams and very new videos may not.

### Error: `GROQ_API_KEY not found`

**Cause:** The `.env` file is missing or the key is wrong.
**Fix:**
1. Make sure `.env` exists in the project root folder
2. Make sure it contains `GROQ_API_KEY=gsk_...` (your actual key)
3. Make sure there are no extra spaces or quotes around the key

### Error: `Collection not found` when calling `/ask`

**Cause:** You haven't loaded a video yet, or the `chroma_db` folder doesn't exist.
**Fix:** Call `/load-video` first to ingest a video before asking questions.

### Error: `chroma_db` folder gets corrupted

**Cause:** Server crashed during write, or multiple processes writing simultaneously.
**Fix:** Delete the `chroma_db` folder and re-load the video:
```bash
rm -rf chroma_db
```
Then call `/load-video` again.

### Error: `ModuleNotFoundError: No module named 'xxx'`

**Cause:** You forgot to activate the virtual environment, or didn't install dependencies.
**Fix:**
```bash
source venv/bin/activate
pip install -r requirements.txt
```

### Error: Model download fails on first run

**Cause:** No internet connection, or HuggingFace is down.
**Fix:** Make sure you have internet. The `all-MiniLM-L6-v2` model downloads from `huggingface.co`. If corporate firewall blocks it, you can manually download the model and point to a local path.

---

## 16. What Each Dependency Does

| Package | What it does | Why we need it |
|---|---|---|
| `fastapi` | Web framework for building APIs | Creates our 2 endpoints |
| `uvicorn` | ASGI server to run FastAPI | Serves the app on port 8000 |
| `youtube-transcript-api` | Fetches YouTube video subtitles/translations | Gets the transcript from YouTube |
| `langchain` | Framework for building LLM applications | Provides the RAG pipeline structure |
| `langchain-community` | Community integrations for LangChain | ChromaDB vector store connector |
| `langchain-groq` | Groq integration for LangChain | Connects to Groq's LLM API |
| `langchain-huggingface` | HuggingFace integration for LangChain | Uses HuggingFace embedding models |
| `chromadb` | Vector database | Stores and searches embeddings |
| `sentence-transformers` | Generates sentence embeddings | Powers the `all-MiniLM-L6-v2` model |
| `python-dotenv` | Loads `.env` file into environment variables | Reads the GROQ_API_KEY from `.env` |
| `pydantic` | Data validation using Python type annotations | Validates API request/response JSON |

---

## Final Project Structure

After creating all files, your folder should look like this:

```
chatWithYtVideo/
├── main.py              # FastAPI app (2 endpoints)
├── ingest.py            # Fetch transcript + chunk + embed + store
├── retriever.py         # Search ChromaDB + call Groq LLM
├── requirements.txt     # Python dependencies
├── .env                 # GROQ_API_KEY (not committed to git)
├── venv/                # Virtual environment (created by you)
├── chroma_db/           # Created automatically when you load a video
└── FullImplementation.md # This guide
```

---

## Quick Start Cheat Sheet

```bash
# 1. Navigate to project
cd ~/Coding/Projects/AI/chatWithYtVideo

# 2. Activate virtual environment
source venv/bin/activate

# 3. Install dependencies (first time only)
pip install -r requirements.txt

# 4. Start the server
python main.py

# 5. In another terminal — load a video
curl -X POST http://localhost:8000/load-video \
  -H "Content-Type: application/json" \
  -d '{"url": "https://www.youtube.com/watch?v=YOUR_VIDEO_ID"}'

# 6. Ask a question
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What is this video about?"}'
```

That's it. You have a working RAG-based YouTube chat app.
