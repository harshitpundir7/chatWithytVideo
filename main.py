from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel
from ingest import ingest_video
from retriever import ask_question

app = FastAPI(
    title="Chat With Youtube Video",
    description="Load a YouTube video transcript and ask questions about it using RAG.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


class LoadVideoRequest(BaseModel):
    url:str

class LoadVideoResponse(BaseModel):
    status: str
    video_id: str
    chunks_stored: int
    message: str

class AskRequest(BaseModel):
    question:str

class AskResponse(BaseModel):
    answer: str
    chunks_used:int


#Creating the endpoints

@app.post("/load-video", response_model = LoadVideoResponse)
def load_video(request: LoadVideoRequest):
    try:
        result = ingest_video(request.url)
        return LoadVideoResponse(**result)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error loading video: {str(e)}")


@app.post("/ask", response_model= AskResponse)
def ask(request: AskRequest):
    try:
        result = ask_question(request.question)
        return AskResponse(** result)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error answering question: {str(e)}")


@app.get("/")
def root():
    return {"message": "Chat with YouTube Video API is running. Use /load-video, /ask, and /ui endpoints."}


@app.get("/ui")
def ui_page():
    return FileResponse("index.html")
