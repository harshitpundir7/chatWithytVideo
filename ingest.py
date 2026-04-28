import re
import time
from youtube_transcript_api import YouTubeTranscriptApi
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma


def _is_retriable_transcript_error(error: Exception) -> bool:
    message = str(error).lower()
    retriable_markers = [
        "connection reset",
        "connection aborted",
        "timed out",
        "too many requests",
        "429",
        "parseerror",
        "remote end closed connection",
    ]
    return any(marker in message for marker in retriable_markers)


def _fetch_transcript_entries(video_id: str, languages: list[str]):
    # Support both youtube-transcript-api 0.x and 1.x.
    if hasattr(YouTubeTranscriptApi, "get_transcript"):
        return YouTubeTranscriptApi.get_transcript(video_id, languages=languages)

    api = YouTubeTranscriptApi()
    return api.fetch(video_id, languages=languages)


def _list_transcripts(video_id: str):
    if hasattr(YouTubeTranscriptApi, "list_transcripts"):
        return list(YouTubeTranscriptApi.list_transcripts(video_id))

    api = YouTubeTranscriptApi()
    return list(api.list(video_id))


# extracting the Id from the video
def extract_video_id(url:str)->str:
    short_match = re.match(r"https?://youtu\.be/([a-zA-Z0-9_-]+)", url)
    if short_match:
        return short_match.group(1)
    
    long_match = re.search(r"[?&]v=([a-zA-Z0-9_-]+)", url)
    if long_match:
        return long_match.group(1)
    
    raise ValueError(f"Could not extract video ID from the URL provided: {url}")


# fetching the transcript using the Id of the video and returning the string
def fetch_transcript(video_id:str)->str:
    def _join_text(entries) -> str:
        parts = []
        for entry in entries:
            if isinstance(entry, dict):
                text = entry.get("text", "")
            else:
                text = getattr(entry, "text", "")
            if text:
                parts.append(text)
        return " ".join(parts).strip()

    last_error: Exception | None = None

    for attempt in range(1, 4):
        try:
            # First preference: direct English transcript.
            transcript_data = _fetch_transcript_entries(video_id, ["en"])
            full_text = _join_text(transcript_data)
            if full_text:
                return full_text

            # Fallback: try Hindi directly if English is unavailable.
            transcript_data = _fetch_transcript_entries(video_id, ["hi"])
            full_text = _join_text(transcript_data)
            if full_text:
                return full_text

            # Fallback: list transcripts and try translatable entries.
            transcripts = _list_transcripts(video_id)
            for transcript in transcripts:
                try:
                    if getattr(transcript, "is_translatable", False):
                        translated = transcript.translate("en").fetch()
                        full_text = _join_text(translated)
                        if full_text:
                            return full_text
                except Exception:
                    continue

            # Last fallback: use any available transcript as-is.
            for transcript in transcripts:
                try:
                    full_text = _join_text(transcript.fetch())
                    if full_text:
                        return full_text
                except Exception:
                    continue

            raise ValueError("No usable transcript text was returned by YouTube.")

        except Exception as e:
            last_error = e
            if attempt < 3 and _is_retriable_transcript_error(e):
                time.sleep(attempt)
                continue
            break

    error_message = str(last_error) if last_error else "Unknown transcript error"
    lowered = error_message.lower()

    if "too many requests" in lowered or "429" in lowered:
        raise ValueError(
            "YouTube is rate-limiting transcript requests for this video right now (HTTP 429). "
            "Wait 1-2 minutes and try /load-video again, or try another video/network."
        )

    raise ValueError(
        "Could not retrieve a transcript for this video after retries. "
        "The video may not have accessible captions, or YouTube temporarily blocked transcript access. "
        f"Original error: {error_message}"
    )



# chunking the text of the transcript and returning the list
def chunk_text(full_text:str)->list[str]:
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap = 50, length_function = len)
    chunks = splitter.split_text(full_text)
    return chunks



# createing the instance of Embedding model
def create_embeddings():
    embeddings = HuggingFaceEmbeddings(
        model_name = "all-MiniLM-L6-v2"
    )
    return embeddings


# Main function which actuall Indigest the video
def ingest_video(url: str)-> dict:
    #Extracting the Id
    video_id = extract_video_id(url)

    # Transcript Extraction using the video Id
    transcript = fetch_transcript(video_id)

    # If Not Present Throw Error
    if not transcript or len(transcript.strip()) < 10:
        raise ValueError("Transcript is empty or too short. The video may not have subtitles.")

    # now we are chunking it
    chunks = chunk_text(transcript)

    # Creating the Embedding Model
    embeddings = create_embeddings()

    # Storing in the vector DB
    vectorStore = Chroma.from_texts(
        texts = chunks,
        embedding = embeddings,
        persist_directory = "./chroma_db",
        collection_name = "youtube_transcript"
    )


    # returning the status about the work.
    return{
        "status": "success",
        "video_id" : video_id,
        "chunks_stored": len(chunks),
        "message": f"Video loaded! {len(chunks)} chunks stored. You can now ask questions.",
    }


    