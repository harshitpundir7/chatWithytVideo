# Lets first Import all the dependencies we need 
import os
from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_groq import ChatGroq
from langchain.prompts import ChatPromptTemplate


load_dotenv()

# loading the Vector Store and returning it.
def load_vectorStore():
    embeddings = HuggingFaceEmbeddings(
        model_name = "all-MiniLM-L6-v2"
    )

    vectorStore = Chroma(
        persist_directory = "./chroma_db",
        embedding_function = embeddings,
        collection_name = "youtube_transcript"
    )
    return vectorStore


#retriving the Chunks from the Vector DB
def retrive_chunks(question: str, k:int =4) -> list[str]:
    vectorStore = load_vectorStore()
    result = vectorStore.similarity_search(query = question, k = k)
    chunks = [doc.page_content for doc in result]
    return chunks

#Now building the prompt for the llm.
def build_prompt(context:str, question: str) -> ChatPromptTemplate:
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
        )
    ])
    return prompt



#Initialize the LLM means initialize the LLM and returning it
def get_llm():
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError(f"GROQ_API_KEY not found. Set it in your .env file.")
    
    llm = ChatGroq(
        model="llama-3.1-8b-instant",
        api_key = api_key,
        temperature = 0.2
    )
    return llm


#final Step is to ask the question from the llm: it will returning the dict
def ask_question(question: str)-> dict:
    chunks = retrive_chunks(question, k=4)
    if not chunks:
        return {
            "answer": "No relevant information found. Make sure you have loaded a video first.",
            "chunks_used": 0,
        }
    
    context = "\n\n---\n\n".join(chunks)

    prompt = build_prompt(context, question)

    llm = get_llm()

    chain = prompt | llm
    response = chain.invoke({"context": context, "question": question})

    return {
        "answer": response.content,
        "chunks_used": len(chunks),
    }