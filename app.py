import streamlit as st
from dotenv import load_dotenv
from typing_extensions import TypedDict
import google.generativeai as genai
import os
from youtube_transcript_api import YouTubeTranscriptApi
from urllib.parse import urlparse, parse_qs
from langgraph.graph import StateGraph, END

# -------- SETUP --------
load_dotenv()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
genai.configure(api_key=GEMINI_API_KEY)
model = genai.GenerativeModel("gemini-3-flash-preview")

# -------- STATE --------
class GraphState(TypedDict):
    youtube_url: str
    transcript: str
    summary: str

# -------- HELPER: Extract Video ID --------
def get_video_id(url):
    parsed = urlparse(url)
    if parsed.hostname == "youtu.be":
        return parsed.path[1:]
    if parsed.hostname in ("www.youtube.com", "youtube.com"):
        return parse_qs(parsed.query).get("v", [None])[0]

# -------- NODE 1: TRANSCRIPT --------
def extract_transcript_node(state: GraphState):
    try:
        video_id = get_video_id(state["youtube_url"])

        api = YouTubeTranscriptApi()
        transcript_data = api.fetch(video_id)

        transcript = " ".join(chunk.text for chunk in transcript_data)

        return {**state, "transcript": transcript}

    except Exception as e:
        return {**state, "transcript": f"Error: {str(e)}"}

# -------- NODE 2: SUMMARY --------
def summary_node(state: GraphState):
    transcript = state["transcript"]

    prompt = f"""
You are a YouTube video summarizer.
Summarize the video into clear bullet points within 200 words.

Transcript:
{transcript}
"""

    response = model.generate_content(prompt)
    return {**state, "summary": response.text}

# -------- BUILD GRAPH --------
builder = StateGraph(GraphState)
builder.add_node("get_transcript", extract_transcript_node)
builder.add_node("summarize", summary_node)

builder.set_entry_point("get_transcript")
builder.add_edge("get_transcript", "summarize")
builder.add_edge("summarize", END)

graph = builder.compile()

# -------- STREAMLIT UI --------
st.title("🎥 YouTube Video → AI Notes")

youtube_link = st.text_input("Enter YouTube Video URL")

if youtube_link:
    video_id = get_video_id(youtube_link)
    st.image(f"http://img.youtube.com/vi/{video_id}/0.jpg", use_column_width=True)

if st.button("Generate Notes"):
    with st.spinner("Processing video..."):
        result = graph.invoke({"youtube_url": youtube_link})

    if "Error" in result["transcript"]:
        st.error(result["transcript"])
    else:
        st.subheader("📄 AI Summary")
        st.write(result["summary"])
