import os
import uuid
from dotenv import load_dotenv
from typing import Dict, Optional, List
import re

load_dotenv()

# FastAPI
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

# 3rd-party imports
from mistralai import Mistral
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_classic.schema import Document

from langchain_community.document_loaders import WebBaseLoader
from langchain_classic.tools.retriever import create_retriever_tool

from langchain_groq import ChatGroq
from langchain.agents import create_agent
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_community.utilities import DuckDuckGoSearchAPIWrapper
from langchain_core.tools import Tool

from langgraph.checkpoint.memory import MemorySaver
from langchain_core.messages import HumanMessage

# -------------------------
# CONFIG
# -------------------------
PDF_PATH = r"C:\Users\Amit\Downloads\Saturnin Pitch Deck_compressed.pdf"
MISTRAL_API_KEY = os.getenv("MISTRAL_API_KEY")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

if not MISTRAL_API_KEY:
    raise RuntimeError("Set MISTRAL_API_KEY in .env")
if not GROQ_API_KEY:
    print("Warning: GROQ_API_KEY not set.")

mistral = Mistral(api_key=MISTRAL_API_KEY)

# -------------------------
# Mistral OCR helpers
# -------------------------
def run_mistral_ocr_local(pdf_path: str):
    with open(pdf_path, "rb") as f:
        upload = mistral.files.upload(
            file={"file_name": os.path.basename(pdf_path), "content": f},
            purpose="ocr",
        )
    file_id = upload.id
    print("Uploaded file_id:", file_id)
    o = mistral.ocr.process(model="mistral-ocr-latest", document={"type": "file", "file_id": file_id})
    return o

def mistral_ocr_to_docs(ocr_result):
    docs = []
    for page in getattr(ocr_result, "pages", []):
        txt = getattr(page, "markdown", None)
        if txt is None:
            txt = str(page)
        docs.append(Document(page_content=txt, metadata={"page": getattr(page, "index", None)}))
    return docs

# -------------------------
# Output Parser
# -------------------------
def clean_markdown(text: str) -> str:
    """Remove markdown formatting from text output."""
    if not text:
        return text

    # Remove bold (**text** or __text__)
    text = re.sub(r'\*\*(.+?)\*\*', r'\1', text)
    text = re.sub(r'__(.+?)__', r'\1', text)

    # Remove italic (*text* or _text_)
    text = re.sub(r'\*(.+?)\*', r'\1', text)
    text = re.sub(r'_(.+?)_', r'\1', text)

    # Remove inline code (`code`)
    text = re.sub(r'`(.+?)`', r'\1', text)

    # Remove headers (# ## ###)
    text = re.sub(r'^#{1,6}\s+', '', text, flags=re.MULTILINE)

    # Remove links [text](url) -> text
    text = re.sub(r'\[([^\]]+)\]\([^\)]+\)', r'\1', text)

    # Remove bullet points and list markers
    text = re.sub(r'^\s*[-*+]\s+', '', text, flags=re.MULTILINE)
    text = re.sub(r'^\s*\d+\.\s+', '', text, flags=re.MULTILINE)

    return text.strip()

# -------------------------
# Build retrievers
# -------------------------
def build_pitch_retriever(pdf_path: str):
    ocr_res = run_mistral_ocr_local(pdf_path)
    pages = mistral_ocr_to_docs(ocr_res)
    splitter = RecursiveCharacterTextSplitter(chunk_size=900, chunk_overlap=150)
    chunks = splitter.split_documents(pages)
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    db = FAISS.from_documents(chunks, embeddings)
    return db.as_retriever()

def build_website_retriever(url: str):
    loader = WebBaseLoader(url)
    docs = loader.load()
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = splitter.split_documents(docs)
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    db = FAISS.from_documents(chunks, embeddings)
    return db.as_retriever()

print("Building pitch deck retriever...")
pitch_retriever = build_pitch_retriever(PDF_PATH)
print("Building website retriever...")
website_retriever = build_website_retriever("https://www.saturnin.io/")

# -------------------------
# Tools
# -------------------------
pitch_tool = create_retriever_tool(
    retriever=pitch_retriever,
    name="pitchdeck_tool",
    description="Answer questions specifically using the Saturnin pitch deck content."
)

website_tool = create_retriever_tool(
    retriever=website_retriever,
    name="website_tool",
    description="Answer questions specifically using the Saturnin website content."
)

# Create DuckDuckGo search and wrap it with custom name
search = DuckDuckGoSearchRun(api_wrapper=DuckDuckGoSearchAPIWrapper(max_results=5))
internet_tool = Tool(
    name="web_search",
    func=search.run,
    description="Search the internet for current information, market research, competitors, statistics, trends, or any external information not in the pitch deck or website."
)

tools = [pitch_tool, website_tool, internet_tool]

# -------------------------
# LLM + Agent with Checkpointer
# -------------------------
SYSTEM_PROMPT = """
You are a research assistant that MUST ALWAYS answer using tools.

IMPORTANT:
- NEVER answer directly from your own knowledge.
- ALWAYS call the correct tool before answering.
- The final answer MUST ONLY be based on tool output.

Rules:
1. If user asks anything about Saturnin (scoring, discovery, monitoring, data, team, vision, roadmap, business model), ALWAYS use pitchdeck_tool.
2. If user asks about website UI, messaging, value proposition, design, clarity, or product description → ALWAYS use website_tool.
3. If user asks about market research, competitors, stats, trends, or any external information → ALWAYS use web_search.
4. NEVER output thoughts, reasoning, chain-of-thought, or intermediate text.
5. NEVER answer twice. Only ONE final answer after tool output.

Be concise, evidence-based, and ONLY rely on retrieved info.
"""

llm = ChatGroq(
    api_key=GROQ_API_KEY,
    model_name="openai/gpt-oss-20b",
    stop=["Observation:"],
    temperature=0.05,
    max_tokens=1400
)

checkpointer = MemorySaver()

agent = create_agent(
    tools=tools,
    model=llm,
    system_prompt=SYSTEM_PROMPT,
    checkpointer=checkpointer
)

# -------------------------
# FastAPI App
# -------------------------
app = FastAPI(title="Saturnin Research Assistant")

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Session storage
sessions: Dict[str, str] = {}

# -------------------------
# Models
# -------------------------
class ChatRequest(BaseModel):
    message: str
    session_id: Optional[str] = None

class ChatResponse(BaseModel):
    response: str
    session_id: str
    tools_used: List[str] = []

# -------------------------
# Routes
# -------------------------
@app.get("/", response_class=HTMLResponse)
async def root():
    """Serve the frontend HTML"""
    with open("index.html", "r", encoding="utf-8") as f:
        return f.read()

@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """Handle chat messages"""
    try:
        # Create or retrieve session
        session_id = request.session_id or str(uuid.uuid4())

        # Invoke agent
        resp = agent.invoke(
            {"messages": [HumanMessage(content=request.message)]},
            config={"configurable": {"thread_id": session_id}}
        )

        # Extract assistant response and tool calls
        assistant_text = None
        tools_used = []

        if isinstance(resp, dict) and "messages" in resp:
            messages = resp["messages"]

            # Extract tool calls
            for msg in messages:
                # Check for tool calls in AI messages
                if hasattr(msg, "type") and msg.type == "ai":
                    if hasattr(msg, "tool_calls") and msg.tool_calls:
                        for tool_call in msg.tool_calls:
                            tool_name = tool_call.get("name") if isinstance(tool_call, dict) else getattr(tool_call, "name", None)
                            if tool_name and tool_name not in tools_used:
                                tools_used.append(tool_name)

                # Check for tool messages
                elif hasattr(msg, "type") and msg.type == "tool":
                    tool_name = getattr(msg, "name", None)
                    if tool_name and tool_name not in tools_used:
                        tools_used.append(tool_name)

            # Extract final assistant response
            for msg in reversed(messages):
                if hasattr(msg, "type") and msg.type == "ai":
                    assistant_text = msg.content
                    break
                elif hasattr(msg, "content") and msg.content:
                    assistant_text = msg.content
                    break

        if not assistant_text:
            assistant_text = str(resp)

        # Clean markdown formatting
        clean_text = clean_markdown(assistant_text)

        return ChatResponse(response=clean_text, session_id=session_id, tools_used=tools_used)

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/health")
async def health():
    """Health check endpoint"""
    return {"status": "healthy"}

if __name__ == "__main__":
    import uvicorn
    print("\n🚀 Starting FastAPI server on http://localhost:8080")
    print("📝 Open your browser to start chatting!\n")
    uvicorn.run(app, host="127.0.0.1", port=8080)
