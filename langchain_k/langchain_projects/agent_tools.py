# agent_tools_fixed.py
import os
import uuid
from dotenv import load_dotenv

load_dotenv()
os.environ['HUGGING_FACE_TOKEN'] = os.getenv("HUGGING_FACE_TOKEN")
os.environ['GROQ_API_KEY'] = os.getenv("GROQ_API_KEY")

# LangChain imports
from langchain_community.tools import ArxivQueryRun, WikipediaQueryRun, DuckDuckGoSearchRun
from langchain_community.utilities import ArxivAPIWrapper, WikipediaAPIWrapper, DuckDuckGoSearchAPIWrapper
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

# agent + history runnables
from langchain.agents import create_agent
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_community.chat_message_histories import ChatMessageHistory

# your LLM
from langchain_groq import ChatGroq

# ----------------------------
# 1) Load PDF -> build vector DB
# ----------------------------
print("Loading PDF and building vector DB...")
loader = PyPDFLoader("C://Users//Amit//Downloads//transformer_research_paper.pdf")
docs = loader.load()
chunks = RecursiveCharacterTextSplitter(chunk_size=1200, chunk_overlap=200).split_documents(docs)

embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
vectordb = FAISS.from_documents(chunks, embeddings)
retriever = vectordb.as_retriever()

# ----------------------------
# 2) Tools
# ----------------------------
arxiv_tool = ArxivQueryRun(api_wrapper=ArxivAPIWrapper(top_k_results=1, doc_content_chars_max=1500))
wiki_tool = WikipediaQueryRun(api_wrapper=WikipediaAPIWrapper(top_k_results=1, doc_content_chars_max=1500))
duck_tool = DuckDuckGoSearchRun(api_wrapper=DuckDuckGoSearchAPIWrapper(max_results=5))

# create_retriever_tool helper (if available in your version)
try:
    from langchain_classic.tools.retriever import create_retriever_tool
    rag_tool = create_retriever_tool(
        retriever,
        name="transformer_rag",
        description="Search transformer research papers stored in the RAG vector DB."
    )
    tools = [rag_tool, arxiv_tool, wiki_tool, duck_tool]
except Exception:
    # fallback: if your package exposes a different helper path, adapt accordingly
    tools = [arxiv_tool, wiki_tool, duck_tool]

# ----------------------------
# 3) LLM (bind tools)
# ----------------------------
llm = ChatGroq(api_key=os.getenv("GROQ_API_KEY"), model_name="openai/gpt-oss-20b", temperature=0.2)
# bind tools to the LLM if available (recommended per docs / examples)
try:
    llm_with_tools = llm.bind_tools(tools)
except Exception:
    # if bind_tools unavailable, just use llm (create_agent will accept tools separately)
    llm_with_tools = llm

# ----------------------------
# 4) system prompt (STRING — important)
# ----------------------------
system_prompt = (
    "You are an expert ML assistant. Explain technical concepts clearly and simply. "
    "If you use external tools, cite them and summarize results for the user."
)

# ----------------------------
# 5) Create agent runnable (using create_agent)
# ----------------------------
agent_runnable = create_agent(model=llm_with_tools, tools=tools, system_prompt=system_prompt)

# ----------------------------
# 6) Memory store + history wrapper
# ----------------------------
store = {}
def get_memory(session_id: str):
    if session_id not in store:
        store[session_id] = ChatMessageHistory()
    return store[session_id]

conv = RunnableWithMessageHistory(
    agent_runnable,
    input_messages_key="input",     # the new user query arrives under "input"
    history_messages_key="messages",# history will be read/written under "messages"
    get_session_history=get_memory
)

# ----------------------------
# 7) Terminal loop (invoke with configurable.session_id)
# ----------------------------
session_id = uuid.uuid4().hex
print("Session id:", session_id)

while True:
    q = input("User: ").strip()
    if not q:
        continue
    # IMPORTANT: RunnableWithMessageHistory requires the config to include session_id under configurable
    result = conv.invoke(
        {"input": q},
        config={"configurable": {"session_id": session_id}}
    )
    print(result)

    # result format from create_agent / RunnableWithMessageHistory often contains messages list
    # try common extraction patterns:
    if isinstance(result, dict) and "messages" in result:
        # last assistant message content
        try:
            print("AI:", result["messages"][-1].content)
        except Exception:
            print("AI (raw):", result)
    elif isinstance(result, dict) and "output" in result:
        print("AI:", result["output"])
    else:
        print("AI (raw):", result)
