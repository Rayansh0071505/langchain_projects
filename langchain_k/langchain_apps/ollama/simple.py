import os
from dotenv import load_dotenv
from langchain_ollama.llms import OllamaLLM
import streamlit as st
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
load_dotenv()

os.environ['OPENAI_API_KEY']=os.getenv("OPENAI_API_KEY")
## Langsmith Tracking
os.environ["LANGSMITH_API_KEY"]=os.getenv("LANGSMITH_API_KEY")
os.environ["LANGCHAIN_TRACING_V2"]="true"
os.environ["LANGSMITH_PROJECT"]=os.getenv("LANGSMITH_PROJECT")

prompt = ChatPromptTemplate.from_messages(
    [
        ("system","You are a helpful financial assistant.Please respond to question"),
        ("user","Question:{question}")
    ]
)
## streamlit framework
st.title("Langchain Demo With Gemma Model")
input_text=st.text_input("What question you have in mind?")

# ollama model
llm = OllamaLLM(model="gemma:2b")
output_parser = StrOutputParser()
chain = prompt |llm|output_parser

if input_text:
    st.write(chain.invoke({"question":input_text}))