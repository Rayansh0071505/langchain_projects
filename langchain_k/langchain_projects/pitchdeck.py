from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate,MessagesPlaceholder
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_classic.chains.history_aware_retriever import  create_history_aware_retriever
from langchain_classic.chains.retrieval import create_retrieval_chain
from langchain_core.output_parsers import StrOutputParser,BaseOutputParser
from langchain_community.vectorstores import FAISS
import os
from dotenv import load_dotenv
import re
load_dotenv()

os.environ['HUGGING_FACE_TOKEN']=os.getenv("HUGGING_FACE_TOKEN")
os.environ['GROQ_API_KEY']=os.getenv("GROQ_API_KEY")


llm_pitchdeck = ChatGroq(
    model="qwen/qwen3-32b",
    temperature=0.2,
    max_tokens=2400
)

llm_conversation =  ChatGroq(
    model="qwen/qwen3-32b",
    temperature=0.2,
    max_tokens=1500
)

parser = StrOutputParser()
embeddings=HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
splitter = RecursiveCharacterTextSplitter(
    separators=None,
    chunk_size=1000,
    chunk_overlap=200,
    )
loader = PyPDFLoader(
        file_path="C://Users//Amit//Downloads//pitchdeck_pdf.pdf",
        mode = "single",  
        pages_delimiter = ""
    )

document = loader.load()
chunks = splitter.split_documents(document)
vector_store = FAISS.from_documents(documents=chunks, embedding=embeddings)


retriever = vector_store.as_retriever() 
"""
Manual - how we do 
YOUR Manual RAG Logic (without LangChain)

When you build RAG manually, the flow is:

1. User Query → embedding
query_embedding = embed(query)

2. Vector Store Search (cosine similarity)
results = vector_store.similarity_search(query_embedding, k=1)

3. Send retrieved text + query to LLM
answer = llm("Here is your context: ... Now answer: ...")
This is 3-step RAG pipeline.
----------------------------------------------------------------
query_embedding = embed(query)

LangChain - how we do with langchain

-> retriever.invoke(query)

Because retriever automatically:

1) Embeds your query

2) Searches the vector store

3) Returns the top documents

and to make inside chain we used - 
create_retrieval_chain(retriever, runnanble(object)->create_stuff_documents_chain((llm_conversation,prompt)))
in simple we have to pass question/answer chain which is create stuff document chain which send retriever text to llm


| Your Manual Step           | LangChain Component                    |
| -------------------------- | -------------------------------------- |
| Convert query → embedding  | `retriever`                            |
| Cosine similarity search   | `retriever` + `create_retrieval_chain` |
| Send retrieved text to LLM | `create_stuff_documents_chain`         |
| Produce answer             | LLM inside `create_retrieval_chain`    |

"""

store = {} # here for temp we store chat here and runnablechathistory we need data in dict
"""
    inside each messave save like this
    {
    "session_id_1": ChatMessageHistory([
        HumanMessage("..."),
        AIMessage("..."),
        HumanMessage("..."),
        AIMessage("..."),
    ]),

    "session_id_2": ChatMessageHistory([
        HumanMessage("..."),
        AIMessage("..."),
    ])
}

    """



class CleanMarkdownParser(BaseOutputParser):
    def parse(self, text: str) -> str:
        # remove bold/italic
        text = re.sub(r"\*{1,3}(.+?)\*{1,3}", r"\1", text)
        # remove headings (###, ##, #)
        text = re.sub(r"^#+\s*", "", text, flags=re.MULTILINE)
        # remove bullet points
        text = re.sub(r"^\s*[-•]\s*", "", text, flags=re.MULTILINE)
        return text.strip()

clean_parser = CleanMarkdownParser()
def get_memory(session_id:str):
        """
        This ensures:
        Every chat session has persistent history
        Memory grows with each message
        """
        if session_id not in store:
            store[session_id] = ChatMessageHistory()
        return store[session_id]

def setup_rag_with_history():

    # Here is RAG PART
    function = "you are investor assistant and you will answer the questions based on data present in pitch"
    prompt = ChatPromptTemplate.from_messages([
        ("system", 
        "You are investor assistant  and you will answer the questions based on data present in pitch. Answer ONLY using this context:\n\n{context}"
        ),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}")
    ])

    qa_chain = create_stuff_documents_chain(llm_conversation,prompt)
    rag_chain = create_retrieval_chain(retriever,qa_chain)

    # Now if we need to make it memory-enabled RAG: User → rag_with_history → answer (with memory)



    
    # Step 3 
    # Wrap Rag with chat history
    rag_with_history = RunnableWithMessageHistory(
        rag_chain,
        get_memory,
        input_messages_key="input",
        history_messages_key="chat_history"
    )

    """
    | Parameter                             | Meaning                             |
    | ------------------------------------- | ----------------------------------- |
    | `rag_chain`                           | your RAG pipeline                   |
    | `get_memory`                          | fetches chat history by session ID  |
    | `input_messages_key="input"`          | the field name in your prompt       |
    | `history_messages_key="chat_history"` | your ChatPromptTemplate placeholder |

    Now LangChain knows:

    where to insert past messages
    where new user queries go
    how to store assistant replies
    """

#     # Step 5 call it - dont call here
#     response = rag_with_history.invoke(
#     {"input": user_question},
#     config={"configurable": {"session_id": "abc123"}}
# )
    return rag_with_history


def conversation(user_question):
     rag_bot = setup_rag_with_history()

     response = rag_bot.invoke(
          {"input":user_question},
           config={"configurable": {"session_id": "abc123"}
          }
     )
     raw_answer = response["answer"]
     cleaner = clean_parser.parse(raw_answer)
     return cleaner




def batch_summarize(texts, batch_size=5):
    batches = [texts[i:i+batch_size] for i in range(0, len(texts), batch_size)]
    final_summaries = []

    for batch in batches:
        prompt = ChatPromptTemplate.from_template("""
        You are an investor. Summarize the following analyses into key insights:

        {input}
        """)
        chain = prompt | llm_pitchdeck | parser
        summary = chain.invoke({"input": "\n\n".join(batch)})
        final_summaries.append(summary)

    return "\n\n".join(final_summaries)

def analyse_pitch():
    loader = PyPDFLoader(
        file_path="C://Users//Amit//Downloads//pitchdeck_pdf.pdf",
        mode = "single",  
        pages_delimiter = ""
    )
    document = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        separators=None,
        chunk_size=1000,
        chunk_overlap=200,
        )
    
    chunks = splitter.split_documents(document)
    # print("Chunks",chunks)

    # we store chunks like this inside chunks-

    # chunks = [
    #             Document(page_content="first 1000 chars..."),
    #             Document(page_content="next 1000 chars..."),
    #             Document(page_content="next 1000 chars..."),
    #             ...
    #             ]
    combine_analyse = []

    for chunk in chunks:
        prompt = ChatPromptTemplate.from_messages([
            ("system", "You are an expert VC investor specializing in pitch deck analysis."),
            ("human", """
            Analyse the following pitch deck chunk and provide ONLY factual insights.
            Do NOT invent new content. Only analyse what is present.
             
             If the input chunk does not mention something, DO NOT create content.
Respond only based on the given chunk. If information is missing, say "Not enough information in this chunk."


            Chunk:
            {input}
            """)
        ])
        analysis = prompt | llm_pitchdeck | parser
        analysis_call = analysis.invoke({"input": chunk.page_content})
        combine_analyse.append(analysis_call)
    print("combine_analyse",combine_analyse)

    combined_summary = batch_summarize(combine_analyse, batch_size=4)


    
    prompt_combine = ChatPromptTemplate.from_template(
            """
            You are investor, who is specialised in pitch deck and you see problem statement and 
            check whether this company is suitable for invesetment or not.  

            Analyse this part of chunk
            {input}      
            """
        )
    analysis_combine = prompt_combine | llm_pitchdeck | parser
    final_output = analysis_combine.invoke({"input": combined_summary})
    return final_output




# print(conversation("Whats question i had asked before")) when u want to ask directly
while True:
    question = input("\nYou: ")
    response = conversation(question)
    print("Bot",response)