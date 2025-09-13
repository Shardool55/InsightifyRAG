import os
# --- Environment Variables ---
os.environ["GROQ_API_KEY"] = os.environ.get("GROQ_API_KEY")
os.environ["LANGCHAIN_TRACING_V2"] = "true"
os.environ["LANGCHAIN_PROJECT"] = "Rag_chatbot"
os.environ["LANGCHAIN_API_KEY"] = os.environ.get("LANGCHAIN_API_KEY")
os.environ["LANGSMITH_ENDPOINT"] = "https://api.smith.langchain.com"  # Enable LangSmith console

from langchain.chat_models import init_chat_model
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from pydantic import BaseModel, Field

# --- LLM Initialization ---
llm = init_chat_model("llama-3.1-8b-instant", model_provider="groq")
# --- Simple LLM Call ---
llm_response = llm.invoke("what is the capital of india?")
print("LLM Response:", llm_response)

# --- Output Parsing ---
output_parser = StrOutputParser()
parsed_output = output_parser.invoke(llm_response)
print("Parsed Output:", parsed_output)  

# --- Simple Chain ---
chain = llm | output_parser
print("Chain Output:", chain.invoke("what is the capital of india?"))

# --- Structured Output Example ---
class Mobilereview(BaseModel):
    name: str = Field(description="Name and model of the phone")
    rating: float = Field(description="Rating of the phone")
    summary: str = Field(description="Brief summary of the phone")

review_text = (
    "Just got my hands on the new galaxy s21 and wow thing thing is slick, "
    "the screen is gorgeous, colours pop like crazy, overall I like it and a solid 4.5 out of 5"
)
structured_llm = llm.with_structured_output(Mobilereview)
output = structured_llm.invoke(review_text)
print("Structured Output:", output)

# --- Prompt Template Example ---
prompt = ChatPromptTemplate.from_template("what is the capital of {country}")
print("Prompt Output:", prompt.invoke({"country": "india"}))

# --- Prompt + LLM + Output Parser Chain ---
chain = prompt | llm | output_parser
print("Prompt+LLM+Parser Chain Output:", chain.invoke({"country": "USA"}))

# --- Bot Behaviour Example ---
system_message = SystemMessage(content="You are a helpful assistant with a little bit of humour")
human_message = HumanMessage(content="Tell me about the capitals of the world")
print("Bot Behaviour Output:", llm.invoke([system_message, human_message]))
# We can also create a ChatPromptTemplate for this as well

# --- DOCX loading and Text Splitter Example ---
from langchain_community.document_loaders import Docx2txtLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from glob import glob

doc_folder = "TechNovaDocs"
doc_paths = glob(os.path.join(doc_folder, "*.docx"))
all_documents = []
for doc_path in doc_paths:
    loader = Docx2txtLoader(doc_path)
    docs = loader.load()
    all_documents.extend(docs)
print(f"Loaded {len(all_documents)} documents from {doc_folder} folder")

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=100,
    chunk_overlap=50,
    length_function=len
)
split_docs = text_splitter.split_documents(all_documents)
print(f"Split into {len(split_docs)} chunks")
if split_docs:
    print(split_docs[0].page_content)  # Display the first chunk

# EMBEDDINGS
from langchain_community.embeddings.sentence_transformer import SentenceTransformerEmbeddings
embedding_function = SentenceTransformerEmbeddings(model_name="all-MiniLM-L6-v2")
document_embeddings = embedding_function.embed_documents([doc.page_content for doc in split_docs])
print(document_embeddings[0])  # Display the first embedding vector

from langchain_chroma import Chroma
collection_name = "my_collection"
vectorstore = Chroma.from_documents(
    documents=split_docs,
    embedding=embedding_function,  # <-- use 'embedding', not 'embedding_function'
    collection_name=collection_name
)
print("Vector store created")

# Checking familiarity with the data
query = "When was the Technova institution founded?"
search_results = vectorstore.similarity_search(query, k=3)
for i, result in enumerate(search_results, 1):
    print(f"Result {i}: {result}")
    print(f"Document Content: {result.page_content}")

retriever = vectorstore.as_retriever(search_type="similarity", search_kwargs={"k": 2})
retriever.invoke("When was the Technova institution founded?")

from langchain_core.prompts import ChatPromptTemplate
template = """Answer the question based only on the context provided:\n{context}\nQuestion: {question}\nAnswer:"""
prompt = ChatPromptTemplate.from_template(template)

from langchain.schema.runnable import RunnablePassthrough
rag_chain = (
    {"context": retriever, "question": RunnablePassthrough()} | prompt
)
rag_chain.invoke("When was the Technova institution founded?")

def docs2str(docs):
    return "\n\n".join([doc.page_content for doc in docs])

rag_chain = (
    {"context": retriever | docs2str, "question": RunnablePassthrough()} | prompt
)
rag_chain.invoke("When was the Technova institution founded?")

rag_chain = (
    {"context": retriever | docs2str, "question": RunnablePassthrough()} | prompt | llm |  StrOutputParser()
)
question = "When was the Technova institution founded?"
response = rag_chain.invoke(question)
print(response)

from langchain_core.messages import HumanMessage, AIMessage
chat_history = []
chat_history.extend([
    HumanMessage(content=question),
    AIMessage(content=response)
])
print(chat_history)

from langchain_core.prompts import MessagesPlaceholder
contextualize_q_system_prompt = (
    "Given a chat history and the latest user question "
    "which might reference context in the chat history"
    "formulate a standalone question which can be understood"
    "without the chat history, do not answer the question"
    "just formulate it if needed and otherwise return it as is"
)
contextualize_q_prompt = ChatPromptTemplate.from_messages([
    ("system", contextualize_q_system_prompt),
    MessagesPlaceholder("chat_history"),
    ("human", "{input}"),
])
contextualize_chain = contextualize_q_prompt | llm | StrOutputParser()
contextualize_chain.invoke({"input": "Where is it headquartered?", "chat_history": chat_history})

from langchain.chains import create_history_aware_retriever
print('llm:', llm)
print('retriever:', retriever)
print('contextualize_q_prompt:', contextualize_q_prompt)
history_aware_retriever = create_history_aware_retriever(
    llm, retriever, contextualize_q_prompt
)
print('history_aware_retriever:', history_aware_retriever)
result = history_aware_retriever.invoke({"input": "Where is it headquartered?", "chat_history": chat_history})
print('Result:', result)

from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
qa_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful AI Assistant. Use the following context to answer the user's question"),
    ("system", "Context: {context}"),
    MessagesPlaceholder(variable_name="chat_history"),
    ("human", "{input}")
])
question_answer_chain = create_stuff_documents_chain(llm, qa_prompt)
rag_chain = create_retrieval_chain(history_aware_retriever, question_answer_chain)

rag_chain.invoke({"input": "WHere is it headquartered", "chat_history": chat_history})

import sqlite3
from datetime import datetime
DB_NAME = "rag_app.db"
def get_db_connection():
    conn = sqlite3.connect(DB_NAME)
    conn.row_factory = sqlite3.Row
    return conn
def create_application_logs():
    conn = get_db_connection()
    conn.execute('''CREATE TABLE IF NOT EXISTS application_logs
                    (id INTEGER PRIMARY KEY AUTOINCREMENT,
                     session_id TEXT,
                     user_query TEXT,
                     gpt_response TEXT,
                     model TEXT,
                     created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP)''')
    conn.close()
def insert_application_logs(session_id, user_query, gpt_response, model):
    conn = get_db_connection()
    conn.execute('INSERT INTO application_logs (session_id, user_query, gpt_response, model) VALUES (?, ?, ?, ?)',
                 (session_id, user_query, gpt_response, model))
    conn.commit()
    conn.close()
def get_chat_history(session_id):
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute('SELECT user_query, gpt_response FROM application_logs WHERE session_id = ? ORDER BY created_at', (session_id,))
    messages = []
    for row in cursor.fetchall():
        messages.extend([
            {"role": "human", "content": row['user_query']},
            {"role": "ai", "content": row['gpt_response']}
        ])
    conn.close()
    return messages
# Initialize the database
create_application_logs()

import uuid
session_id = str(uuid.uuid4())
chat_history = get_chat_history(session_id)
print(chat_history)
question1 = "When was GreenGrow Innovations founded?"
answer1 = rag_chain.invoke({"input": question1, "chat_history": chat_history})['answer']
insert_application_logs(session_id, question1, answer1, "llama-3.1-8b-instant")
print(f"Human: {question1}")
print(f"AI: {answer1}\n")

question2 = "Where it is headquartered?"
chat_history = get_chat_history(session_id)
print(chat_history)
answer2 = rag_chain.invoke({"input": question2, "chat_history": chat_history})['answer']
insert_application_logs(session_id, question2, answer2, "llama-3.1-8b-instant")
print(f"Human: {question2}")
print(f"AI: {answer2}\n")

session_id = str(uuid.uuid4())
question = "What is GreenGrow"
chat_history = get_chat_history(session_id)
print(chat_history)
answer = rag_chain.invoke({"input": question, "chat_history": chat_history})['answer']
insert_application_logs(session_id, question, answer, "llama-3.1-8b-instant")
print(f"Human: {question}")
print(f"AI: {answer}\n")
