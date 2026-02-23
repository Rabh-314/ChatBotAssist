import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from pymongo import MongoClient
from datetime import datetime
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel


load_dotenv()
groq_api_key = os.getenv("GROQ_API_KEY")
mongo_uri = os.getenv("MONGO_URI")

client = MongoClient(mongo_uri)
db = client['chatbot']
collection = db["users"]

class ChatRequest(BaseModel):
    user_id: str
    message: str

#FastAPI app
app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
    allow_credentials=True,
)





llm = ChatGroq(api_key=groq_api_key, model="openai/gpt-oss-20b", temperature=0.7, max_tokens=1000)
promt_template = ChatPromptTemplate.from_messages([
    ("system","""You are a Tester. Your work is to write test cases for new sprint features 
     based on the user stories and acceptance criteria provided by the user."""),
    ("placeholder", "{chat_history}"),
    ("user","{input}")
])

def getChatHistory(user_id):
    messages = collection.find(({"user_id": user_id})).sort("timestamp", -1)
    chat_history = []
    for message in messages:
        chat_history.append((message["role"], message["message"]))
    return chat_history

chains = promt_template | llm


@app.get("/")
def home():
    return {"message": "Hello World"}


@app.post("/chat")
def chat(request: ChatRequest):
    history = getChatHistory(request.user_id)
    response = chains.invoke({"chat_history": history, "input": request.message})
    collection.insert_one({
        "user_id": request.user_id,
        "role":"user",
        "message": request.message,
        "timestamp": datetime.now(),
    })
    
    collection.insert_one({
        "user_id": request.user_id,
        "role":"assistant",
        "message": response.content,
        "timestamp": datetime.now(),
    })
    
    return {"response": response.content}
