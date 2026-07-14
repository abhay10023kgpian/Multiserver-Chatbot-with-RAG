from fastapi import FastAPI
from pydantic import BaseModel
from chatbot_backend import chatbot
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage

app = FastAPI()

class reqSchema(BaseModel):
    query: str
    thread_no : int


@app.get('/chatbot')
def status():
    return {'status':'success'}

@app.post('/chatbot')
def invoke(req : reqSchema):
    user_input = req.query
    thread_no = req.thread_no
    CONFIG = {'configurable':{'thread_id' : thread_no}}

    response = chatbot.invoke({'messages':[HumanMessage(user_input)]},config=CONFIG)

    return response