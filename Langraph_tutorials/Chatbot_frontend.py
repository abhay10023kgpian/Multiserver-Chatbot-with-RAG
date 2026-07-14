import streamlit as st
from langchain_core.messages import HumanMessage
import requests
from chatbot_backend import chatbot
URL = 'http://127.0.0.1:8000'
CONFIG = {'configurable':{'thread_id' : 'thread-1'}}

if 'message_history' not in st.session_state:
    st.session_state['message_history'] = []

for message in st.session_state['message_history']:
    with st.chat_message(message['role']):
        st.text(message['content'])

user_input = st.chat_input('type here ')

if user_input:
    st.session_state['message_history'].append({'role': 'user', 'content': user_input})
    with st.chat_message('user'):
        st.text(user_input)
    
    # response = chatbot.invoke({'messages':[HumanMessage(user_input)]},config=CONFIG).json()
    # aimessage = response["messages"][-1]["content"]


    body = {
        'query':user_input,
        'thread_no':1
    }
    response = requests.post(f'{URL}/chatbot', json = body)
    data = response.json()

    aimessage = data["messages"][-1]["content"]

    st.session_state['message_history'].append({'role':'assistant', 'content':aimessage})

    with st.chat_message('assistant'):
        st.text(aimessage)
    print(aimessage)

