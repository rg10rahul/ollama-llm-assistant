import streamlit as st
from langchain_community.chat_models import ChatOllama
from langchain_core.output_parsers import StrOutputParser
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
import os
from dotenv import load_dotenv

load_dotenv()
os.environ["LANGSMITH_TRACING"] = "true"
os.environ["LANGSMITH_API_KEY"] = os.getenv("LANGSMITH_API_KEY")

st.title("Ask anything from our chatbot!")

model_options = ["deepseek-r1", "llama3.1", "mistral"]
selected_model = st.selectbox("Select Model", model_options, index=0)

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if prompt := st.chat_input("Enter your question"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner(f"Thinking with {selected_model}..."):
            try:
                llm = ChatOllama(model=selected_model)
                
                messages = [SystemMessage(content="You are a helpful assistant. Please answer the user's queries.")]
                for msg in st.session_state.messages:
                    if msg["role"] == "user":
                        messages.append(HumanMessage(content=msg["content"]))
                    else:
                        messages.append(AIMessage(content=msg["content"]))
                
                response = llm.invoke(messages)
                content = response.content
                
                st.markdown(content)
                st.session_state.messages.append({"role": "assistant", "content": content})
                
            except Exception as e:
                st.error(f"An error occurred: {e}")