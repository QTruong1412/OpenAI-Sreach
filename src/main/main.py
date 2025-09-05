import io

from langchain_experimental.agents import create_pandas_dataframe_agent
from langchain_openai import ChatOpenAI
import pandas as pd
import chainlit as cl
import os
from typing import Dict, Optional
from chainlit.types import ThreadDict
from dotenv import load_dotenv
from langchain.memory import ConversationBufferMemory
from translate import Translator

load_dotenv()
translator = Translator(to_lang="vi")

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
df = pd.read_csv(os.getenv("FILE_PATH"))
llm = ChatOpenAI(model="gpt-4o", temperature=0, max_tokens=1000)
agent=create_pandas_dataframe_agent(llm, df, verbose=True, allow_dangerous_code=True, max_iterations=20,
                                      max_execution_time=20.0,agent_executor_kwargs={"handle_parsing_errors": True})

def extract(input_text:str)->str:
    lines = input_text.strip().split("\n")
    first_five = "\n".join(lines[:6])
    return first_five
def check_res(text:str)->bool:
    if " is not present in the dataframe" in text:
        return True
    else: return False
@cl.oauth_callback
def oauth_callback(
  provider_id: str,
  token: str,
  raw_user_data: Dict[str, str],
  default_user: cl.User,
) -> Optional[cl.User]:
  return default_user

@cl.set_chat_profiles
async def chat_profile():
    return [
        cl.ChatProfile(
            name="gpt-4o",
            markdown_description="The underlying LLM model is **GPT-4o**.",
            icon="https://th.bing.com/th/id/OIP.zQY7JOo-H41l2HDLgQq4oAHaHa?w=162&h=180&c=7&r=0&o=5&pid=1.7",
        ),
        cl.ChatProfile(
            name="gpt-4o-mini-2024-07-18",
            markdown_description="The underlying LLM model is **GPT-4o mini**.",
            icon="https://th.bing.com/th/id/OIP.zQY7JOo-H41l2HDLgQq4oAHaHa?w=162&h=180&c=7&r=0&o=5&pid=1.7",
        ),
    ]

@cl.on_chat_start
async def on_chat_start():
    app_user = cl.user_session.get("user")
    chat_profile = cl.user_session.get("chat_profile")
    await cl.Message(f"Xin chào {app_user.identifier} đang sử dụng mô hình {chat_profile}").send()
@cl.on_chat_resume
async def on_chat_resume(thread: ThreadDict):
    memory = ConversationBufferMemory(return_messages=True)
    root_messages = [m for m in thread["steps"] if m["parentId"] == None]
    for message in root_messages:
        if message["type"] == "user_message":
            memory.chat_memory.add_user_message(message["output"])
        else:
            memory.chat_memory.add_ai_message(message["output"])

    cl.user_session.set("memory", memory)

@cl.on_message
async def main(message: cl.Message):
    # Run model
    memory = cl.user_session.get("memory")

    response = agent.invoke(message.content)
    if check_res(response["output"]):
        result="Cuốn sách mà người dùng muốn không có trong dữ liệu"
    else:
        result=translator.translate(response["output"])
        result=extract(result)
    # Send a response back to the user
    await cl.Message(
        content=f"{result}",
    ).send()
