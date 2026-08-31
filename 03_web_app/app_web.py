import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

import streamlit as st
from dotenv import load_dotenv
load_dotenv()

from langchain_deepseek import ChatDeepSeek
from langchain_core.tools import tool
from langgraph.prebuilt import create_react_agent
from langgraph.checkpoint.memory import MemorySaver

# ---------- RAG 及搜索工具导入 ----------
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from tavily import TavilyClient

# ---------- 页面配置 ----------
st.set_page_config(page_title="全能 AI 助手", page_icon="🤖", layout="centered")
st.title("🤖 全能 AI 助手")
st.markdown("支持：时间查询、数学计算、私有知识库检索、联网搜索")

# ---------- 初始化向量数据库 ----------
@st.cache_resource
def load_retriever():
    persist_dir = "./chroma_db_langchain"
    embeddings = HuggingFaceEmbeddings(
        model_name="paraphrase-MiniLM-L3-v2",
        model_kwargs={'device': 'cpu'},
        encode_kwargs={'normalize_embeddings': True}
    )
    vectorstore = Chroma(persist_directory=persist_dir, embedding_function=embeddings)
    return vectorstore.as_retriever(search_kwargs={"k": 5})

retriever = load_retriever()

# ---------- 定义工具 ----------
@tool
def get_current_time():
    """获取当前日期和时间"""
    from datetime import datetime
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

@tool
def multiply(a: float, b: float) -> float:
    """计算两个数字的乘积。"""
    return a * b

@tool
def retrieve_knowledge(query: str) -> str:
    """从私有知识库中检索相关内容。"""
    docs = retriever.invoke(query)
    if not docs:
        return "未找到相关信息。"
    return "\n\n".join([doc.page_content for doc in docs[:3]])

@tool
def search_web(query: str) -> str:
    """使用 Tavily 搜索引擎检索实时网络信息。"""
    tavily = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))
    try:
        response = tavily.search(query=query, max_results=3)
        results = response.get("results", [])
        if not results:
            return "未搜索到相关信息。"
        snippets = [f"{r['title']}: {r['content']}" for r in results]
        return "\n\n".join(snippets)
    except Exception as e:
        return f"搜索出错: {str(e)}"

tools = [get_current_time, multiply, retrieve_knowledge, search_web]

# ---------- 初始化 LLM 和 Agent ----------
@st.cache_resource
def get_agent():
    llm = ChatDeepSeek(
        model="deepseek-chat",
        temperature=0,
        api_key=os.getenv("DEEPSEEK_API_KEY")
    )
    memory = MemorySaver()
    agent = create_react_agent(llm, tools, checkpointer=memory)
    return agent

agent = get_agent()
config = {"configurable": {"thread_id": "web_session"}}

# ---------- 会话状态 ----------
if "messages" not in st.session_state:
    st.session_state.messages = []
if "agent_config" not in st.session_state:
    st.session_state.agent_config = config

# ---------- 显示历史消息 ----------
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# ---------- 输入框 ----------
if prompt := st.chat_input("输入你的问题..."):
    # 显示用户消息
    with st.chat_message("user"):
        st.markdown(prompt)
    st.session_state.messages.append({"role": "user", "content": prompt})

    # 调用 Agent
    with st.chat_message("assistant"):
        with st.spinner("思考中..."):
            try:
                result = agent.invoke(
                    {"messages": [("user", prompt)]},
                    config=st.session_state.agent_config
                )
                answer = result["messages"][-1].content
                st.markdown(answer)
                st.session_state.messages.append({"role": "assistant", "content": answer})
            except Exception as e:
                error_msg = f"❌ 出错: {str(e)}"
                st.error(error_msg)
                st.session_state.messages.append({"role": "assistant", "content": error_msg})
