import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

from dotenv import load_dotenv
load_dotenv()

from langchain_deepseek import ChatDeepSeek
from langchain_core.tools import tool
from langgraph.prebuilt import create_react_agent
from langgraph.checkpoint.memory import MemorySaver   # 记忆模块

# ---------- RAG 相关导入 ----------
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

# ---------- 1. 加载向量数据库 ----------
persist_dir = "./chroma_db_langchain"
embeddings = HuggingFaceEmbeddings(
    model_name="all-MiniLM-L6-v2",
    model_kwargs={'device': 'cpu'},
    encode_kwargs={'normalize_embeddings': True}
)
vectorstore = Chroma(persist_directory=persist_dir, embedding_function=embeddings)
retriever = vectorstore.as_retriever(search_kwargs={"k": 5})

# ---------- 2. 定义工具 ----------
@tool
def get_current_time():
    """获取当前日期和时间，返回格式为 'YYYY-MM-DD HH:MM:SS'"""
    from datetime import datetime
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

@tool
def multiply(a: float, b: float) -> float:
    """计算两个数字的乘积。"""
    return a * b

@tool
def retrieve_knowledge(query: str) -> str:
    """从知识库中检索与查询相关的内容。用于回答关于公司、产品、技术等内部知识的问题。"""
    docs = retriever.invoke(query)
    if not docs:
        return "未找到相关信息。"
    context = "\n\n".join([doc.page_content for doc in docs[:3]])
    return context

tools = [get_current_time, multiply, retrieve_knowledge]

# ---------- 3. 初始化 LLM ----------
llm = ChatDeepSeek(
    model="deepseek-chat",
    temperature=0,
    api_key=os.getenv("DEEPSEEK_API_KEY")
)

# ---------- 4. 创建带记忆的 Agent ----------
memory = MemorySaver()   # 创建内存存储，用于保存对话历史
agent = create_react_agent(llm, tools, checkpointer=memory)

# 每个会话需要一个唯一的 thread_id，这里固定为 "user_session"
config = {"configurable": {"thread_id": "user_session"}}

# ---------- 5. 交互循环 ----------
print("\n🧠 带记忆的全能 Agent 已启动！")
print("  - 时间查询（'现在几点了'）")
print("  - 数学计算（'12 乘以 34'）")
print("  - 知识库问题（'公司介绍'、'产品功能'）")
print("  - 连续对话（Agent 会记住你之前说过什么）")
print("输入 'exit' 退出。\n")

while True:
    user_input = input("你: ")
    if user_input.lower() == "exit":
        break
    if not user_input.strip():
        continue

    try:
        # 带记忆的调用：传入 config
        result = agent.invoke(
            {"messages": [("user", user_input)]},
            config=config
        )
        answer = result["messages"][-1].content
        print(f"助手: {answer}\n")
    except Exception as e:
        print(f"❌ 出错: {e}\n")