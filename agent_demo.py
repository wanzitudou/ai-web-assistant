import os
from dotenv import load_dotenv
load_dotenv()

from langchain_deepseek import ChatDeepSeek
from langchain_core.tools import tool
from langgraph.prebuilt import create_react_agent   # 正确的导入路径

# ---------- 定义工具 ----------
@tool
def get_current_time():
    """获取当前日期和时间，返回格式为 'YYYY-MM-DD HH:MM:SS'"""
    from datetime import datetime
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

@tool
def multiply(a: float, b: float) -> float:
    """计算两个数字的乘积。"""
    return a * b

tools = [get_current_time, multiply]

# ---------- 初始化 LLM ----------
llm = ChatDeepSeek(
    model="deepseek-chat",
    temperature=0,
    api_key=os.getenv("DEEPSEEK_API_KEY")
)

# ---------- 创建 Agent ----------
# create_react_agent 自动处理 ReAct 循环，无需手动定义 Prompt
agent = create_react_agent(llm, tools)

# ---------- 交互循环 ----------
print("\n🤖 Agent 已启动！你可以问：")
print("  - '现在几点了？'")
print("  - '计算 123 乘以 456'")
print("  - '今天是几号？'")
print("输入 'exit' 退出。\n")

while True:
    user_input = input("你: ")
    if user_input.lower() == "exit":
        break
    if not user_input.strip():
        continue

    try:
        # 使用 invoke，输入格式为 messages 列表
        result = agent.invoke({"messages": [("user", user_input)]})
        # 提取最后一条 AI 回复
        answer = result["messages"][-1].content
        print(f"助手: {answer}\n")
    except Exception as e:
        print(f"❌ 出错: {e}\n")