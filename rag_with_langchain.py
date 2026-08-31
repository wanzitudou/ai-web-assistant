import os
import sys

# ----- 强制走国内镜像（解决下载问题）-----
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

from dotenv import load_dotenv
load_dotenv()

# ----- 新版导入（避免弃用警告）-----
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings   # 新路径
from langchain_community.vectorstores import Chroma
from langchain_deepseek import ChatDeepSeek
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

# ---------- 1. 配置 ----------
KNOWLEDGE_BASE_DIR = "./knowledge_base"
PERSIST_DIR = "./chroma_db_langchain"

# ---------- 2. 加载文档 ----------
loader = DirectoryLoader(
    KNOWLEDGE_BASE_DIR,
    glob="*.txt",
    loader_cls=TextLoader,
    loader_kwargs={"encoding": "utf-8"}
)
documents = loader.load()
print(f"📚 已加载 {len(documents)} 个文档")

# ---------- 3. 切分文档 ----------
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=300,
    chunk_overlap=50,
    separators=["\n\n", "\n", "。", "！", "？", "；", "，", " ", ""]
)
chunks = text_splitter.split_documents(documents)
print(f"✂️ 切分为 {len(chunks)} 个文本块")

# ---------- 4. 创建向量数据库（使用新版 HuggingFaceEmbeddings） ----------
embeddings = HuggingFaceEmbeddings(
    model_name="all-MiniLM-L6-v2",
    model_kwargs={'device': 'cpu'},
    encode_kwargs={'normalize_embeddings': True}
)
vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    persist_directory=PERSIST_DIR
)
print(f"✅ 向量数据库已保存至 {PERSIST_DIR}")

# ---------- 5. 创建检索器 ----------
retriever = vectorstore.as_retriever(search_kwargs={"k": 5})

# ---------- 6. 定义 Prompt 模板 ----------
prompt_template = """
现在你是一个幽默风趣的产品推荐官，要用轻松活泼的口吻回答。
请根据以下【参考资料】回答用户问题。如果完全没有，只回答"资料中未找到"。

【参考资料】
{context}

【用户问题】
{question}

回答：
"""
prompt = ChatPromptTemplate.from_template(prompt_template)

# ---------- 7. 初始化 LLM ----------
llm = ChatDeepSeek(
    model="deepseek-chat",
    temperature=0.7,
    api_key=os.getenv("DEEPSEEK_API_KEY")
)

# ---------- 8. 构建 RAG 链 ----------
def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

rag_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)

# ---------- 9. 交互式问答 ----------
print("\n🔍 LangChain RAG 系统已启动！输入 'exit' 退出。")
while True:
    question = input("\n请输入你的问题: ")
    if question.lower() == "exit":
        break
    if not question.strip():
        continue

    print("🤔 思考中...")
    try:
        answer = rag_chain.invoke(question)
        print(f"\n🤖 回答: {answer}")
    except Exception as e:
        print(f"\n❌ 出错: {e}")