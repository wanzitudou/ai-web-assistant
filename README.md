# AI Web Assistant（学习记录）

2026 年 8 月学 LangChain / LangGraph 时的练手项目：用大模型 API + 向量检索做一个会查知识库、会用工具的问答助手。

> 学习记录，不是生产项目。手写检索内核、带评测的 RAG 版本在 [multi-doc-rag-qa](https://github.com/wanzitudou/multi-doc-rag-qa)。

## 里面有什么

- `agent_demo.py` — 最简单的 Agent 入门
- `agent_with_memory.py` — 带多轮记忆的 Agent
- `agent_with_rag.py` — ReAct Agent + 知识库检索（LangGraph `create_react_agent`，工具：查时间、乘法、知识库检索）
- `rag_with_langchain.py` — LangChain 版 RAG（Chroma + `all-MiniLM-L6-v2`）
- `03_web_app/` — Streamlit 网页版

## 运行

```bash
pip install -r 03_web_app/requirements.txt
# 新建 .env，填 DEEPSEEK_API_KEY
python agent_with_rag.py
```

向量库（Chroma）首次运行时本地生成，不提交到仓库。

## 已知问题

- `rag_with_langchain.py` 用的是英文向量模型，中文检索效果差，后来在 multi-doc-rag-qa 里换成了 bge-small-zh
- 没有评测、没有部署，只跑在本地
