"""
app.py —— AI运营助手 主程序
基于 LangChain + FAISS + Streamlit 的 RAG 知识库问答系统。

启动方式：
    streamlit run app.py
"""
import os

# 强制离线模式：模型已在 build_index.py 时下载缓存，禁止连网检查
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_SSL_VERIFY"] = "1"

import ssl
ssl._create_default_https_context = ssl._create_unverified_context

import json
from datetime import datetime

import streamlit as st
from dotenv import load_dotenv
load_dotenv()  # 这行要写在最前面，读取.env里的环境变量

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage


# ==================== 页面配置 ====================
st.set_page_config(
    page_title="AI运营助手",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ==================== 初始化环境变量 ====================
load_dotenv()

# ==================== 路径与常量 ====================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
INDEX_PATH = os.path.join(BASE_DIR, "faiss_index")
FEEDBACK_FILE = os.path.join(BASE_DIR, "feedback.json")
EMBEDDING_MODEL_NAME = "BAAI/bge-small-zh-v1.5"

# ==================== Prompt 预设模板 ====================
PROMPT_TEMPLATES = {
    "标准模式": (
        "你是一个专业的运营助手，基于公司内部文档回答用户问题。"
        "如果文档中没有相关信息，请如实说明。\n"
        "已知信息：\n{context}\n\n"
        "用户问题：{question}"
    ),
    "严格模式": (
        "你只能严格根据以下上下文回答，不得添加任何外部知识。"
        "如果无法回答，直接说'根据现有文档暂时无法回答您的问题'。\n"
        "上下文：\n{context}\n\n"
        "问题：{question}"
    ),
}


# ==================== 缓存资源加载 ====================
@st.cache_resource
def load_embedding_model():
    """加载并缓存 HuggingFace 嵌入模型（首次运行需下载）"""
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL_NAME,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


@st.cache_resource
def load_vector_store():
    """加载并缓存 FAISS 向量库。若索引不存在则返回 None"""
    if not os.path.exists(INDEX_PATH):
        return None
    embeddings = load_embedding_model()

    # FAISS C++ fopen 无法处理中文路径，先复制到纯英文临时目录再加载
    import tempfile
    import shutil

    tmpdir = None
    for base in [r"C:\Windows\Temp", r"C:\Temp", r"D:\Temp"]:
        try:
            os.makedirs(base, exist_ok=True)
            tmpdir = tempfile.mkdtemp(dir=base)
            break
        except Exception:
            continue
    if tmpdir is None:
        raise RuntimeError("无法创建纯英文路径临时目录")

    try:
        for fn in os.listdir(INDEX_PATH):
            shutil.copy2(os.path.join(INDEX_PATH, fn), os.path.join(tmpdir, fn))
        return FAISS.load_local(
            tmpdir, embeddings, allow_dangerous_deserialization=True
        )
    finally:
        try:
            shutil.rmtree(tmpdir)
        except Exception:
            pass


# ==================== LLM 工厂 ====================
def get_llm(model_choice: str):
    """
    根据用户选择创建对应的 LLM 实例。
    返回 (llm, error_msg)，其中 error_msg 为 None 表示成功。
    """
    if model_choice == "DeepSeek Chat":
        api_key = os.getenv("DEEPSEEK_API_KEY")
        if not api_key:
            return None, "未设置 DEEPSEEK_API_KEY，请在 .env 文件中配置"
        return (
            ChatOpenAI(
                model="deepseek-chat",
                api_key=api_key,
                base_url="https://api.deepseek.com/v1",
                temperature=0.3,
            ),
            None,
        )
    else:  # GPT-3.5 Turbo
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            return None, "未设置 OPENAI_API_KEY，请在 .env 文件中配置"
        return (
            ChatOpenAI(
                model="gpt-3.5-turbo",
                api_key=api_key,
                temperature=0.3,
            ),
            None,
        )


# ==================== 知识检索 ====================
def retrieve_context(query: str, vectorstore: FAISS, k: int = 3):
    """
    从 FAISS 向量库检索与 query 最相关的 Top-K 文档块。
    返回: (context_text, sources_list)
    """
    docs_with_scores = vectorstore.similarity_search_with_score(query, k=k)

    sources = []
    context_parts = []
    for i, (doc, score) in enumerate(docs_with_scores, 1):
        filename = os.path.basename(doc.metadata.get("source", "未知"))
        context_parts.append(
            f"[文档块{i}] 来源: {filename}\n{doc.page_content}"
        )
        sources.append(
            {
                "index": i,
                "source": filename,
                "content": doc.page_content,
                "score": round(score, 4),
            }
        )

    return "\n\n".join(context_parts), sources


# ==================== 反馈存储 ====================
def save_feedback(question: str, answer: str, feedback: str):
    """将用户反馈追加写入 feedback.json"""
    record = {
        "timestamp": datetime.now().isoformat(),
        "question": question,
        "answer": answer,
        "feedback": feedback,
    }

    existing = []
    if os.path.exists(FEEDBACK_FILE):
        try:
            with open(FEEDBACK_FILE, "r", encoding="utf-8") as f:
                existing = json.load(f)
        except (json.JSONDecodeError, FileNotFoundError):
            existing = []

    existing.append(record)
    with open(FEEDBACK_FILE, "w", encoding="utf-8") as f:
        json.dump(existing, f, ensure_ascii=False, indent=2)


# ==================== 会话状态初始化 ====================
def init_session_state():
    """初始化 Streamlit 会话状态"""
    if "messages" not in st.session_state:
        st.session_state.messages = []  # 对话历史


# ==================== 侧边栏 ====================
def render_sidebar():
    """渲染侧边栏：模型选择、Prompt 编辑、清空对话"""
    with st.sidebar:
        st.title("⚙️ 设置")

        # ---- 模型选择 ----
        st.subheader("🧠 模型选择")
        model_choice = st.selectbox(
            "大语言模型",
            ["DeepSeek Chat", "GPT-3.5 Turbo"],
            help="切换底层大语言模型。DeepSeek 需配置 DEEPSEEK_API_KEY，GPT-3.5 需配置 OPENAI_API_KEY",
        )

        # ---- Prompt 模板 ----
        st.divider()
        st.subheader("📝 Prompt 模板")
        prompt_mode = st.selectbox(
            "预设模式",
            list(PROMPT_TEMPLATES.keys()),
            help="标准模式：平衡准确性与灵活性；严格模式：仅基于文档回答，不引入外部知识",
        )

        # 可编辑的 Prompt 编辑器
        edited_prompt = st.text_area(
            "Prompt 内容（可编辑）",
            value=PROMPT_TEMPLATES[prompt_mode],
            height=220,
            help="占位符 {context} 和 {question} 会在运行时自动替换",
            key="prompt_editor",
        )

        # 重置按钮
        if st.button("🔄 重置为默认模板", use_container_width=True):
            st.session_state.prompt_editor = PROMPT_TEMPLATES[prompt_mode]
            st.rerun()

        st.divider()

        # ---- 清空对话 ----
        if st.button("🗑️ 清空对话记录", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

        # ---- 系统状态 ----
        st.divider()
        st.subheader("📊 系统状态")
        vectorstore = load_vector_store()
        if vectorstore is not None:
            st.success("✅ 知识库已就绪")
        else:
            st.error("❌ 知识库未构建\n\n请先运行：\n`python build_index.py`")

        msg_count = len(st.session_state.messages) // 2
        st.caption(f"💬 对话轮次: {msg_count}")

        return model_choice, edited_prompt


# ==================== 对话区域 ====================
def render_chat_area():
    """渲染主对话区域（历史消息 + 反馈按钮 + 来源展示）"""
    st.title("🤖 AI运营助手")
    st.caption(
        "基于公司内部文档的智能问答系统 —— 支持产品手册、运营SOP、"
        "客服FAQ、活动规则等文档查询"
    )

    # 遍历显示历史消息
    for idx, msg in enumerate(st.session_state.messages):
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

            # 仅助手消息展示来源和反馈
            if msg["role"] != "assistant":
                continue

            # ---- 参考来源（可展开） ----
            sources = msg.get("sources", [])
            if sources:
                with st.expander("📚 查看参考来源"):
                    for src in sources:
                        st.markdown(
                            f"**文档块 {src['index']}** — "
                            f"`{src['source']}` （相似度: {src['score']}）"
                        )
                        st.info(src["content"])

            # ---- 反馈按钮 ----
            current_feedback = msg.get("feedback")
            if current_feedback is None:
                c1, c2, c3 = st.columns([0.5, 0.5, 9])
                with c1:
                    if st.button("👍", key=f"up_{idx}", help="回答有帮助"):
                        # 找到当前助手消息对应的用户问题
                        prev_q = ""
                        for j in range(idx - 1, -1, -1):
                            if st.session_state.messages[j]["role"] == "user":
                                prev_q = st.session_state.messages[j]["content"]
                                break
                        save_feedback(prev_q, msg["content"], "positive")
                        st.session_state.messages[idx]["feedback"] = "positive"
                        st.rerun()
                with c2:
                    if st.button("👎", key=f"down_{idx}", help="回答没有帮助"):
                        prev_q = ""
                        for j in range(idx - 1, -1, -1):
                            if st.session_state.messages[j]["role"] == "user":
                                prev_q = st.session_state.messages[j]["content"]
                                break
                        save_feedback(prev_q, msg["content"], "negative")
                        st.session_state.messages[idx]["feedback"] = "negative"
                        st.rerun()
            else:
                # 已反馈状态显示
                icon = "👍" if current_feedback == "positive" else "👎"
                st.caption(f"已反馈: {icon}")


# ==================== 主流程 ====================
def main():
    init_session_state()

    # 侧边栏
    model_choice, prompt_template = render_sidebar()

    # 检查向量库是否就绪
    vectorstore = load_vector_store()
    if vectorstore is None:
        render_chat_area()
        st.warning(
            "⚠️ 未检测到知识库索引文件，请先在终端执行以下命令构建索引：\n\n"
            "```bash\npython build_index.py\n```"
        )
        st.stop()

    # 检查 LLM 配置
    llm, llm_error = get_llm(model_choice)
    if llm_error:
        render_chat_area()
        st.sidebar.error(f"❌ {llm_error}")
        st.warning(f"⚠️ {llm_error}，请配置后刷新页面。")
        st.stop()

    # 渲染历史消息
    render_chat_area()

    # ---- 用户输入 ----
    if prompt := st.chat_input("请输入您的问题，如「退款流程是怎样的？」"):
        # 1. 添加用户消息
        st.session_state.messages.append({"role": "user", "content": prompt})

        # 2. 显示用户消息（本次运行中）
        with st.chat_message("user"):
            st.markdown(prompt)

        # 3. 生成回答
        with st.chat_message("assistant"):
            # 检索知识库
            with st.spinner("🔍 正在检索知识库..."):
                context, sources = retrieve_context(prompt, vectorstore)

            # 填充 Prompt 模板
            system_prompt_text = prompt_template.replace(
                "{context}", context
            ).replace("{question}", prompt)

            # 构建消息历史（最近 10 轮 = 20 条）
            chat_messages = [SystemMessage(content=system_prompt_text)]
            for m in st.session_state.messages[-20:]:
                if m["role"] == "user":
                    chat_messages.append(HumanMessage(content=m["content"]))
                elif m["role"] == "assistant":
                    chat_messages.append(AIMessage(content=m["content"]))

            # 调用 LLM
            with st.spinner("💭 正在生成回答..."):
                try:
                    response = llm.invoke(chat_messages)
                    answer = response.content
                except Exception as e:
                    answer = f"❌ 调用大模型出错，请检查 API Key 或网络连接。\n\n错误详情：{e}"

            st.markdown(answer)

            # 显示参考来源
            if sources:
                with st.expander("📚 查看参考来源"):
                    for src in sources:
                        st.markdown(
                            f"**文档块 {src['index']}** — "
                            f"`{src['source']}` （相似度: {src['score']}）"
                        )
                        st.info(src["content"])

            # 保存助手消息到会话
            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": answer,
                    "sources": sources,
                    "feedback": None,
                }
            )

        # 重新运行以刷新消息列表
        st.rerun()


if __name__ == "__main__":
    main()
