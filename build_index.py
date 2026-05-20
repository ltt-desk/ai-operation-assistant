"""
build_index.py —— FAISS 向量索引构建脚本
从 data/ 文件夹加载所有 .txt 文档，分割、向量化并保存到 faiss_index/ 目录。

使用方法：
    python build_index.py
"""
# ========== 解决SSL证书问题 + 国内镜像加速 ==========
import os
os.environ["CURL_CA_BUNDLE"] = ""  # 关闭SSL证书验证
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"  # 切换HuggingFace国内镜像
# ====================================================

# 下面是你原本的代码...
import os
import sys

# 解决 Windows 环境下 SSL 证书校验失败的问题（仅限本地开发）
import ssl
ssl._create_default_https_context = ssl._create_unverified_context
os.environ["HF_HUB_DISABLE_SSL_VERIFY"] = "1"

import requests as _requests
_original_send = _requests.Session.send
def _patched_send(self, request, **kwargs):
    kwargs["verify"] = False
    return _original_send(self, request, **kwargs)
_requests.Session.send = _patched_send

from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS


# ==================== 路径配置 ====================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
INDEX_DIR = os.path.join(BASE_DIR, "faiss_index")

# 👇 新增这一行：自动创建索引目录（如果不存在，存在也不会报错）
os.makedirs(INDEX_DIR, exist_ok=True)

# 嵌入模型名称（中文语义向量，兼顾效果与速度）
EMBEDDING_MODEL = "BAAI/bge-small-zh-v1.5"


def check_data_dir() -> list:
    """检查 data/ 目录是否存在，列出所有 .txt 文件"""
    if not os.path.exists(DATA_DIR):
        print(f"[错误] 数据目录不存在: {DATA_DIR}")
        print("请先创建 data/ 文件夹并放入 .txt 文档。")
        return []

    txt_files = [f for f in os.listdir(DATA_DIR) if f.endswith(".txt")]
    if not txt_files:
        print(f"[错误] data/ 目录下没有 .txt 文件。")
        print("请将知识库文档（.txt 格式）放入 data/ 文件夹。")
        return []

    print(f"找到 {len(txt_files)} 个文档文件:")
    for f in txt_files:
        file_path = os.path.join(DATA_DIR, f)
        # 统计字符数
        with open(file_path, "r", encoding="utf-8") as fp:
            char_count = len(fp.read())
        print(f"  - {f} ({char_count} 字符)")
    return txt_files


def load_and_split_documents() -> list:
    """加载 data/ 下所有 .txt 文件，按 chunk_size=500, overlap=50 分割"""
    print("\n[1/4] 正在加载文档...")
    loader = DirectoryLoader(
        DATA_DIR,
        glob="*.txt",
        loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf-8"},
    )
    documents = loader.load()
    print(f"  已加载 {len(documents)} 篇文档")

    print("\n[2/4] 正在分割文本...")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
        separators=["\n\n", "\n", "。", "！", "？", "；", "，", " ", ""],
    )
    chunks = text_splitter.split_documents(documents)
    print(f"  分割完成，共生成 {len(chunks)} 个文本块 (chunk_size=500, overlap=50)")

    # 打印前3个块的预览
    for i, chunk in enumerate(chunks[:3], 1):
        src = os.path.basename(chunk.metadata.get("source", "?"))
        preview = chunk.page_content[:80].replace("\n", " ")
        print(f"  [预览] 块{i} ({src}): {preview}...")

    return chunks


def build_and_save_index(chunks: list):
    """向量化并构建 FAISS 索引，保存到本地"""
    print("\n[3/4] 正在加载嵌入模型...")
    print(f"  模型: {EMBEDDING_MODEL} （首次使用将自动下载，约100MB）")
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )

    print("\n[4/4] 正在构建 FAISS 向量索引...")
    vectorstore = FAISS.from_documents(chunks, embeddings)

    # 保存到本地 —— FAISS C++ fopen 无法处理含中文的路径，
    # 必须用纯 ASCII 临时目录中转
    import tempfile
    import shutil

    os.makedirs(INDEX_DIR, exist_ok=True)

    # 尝试多个纯 ASCII 临时目录（避开中文用户名的 %TEMP%）
    tmpdir = None
    for base in [r"C:\Windows\Temp", r"C:\Temp", r"D:\Temp"]:
        try:
            os.makedirs(base, exist_ok=True)
            tmpdir = tempfile.mkdtemp(dir=base)
            break
        except Exception:
            continue
    if tmpdir is None:
        raise RuntimeError("无法创建纯英文路径的临时目录，请手动创建 C:\\Temp 文件夹后重试")

    try:
        vectorstore.save_local(tmpdir)
        for fn in os.listdir(tmpdir):
            src = os.path.join(tmpdir, fn)
            dst = os.path.join(INDEX_DIR, fn)
            if os.path.exists(dst):
                os.remove(dst)
            shutil.move(src, dst)
    finally:
        try:
            shutil.rmtree(tmpdir)
        except Exception:
            pass

    print(f"\n{'='*50}")
    print(f"  索引构建完成！")
    print(f"  文档块总数: {len(chunks)}")
    print(f"  索引位置: {INDEX_DIR}/")
    print(f"{'='*50}")


def main():
    """主流程"""
    print("=" * 50)
    print("  AI运营助手 —— FAISS 向量索引构建工具")
    print("=" * 50)

    if not check_data_dir():
        sys.exit(1)

    try:
        chunks = load_and_split_documents()
        build_and_save_index(chunks)
    except Exception as e:
        print(f"\n[错误] 索引构建失败: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
