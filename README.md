# AI运营助手 — 基于 LangChain + FAISS 的业务知识问答系统

基于 RAG（检索增强生成）架构的智能问答系统，帮助运营团队通过自然语言快速查询产品手册、运营SOP、客服FAQ等内部文档。

## 功能列表

| 功能 | 说明 |
|------|------|
| 📄 文档自动加载 | 自动读取 `data/` 文件夹下所有 `.txt` 文档作为知识库 |
| ✂️ 智能文本分割 | 使用 RecursiveCharacterTextSplitter，chunk_size=500, overlap=50 |
| 🔍 向量语义检索 | HuggingFace BGE-small-zh-v1.5 中文嵌入模型 + FAISS 向量数据库 |
| 💬 智能问答 | 检索 Top-3 相关文档块，由 LLM 生成准确回答 |
| 🔄 多模型切换 | 侧边栏下拉选择 DeepSeek Chat 或 GPT-3.5 Turbo |
| 📝 Prompt 实时调试 | 预设标准/严格两种模板，支持自由编辑 Prompt 文本 |
| 📚 答案溯源 | 展开「查看参考来源」可查看 Top-3 文档片段及文件名 |
| 👍 反馈收集 | 每条回答提供 👍/👎 按钮，记录保存至 feedback.json |
| 💭 多轮对话 | 保持对话历史，支持连续提问与上下文追问 |
| 🗑️ 清空对话 | 一键清除聊天记录 |
| 🛡️ 拒答能力 | 文档无相关信息时明确告知无法回答 |

## 项目结构

```
ai-operation-assistant/
├── app.py                  # Streamlit 主程序
├── build_index.py          # FAISS 索引构建脚本
├── requirements.txt        # Python 依赖
├── .env.example            # 环境变量示例
├── .gitignore              # Git 忽略规则
├── README.md               # 项目文档
├── data/                   # 知识库源文档
│   ├── 产品介绍.txt
│   ├── 运营SOP.txt
│   ├── 客服FAQ.txt
│   └── 活动规则.txt
├── faiss_index/            # FAISS 向量索引（由 build_index.py 生成）
└── feedback.json           # 用户反馈记录（运行中生成）
```

## 快速开始

### 1. 环境要求

- Python 3.10+
- Windows / macOS / Linux
- 至少配置一个 LLM 的 API Key

### 2. 创建虚拟环境（推荐）

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS / Linux
python3 -m venv venv
source venv/bin/activate
```

### 3. 安装依赖

```bash
pip install -r requirements.txt
```

### 4. 配置 API Key

```bash
# 复制示例文件为正式配置
copy .env.example .env    # Windows
# cp .env.example .env    # macOS / Linux
```

编辑 `.env` 文件，填入你的 API Key：

```ini
DEEPSEEK_API_KEY=sk-你的key
OPENAI_API_KEY=sk-你的key    # 可选
```

> 至少配置一个模型的 Key 即可使用。

### 5. 构建知识库索引

```bash
python build_index.py
```

首次运行会自动下载 BAAI/bge-small-zh-v1.5 模型（约 100MB），请耐心等待。成功后会在 `faiss_index/` 目录生成向量索引文件。

### 6. 启动应用

```bash
streamlit run app.py
```

浏览器会自动打开 `http://localhost:8501`，即可开始提问。

## 使用指南

1. **选择模型**：在左侧边栏下拉菜单中选择 DeepSeek Chat 或 GPT-3.5 Turbo
2. **选择 Prompt 模式**：标准模式（推荐日常使用）或严格模式（仅基于文档回答）
3. **提问**：在底部输入框输入问题，如「退款流程是怎样的？」
4. **查看来源**：点击回答下方的「📚 查看参考来源」展开文档片段
5. **反馈**：点击 👍 或 👎 对回答质量进行评价
6. **继续追问**：系统保持对话上下文，可连续提问

## 技术栈

| 组件 | 技术选型 |
|------|----------|
| 编程语言 | Python 3.10+ |
| LLM 编排框架 | LangChain |
| 向量数据库 | FAISS（本地存储） |
| 嵌入模型 | BAAI/bge-small-zh-v1.5 |
| 大语言模型 | DeepSeek Chat / OpenAI GPT-3.5 Turbo |
| 前端界面 | Streamlit |

## License

MIT
