# 临床指南与药品说明书智能问答系统

基于 RAG（检索增强生成）的医学文档问答系统，支持医学文档解析、知识库管理、混合检索及带来源引用的智能问答，辅助检索临床指南和药品说明书中的关键信息。

## 技术栈

- **开发框架：** Python、Gradio、LangChain
- **大语言模型：** 阿里云 DashScope Qwen
- **向量数据库：** Chroma
- **检索策略：** BM25 + 向量混合检索
- **数据存储：** MySQL、Redis
- **文档处理：** PyMuPDF、Unstructured
- **效果评估：** RAGAS

## 核心功能

- **文档处理：** 支持 PDF、TXT、DOCX 解析、文本清洗与切片。
- **知识库管理：** 支持知识库创建、文档上传及向量数据管理。
- **混合检索：** 结合 BM25 关键词检索与 Chroma 语义检索。
- **智能问答：** 基于检索上下文调用 Qwen 模型，支持流式回答。
- **来源溯源：** 返回文档名称、页码及相关文本片段。
- **对话管理：** 使用 Redis 保存多轮对话历史。
- **效果评估：** 使用 RAGAS 评估检索质量与回答可靠性。

## 本地运行

**1. 创建虚拟环境**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**2. 安装依赖**

```powershell
python -m pip install -r requirements.txt
```

**3. 配置环境变量**

复制 `.env.example` 为 `.env`，填写 DashScope API Key、MySQL 等配置信息，并提前启动 MySQL 和 Redis 服务。

**4. 启动项目**

```powershell
python app.py
```

访问：`http://127.0.0.1:7861`

## RAG 效果评估

使用 RAGAS 评估以下指标：

| 指标 | 评估内容 |
|---|---|
| Context Precision | 检索结果相关性 |
| Context Recall | 检索内容覆盖度 |
| Faithfulness | 回答忠实度 |
| Answer Relevancy | 回答相关性 |

## 医学安全说明

系统回答以知识库原始医学资料为依据，对资料不足的内容应明确提示。涉及药物剂量、禁忌证及特殊人群用药时，应核对官方说明书并由专业人员判断。

**免责声明：** 本项目仅用于技术学习与医学文档信息检索，不提供医疗诊断、处方或治疗建议。