
import time

from langchain_classic.retrievers import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_core.documents import Document

from models import get_ali_model_client
from vector_store import vector_store
from chat_manager import chat_manager
from config import (
    LLM_MODEL,
    MEMORY_WINDOW,
    CACHE_TTL, RETRIEVAL_TOP_K,
)

from loguru import logger


class RAGChain:
    """医学知识库 RAG 问答链。"""

    def __init__(self):
        self.llm = get_ali_model_client(
            model=LLM_MODEL,
            temperature=0.1
        )

        self.prompt = self._get_medical_prompt()

        self.base_chain = (
            self.prompt
            | self.llm
            | StrOutputParser()
        )

        self.rag_chain = chat_manager.wrap_chain(
            self.base_chain
        )

        # {kb_id: (retriever, created_at)}
        self.retrieve_cache = {}

    def _get_medical_prompt(self):
        """构建医学安全提示词。"""

        return ChatPromptTemplate.from_messages([
            (
                "system",
                """
你是一名医学文献与药品说明书智能问答助手。

你的任务是依据提供的临床指南、药品说明书及医学文献，
回答用户提出的医学问题。

【回答规则】
1. 只能依据提供的文档上下文回答。
2. 不得编造药物剂量、适应症、禁忌症及不良反应。
3. 文档没有相关信息时，明确说明当前资料不足。
4. 涉及药物剂量时，保留数值、单位、频次、途径及适用人群。
5. 不得混淆不同药品规格和不同指南版本。
6. 多个文档存在不同意见时，分别说明来源。
7. 区分临床指南推荐意见与药品说明书内容。
8. 不得将推测内容表述为文档明确结论。

【医疗安全】
本系统仅用于医学资料检索与信息辅助，
不能代替医生诊断、处方和临床判断。

【参考文档】
{context}
"""
            ),
            MessagesPlaceholder(
                variable_name="chat_history",
                n_messages=MEMORY_WINDOW
            ),
            ("human", "{input}")
        ])

    def _get_hybrid_retriever(self, kb_id):
        """获取 Chroma + BM25 混合检索器。"""

        if not kb_id:
            raise ValueError("知识库 ID 不能为空")

        # 检查缓存是否存在且未过期
        cached = self.retrieve_cache.get(kb_id)

        if cached:
            retriever, created_at = cached

            if time.time() - created_at < CACHE_TTL:
                return retriever

            self.retrieve_cache.pop(kb_id, None)

        db = vector_store.get_db(kb_id)

        result = db.get(
            include=["documents", "metadatas"]
        )

        texts = result.get("documents") or []
        metadatas = result.get("metadatas") or []

        if not texts:
            logger.warning(f"知识库暂无文档：{kb_id}")
            return db.as_retriever(
                search_kwargs={
                    "k": RETRIEVAL_TOP_K
                }
            )

        documents = []

        for index, text in enumerate(texts):
            if not text or not text.strip():
                continue

            metadata = (
                metadatas[index]
                if index < len(metadatas)
                else {}
            )

            documents.append(
                Document(
                    page_content=text,
                    metadata=metadata or {}
                )
            )

        if not documents:
            logger.warning(f"知识库没有有效文本：{kb_id}")
            return db.as_retriever(
                search_kwargs={
                    "k": RETRIEVAL_TOP_K
                }
            )

        chroma_retriever = db.as_retriever(
            search_kwargs={
                "k": RETRIEVAL_TOP_K
            }
        )

        bm25_retriever = BM25Retriever.from_documents(
            documents
        )
        bm25_retriever.k = RETRIEVAL_TOP_K

        hybrid_retriever = EnsembleRetriever(
            retrievers=[
                chroma_retriever,
                bm25_retriever
            ],
            weights=[0.7, 0.3]
        )

        self.retrieve_cache[kb_id] = (
            hybrid_retriever,
            time.time()
        )

        logger.info(
            f"混合检索器构建成功：{kb_id}，"
            f"文档片段数：{len(documents)}"
        )

        return hybrid_retriever

    def inval_ret_cache(self, kb_id):
        """清理指定知识库的检索器缓存。"""
        if kb_id in self.retrieve_cache:
            self.retrieve_cache.pop(kb_id)

        logger.info(
            f"已清理知识库检索缓存：{kb_id}"
        )

    def retrieve_docs(self, kb_id, query):
        """执行混合检索，返回 Document 列表。"""

        if not query or not query.strip():
            raise ValueError("检索问题不能为空")

        retriever = self._get_hybrid_retriever(kb_id)

        docs = retriever.invoke(query)

        # 去除空内容
        docs = [
            doc for doc in docs
            if doc.page_content and doc.page_content.strip()
        ]

        logger.info(
            f"检索完成：知识库 {kb_id}，"
            f"命中片段数：{len(docs)}"
        )

        return docs

    def retrieve(self, kb_id, query):
        """返回检索上下文字符串。"""

        docs = self.retrieve_docs(kb_id, query)

        return "\n\n".join(
            doc.page_content for doc in docs
        )

    def _build_citations(self, docs):
        """根据真实文档 Metadata 生成引用。"""

        citations = []

        for doc in docs:
            metadata = doc.metadata or {}

            citations.append({
                "source": metadata.get(
                    "source",
                    "未知文件"
                ),
                "page": metadata.get("page"),
                "content": doc.page_content[:300]
            })

        return citations

    def chat(self, kb_id, session_id, question):
        """流式问答，不返回独立引用列表。"""
        # 1.检索相关文档
        docs = self.retrieve_docs(kb_id,question)

        if not docs:
            yield "当前知识库中未检索到相关医学资料，暂时无法依据现有文档回答。"
            return
        # 2.组装上下文
        context = "\n\n".join(
            doc.page_content for doc in docs
        )
        # 3.调用RAG Chain
        response = self.rag_chain.stream(
            {
                "input": question,
                "content": context
            },
            config={
                "configurable": {
                    "session_id": session_id
                }
            }
        )
        # 4.逐步返回生成内容
        for token in response:
            yield str(token)

    def chat_with_citations( self,kb_id,session_id,question):
        """执行医学问答，同时返回引用来源。"""
        # 1.检索文档
        docs = self.retrieve_docs(
            kb_id,
            question
        )

        if not docs:
            message = (
                "当前知识库中未检索到相关医学资料，"
                "暂时无法依据现有文档回答。"
            )

        # 2.组装上下文
        context = "\n\n".join(
            doc.page_content for doc in docs
        )
        # 3.提取引用信息
        citations = []

        for doc in docs:
            metadata=doc.metadata or []
            citations.append({
                "content":doc.page_content[:300],
                "source":metadata.get("source","未知文件"),
                "page":metadata.get("page","")
            })

        # 4.生成流式回答
        response = self.rag_chain.stream(
            {
                "input": question,
                "context": context
            },
            config={
                "configurable": {
                    "session_id": session_id
                }
            }
        )

        return response, citations

    def answer_with_docs(
        self,
        session_id,
        question,
        docs
    ):
        """
        使用指定 Document 生成答案。
        供 RAGAS 评估使用，避免重复检索。
        """

        if not docs:
            return (
                "当前没有检索到相关医学资料，"
                "无法依据现有文档回答。"
            )

        context = "\n\n".join(
            doc.page_content for doc in docs
        )

        return self.rag_chain.invoke(
            {
                "input": question,
                "context": context
            },
            config={
                "configurable": {
                    "session_id": session_id
                }
            }
        )


rag_chain = RAGChain()
