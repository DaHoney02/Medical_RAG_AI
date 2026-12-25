
import chromadb
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import DashScopeEmbeddings
from config import *
from loguru import logger
import uuid


class OptimizedChroma:
    """医学文档向量存储管理"""

    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)

            # 初始化持久化客户端
            cls._instance.client = chromadb.PersistentClient(
                path=CHROMA_PERSIST_DIR
            )

            # 初始化 Embedding 模型
            cls._instance.embedding = DashScopeEmbeddings(
                dashscope_api_key=DASHSCOPE_API_KEY,
                model=EMBEDDING_MODEL
            )

        return cls._instance

    def get_db(self, kb_id):
        """获取指定知识库的向量集合"""

        if not kb_id:
            raise ValueError("知识库 ID 不能为空")

        db = Chroma(
            client=self.client,
            collection_name=kb_id,
            embedding_function=self.embedding,
        )

        return db

    def add_documents(self, kb_id, docs,doc_id=None):
        """批量添加文档切片并自动向量化,返回本次的向量id"""

        if not docs:
            logger.warning("没有可入库的文档片段")
            return 0

        db = self.get_db(kb_id)
        # 每个原始文件对应一个doc_id
        doc_id=doc_id or str(uuid.uuid4())

        # 为每个Chunk生成独立ID
        chunk_ids=[str(uuid.uuid4()) for _ in docs]

        # 写入文档来源标识，便于后续追踪和删除
        for doc in docs:
            doc.metadata["document_id"]=doc_id

        try:
            db.add_documents(documents=docs,ids=chunk_ids)

            logger.info(
                f"医学文档入库成功：知识库{kb_id}，"
                f"文档：{doc_id}，共 {len(chunk_ids)} 个片段"
            )

            return chunk_ids

        except Exception:
            logger.exception(
                f"医学文档向量化失败，知识库：{kb_id}"
            )
            raise

    def collection_exists(self,kb_id):
        """检查Chroma Collection 是否存在"""
        try:
            self.client.get_collection(kb_id)
            return True
        except Exception:
            return  False

    def delete_kb(self, kb_id,document_ids):
        """删除指定知识库的向量集合"""

        if not kb_id or not document_ids:
            raise False

        try:
            db=self.get_db(kb_id)
            db.delete(ids=document_ids)

            logger.info(
                f"删除医学知识库{len(document_ids)}向量集合成功：{kb_id}"
            )
            return True

        except Exception:
            logger.exception(
                f"删除医学知识库向量集合失败：{kb_id}"
            )
            return False


    def add_documents_with_ids(self, kb_id, docs):
        """添加文档并返回本次新增的向量 ID。"""

        if not docs:
            return []

        db = self.get_db(kb_id)

        try:
            ids = db.add_documents(docs)

            logger.info(
                f"新增向量成功：知识库 {kb_id}，"
                f"片段数：{len(ids)}"
            )

            return ids

        except Exception:
            logger.exception("新增向量失败")
            raise

    def delete_documents(self, kb_id, ids):
        """按指定 ID 删除本次新增的向量。"""

        if not ids:
            return

        db = self.get_db(kb_id)
        db.delete(ids=ids)

        logger.info(
            f"已回滚向量：知识库 {kb_id}，"
            f"数量：{len(ids)}"
        )

# 全局共享实例
vector_store = OptimizedChroma()
