
import uuid

from document_loader import processor
from vector_store import vector_store
from rag_chain import rag_chain
from mysql_db import mysql

from loguru import logger


class KnowledgeService:
    """知识库业务协调服务。"""

    def get_kb_id(self, kb_name):
        """根据知识库名称获取 ID。"""

        if not kb_name:
            return None

        for kb_id, name in mysql.get_all_kb():
            if name == kb_name:
                return kb_id

        return None

    def upload_document(self, kb_name, file_path, filename):
        """解析文档并写入知识库。"""

        if not kb_name or not kb_name.strip():
            raise ValueError("知识库名称不能为空")

        if not file_path or not filename:
            raise ValueError("上传文件无效")

        # 1. 解析文档
        docs = processor.load_file(
            file_path,
            filename
        )

        if not docs:
            raise ValueError("文档解析失败或内容为空")

        # 2. 查询知识库，不存在则创建
        kb_id = self.get_kb_id(kb_name)

        created_kb = False

        if not kb_id:
            kb_id = str(uuid.uuid4())

            mysql.insert_kb(
                kb_id,
                kb_name
            )

            created_kb = True


        # 3. 写入 Chroma，并记录本次新增 ID
        vector_ids = vector_store.add_documents_with_ids(
            kb_id,
            docs
        )

        if not vector_ids:
            raise RuntimeError("向量入库失败")

        # 4. 保存 MySQL 文档记录
        try:
            mysql.insert_doc(
                str(uuid.uuid4()),
                kb_id,
                filename
            )

        except Exception:
            logger.exception(
                "MySQL 文档记录写入失败，回滚本次向量"
            )

            try:
                vector_store.delete_documents(
                    kb_id,
                    vector_ids
                )
            except Exception:
                logger.exception(
                    "向量回滚失败，需要人工检查数据一致性"
                )

            raise RuntimeError(
                "文档元数据保存失败，已尝试回滚向量数据"
            )

        rag_chain.inval_ret_cacha(kb_id)

        return {
            "kb_id": kb_id,
            "count": len(vector_ids),
            "filename": filename
        }


    def delete_knowledge_base(self, kb_name):
        """删除知识库及其向量集合。"""

        kb_id = self.get_kb_id(kb_name)

        if not kb_id:
            raise ValueError("知识库不存在")

        # 1. 先删除 MySQL 记录前，确保向量删除成功
        vector_deleted = vector_store.delete_kb(kb_id)

        if not vector_deleted:
            raise RuntimeError("Chroma 向量集合删除失败")

        # 2. 删除 MySQL 记录
        mysql_deleted = mysql.delete_kb(kb_id)

        if not mysql_deleted:
            raise RuntimeError(
                "Chroma 已删除，但 MySQL 删除失败，"
                "需要检查并修复数据一致性"
            )

        # 3. 清理缓存
        rag_chain.inval_ret_cache(kb_id)

        logger.info(
            f"知识库删除成功：{kb_name} ({kb_id})"
        )

        return True


knowledge_service = KnowledgeService()
