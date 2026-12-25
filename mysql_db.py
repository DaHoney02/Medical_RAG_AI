import mysql.connector  #MYSQL官方python连接驱动
from config import *  #读取MYSQL账号、库名等配置
from mysql.connector.pooling import MySQLConnectionPool


"""
1.本地需要有MYSQL---二维表---字段 类型
2.连接数据库---函数/模块(实现数据库的增删改查)
"""

from contextlib import contextmanager

from config import (
    MYSQL_HOST,
    MYSQL_PORT,
    MYSQL_USER,
    MYSQL_PASSWORD,
    MYSQL_DB,
)

from loguru import logger

class MySQLDB:

    def __init__(self):
        # 初始化数据库连接池
        self.pool = MySQLConnectionPool(
            pool_name="medical_pool",
            pool_size=5,
            host=MYSQL_HOST,
            port=MYSQL_PORT,
            user=MYSQL_USER,
            password=MYSQL_PASSWORD,
            database=MYSQL_DB,
            autocommit=False,
        )

        self.create_tables()

    @contextmanager
    def get_cursor(self):
        """
        获取独立数据库连接和 Cursor。
        操作成功提交，异常时回滚。
        """
        conn = self.pool.get_connection()
        cursor = conn.cursor()

        try:
            yield conn, cursor
            conn.commit()

        except Exception:
            conn.rollback()
            logger.exception("MySQL 数据库操作失败")
            raise

        finally:
            cursor.close()
            conn.close()

    def create_tables(self):
        """初始化数据库表结构。"""

        with self.get_cursor() as (_, cursor):

            cursor.execute("""
                CREATE TABLE IF NOT EXISTS knowledge_base (
                    id VARCHAR(64) PRIMARY KEY,
                    name VARCHAR(255) NOT NULL UNIQUE,
                    create_time DATETIME NOT NULL
                )
            """)

            cursor.execute("""
                CREATE TABLE IF NOT EXISTS documents (
                    id VARCHAR(64) PRIMARY KEY,
                    kb_id VARCHAR(64) NOT NULL,
                    filename VARCHAR(255) NOT NULL,
                    upload_time DATETIME NOT NULL,
                    INDEX idx_documents_kb_id (kb_id),
                    CONSTRAINT fk_documents_kb
                    FOREIGN KEY (kb_id)
                    REFERENCES knowledge_base(id)
                    ON DELETE CASCADE
                )
            """)

            cursor.execute("""
                CREATE TABLE IF NOT EXISTS chat_history (
                    id VARCHAR(64) PRIMARY KEY,
                    session_id VARCHAR(64) NOT NULL,
                    content TEXT,
                    role VARCHAR(20),
                    create_time DATETIME
                )
            """)

    def insert_kb(self, kb_id, name):
        """创建知识库。"""

        with self.get_cursor() as (_, cursor):

            cursor.execute("""
                INSERT INTO knowledge_base
                (id, name, create_time)
                VALUES (%s, %s, NOW())
            """, (kb_id, name))

    def insert_doc(self, doc_id, kb_id, filename):
        """保存文档元数据。"""

        with self.get_cursor() as (_, cursor):

            cursor.execute("""
                INSERT INTO documents
                (id, kb_id, filename, upload_time)
                VALUES (%s, %s, %s, NOW())
            """, (doc_id, kb_id, filename))

    def get_all_kb(self):
        """查询全部知识库。"""

        with self.get_cursor() as (_, cursor):

            cursor.execute("""
                SELECT id, name
                FROM knowledge_base
                ORDER BY create_time DESC
            """)

            return cursor.fetchall()

    def delete_kb(self, kb_id):
        """删除 MySQL 中的知识库记录。"""

        try:
            with self.get_cursor() as (_, cursor):

                cursor.execute(
                    "DELETE FROM knowledge_base WHERE id = %s",
                    (kb_id,)
                )

                return cursor.rowcount > 0

        except Exception:
            logger.exception(
                f"MySQL 删除知识库失败：{kb_id}"
            )
            return False

    def get_documents_by_kb(self, kb_id):
        """查询指定知识库下的文档记录。"""

        with self.get_cursor() as (_, cursor):
            cursor.execute(
                """
                SELECT id, filename, upload_time
                FROM documents
                WHERE kb_id = %s
                ORDER BY upload_time DESC
                """,
                (kb_id,)
            )

            return cursor.fetchall()

    def delete_document(self, doc_id):
        """删除指定文档的 MySQL 元数据。"""

        try:
            with self.get_cursor() as (_, cursor):
                cursor.execute(
                    "DELETE FROM documents WHERE id = %s",
                    (doc_id,)
                )

                return cursor.rowcount > 0

        except Exception:
            logger.exception(
                f"删除文档记录失败：{doc_id}"
            )
            return False

mysql = MySQLDB()
