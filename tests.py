
import uuid

from mysql_db import mysql
from vector_store import vector_store
from rag_chain import rag_chain


def test_mysql_connection():
    """测试 MySQL 连接。"""

    result = mysql.get_all_kb()

    assert result is not None

    print("MySQL 连接正常")
    print("知识库列表：", result)


def test_vector_store(kb_id):
    """测试 Chroma 向量集合。"""

    db = vector_store.get_db(kb_id)

    result = db.get(
        include=["documents", "metadatas"]
    )

    print(
        "向量库文档数量：",
        len(result.get("documents") or [])
    )


def test_retrieval(kb_id):
    """测试混合检索。"""

    question = "该药品的适应症有哪些？"

    docs = rag_chain.retrieve_docs(
        kb_id,
        question
    )

    print("检索片段数量：", len(docs))

    for index, doc in enumerate(docs, 1):
        print(f"\n片段 {index}")
        print(doc.page_content[:200])
        print(doc.metadata)

    assert docs, "没有检索到相关文档"


def test_rag_answer(kb_id):
    """测试 RAG 问答。"""

    question = "该药品的适应症有哪些？"

    session_id = str(uuid.uuid4())

    response, citations = rag_chain.chat_with_citations(
        kb_id,
        session_id,
        question
    )

    answer = "".join(
        str(token) for token in response
    )

    print("\n模型回答：")
    print(answer)

    print("\n引用来源：")
    print(citations)

    assert answer, "模型没有返回答案"


if __name__ == "__main__":

    test_mysql_connection()

    kbs = mysql.get_all_kb()

    if not kbs:
        raise RuntimeError("请先创建并上传医学知识库")

    kb_id = kbs[0][0]

    test_vector_store(kb_id)
    test_retrieval(kb_id)
    test_rag_answer(kb_id)

    print("\n基础测试完成")
