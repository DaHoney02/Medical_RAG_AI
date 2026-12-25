
import os
import uuid

import pandas as pd

from datasets import Dataset
from ragas import evaluate

from ragas.metrics import (
    answer_relevancy,
    faithfulness,
    context_recall,
    context_precision,
)

from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper

from langchain_openai import ChatOpenAI
from langchain_community.embeddings import DashScopeEmbeddings

from rag_chain import rag_chain
from mysql_db import mysql
from config import (
    DASHSCOPE_API_KEY,
    LLM_MODEL,
    EMBEDDING_MODEL,
)


# =========================
# 评估配置
# =========================

KB_NAME = "临床指南与药品说明书"

OUTPUT_FILE = "ragas_eval_result.csv"


# =========================
# 评估问题与标准答案
# =========================

# 注意：
# 以下 ground_truth 需要根据实际上传的医学文档填写。
# 不要使用概括性占位描述作为正式评估标准答案。

evaluation_data = [
    {
        "question": "该药品说明书规定的适应症有哪些？",
        "ground_truth": "请根据实际药品说明书填写准确的适应症内容。"
    },
    {
        "question": "该药品的推荐用量是什么？包括单次剂量、给药频次和给药途径。",
        "ground_truth": "请根据实际药品说明书填写剂量、频次、途径和适用人群。"
    },
    {
        "question": "该药品有哪些禁忌症？哪些人群应当慎用？",
        "ground_truth": "请根据实际药品说明书填写禁忌症和慎用人群。"
    },
    {
        "question": "该药品可能引起哪些不良反应？",
        "ground_truth": "请根据实际药品说明书填写不良反应内容。"
    },
    {
        "question": "根据临床指南，对于该疾病的治疗有哪些推荐意见？",
        "ground_truth": "请根据实际临床指南填写治疗推荐意见及适用条件。"
    }
]


def get_kb_id_by_name(kb_name):
    """根据名称获取知识库 ID。"""

    for kb_id, name in mysql.get_all_kb():
        if name == kb_name:
            return kb_id

    raise ValueError(
        f"知识库不存在：{kb_name}"
    )


def generate_answers_and_contexts(kb_id,questions):
    """检索文档并生成评估所需的答案和上下文。"""

    answers = []
    contexts = []

    for question in questions:

        # 1. 检索文档
        docs = rag_chain.retrieve_docs(
            kb_id,
            question
        )

        if not docs:
            raise ValueError(
                f"问题未检索到相关文档：{question}"
            )

        # 2. 保存检索上下文
        context_list = [
            doc.page_content
            for doc in docs
        ]
        contexts.append(context_list)

        # 3. 使用同一批文档生成答案
        session_id = str(uuid.uuid4())
        answer=rag_chain.answer_with_docs(session_id, question, docs)
        answers.append(answer)

    return answers,contexts


def main():
    """执行 RAGAS 离线评估。"""

    kb_id = get_kb_id_by_name(KB_NAME)

    print(f"当前评估知识库：{KB_NAME}")
    print("正在生成问答结果和检索上下文...")

    data = generate_answers_and_contexts(kb_id)


    dataset = Dataset.from_dict(data)

    # 评估模型
    llm = ChatOpenAI(
        api_key=DASHSCOPE_API_KEY,
        base_url=(
            "https://dashscope.aliyuncs.com/"
            "compatible-mode/v1"
        ),
        model=LLM_MODEL,
        temperature=0.1
    )

    embeddings = DashScopeEmbeddings(
        dashscope_api_key=DASHSCOPE_API_KEY,
        model=EMBEDDING_MODEL
    )

    llm_wrapper = LangchainLLMWrapper(llm)

    embeddings_wrapper = LangchainEmbeddingsWrapper(
        embeddings
    )

    print("开始 RAGAS 评估...")

    result = evaluate(
        dataset=dataset,
        llm=llm_wrapper,
        embeddings=embeddings_wrapper,
        metrics=[
            context_precision,
            context_recall,
            faithfulness,
            answer_relevancy,
        ],
        raise_exceptions=False
    )

    df = result.to_pandas()

    print("\n评估结果：")
    print(df)

    df.to_csv(
        OUTPUT_FILE,
        index=False,
        encoding="utf-8-sig"
    )

    print(f"\n评估完成，结果已保存：{OUTPUT_FILE}")


if __name__ == "__main__":
    main()
