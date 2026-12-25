import os
import uuid

import gradio as gr
from loguru import logger

from document_loader import processor
from rag_chain import rag_chain
from mysql_db import mysql
from chat_manager import chat_manager
from vector_store import vector_store
from knowledge_service import knowledge_service


# ---------- 知识库操作 ----------


def upload_file(kb_name, file):
    """上传一些文档，失败时执行步长操作。"""

    if not kb_name or not kb_name.strip():
        return "请选择或输入知识库名称"

    if file is None:
        return "请选择需要上传的医学文档"

    original_filename = os.path.basename(str(file))

    kb_id=None
    doc_id=str(uuid.uuid4())
    chunk_ids=[]
    is_new_kb=False

    try:
        # 1.文件解析
        docs=processor.load_file(
            file.name,
            original_filename
        )
        if not docs:
            return "文件解析失败或内容为空"

        # 2.查询知识库
        kbs=mysql.get_all_kb()
        kb_id=next(
            (
                kid for kid,name in kbs if name==kb_name
            ),
            None
        )

        # 3.不存在则创建
        if not kb_id:
            kb_id=str(uuid.uuid4())
            kb_result=mysql.insert_kb(
                kb_id,kb_name
            )
            if not kb_result:
                raise RuntimeError("知识库创建失败")

            is_new_kb=True
        # 4.向量入库
        chunk_ids=vector_store.add_documents(
            kb_id, docs, doc_id
        )
        if not chunk_ids:
            raise RuntimeError("向量入库失败")
        # 5.保存文档元数据
        doc_result=mysql.insert_doc(doc_id,kb_id,original_filename)
        if not doc_result:
            raise RuntimeError("文档元数据保存失败")
        # 6.清理旧检索器缓存
        rag_chain.inval_ret_cache(kb_id)
        logger.info(
            f"文档上传成功：{original_filename},"
            f"知识库：{kb_name},"
            f"片段数：{len(chunk_ids)}"
        )
        return (
            f"上传成功，共{len(chunk_ids)}个片段,"
            f"知识库：{kb_name}"
        )


    except Exception as e:
        logger.exception("文档上传失败")

        #7.补偿操作：删除本次新增的向量  【跨存储系统的补偿机制】
        if kb_id and chunk_ids:
            try:
                 vector_store.delete_documents(kb_id,chunk_ids)
            except Exception:
                logger.exception("本次新增向量数据回滚失败")
        #2.若知识库是本次新建，清理整个知识库
        if kb_id and is_new_kb:
            try:
                vector_store.delete_kb(kb_id)
            except Exception:
                logger.exception("新增知识库向量集合清理失败")

            try:
                mysql.delete_kb(kb_id)
            except Exception:
                logger.exception("新增知识库数据库记录清理失败")
        #3.清理存在的旧检索器缓存
        if kb_id:
            try:
                rag_chain.inval_ret_cache(kb_id)
            except Exception:
                logger.exception("上传失败后的枷锁器缓存清理失败")
        return (
            "文件上传失败，系统已尝试滚滚本次操作。"
            "请检查后天体质确认数据状态"
        )


def delete_kb(kb_name):
    """Gradio 知识库删除回调。"""

    if not kb_name:
        return "请先选择需要删除的知识库"

    try:
        knowledge_service.delete_knowledge_base(
            kb_name
        )

        return f"知识库已删除：{kb_name}"

    except Exception as e:
        logger.exception("知识库删除失败")
        return f"删除失败：{str(e)}"



def get_kb_list():
    """获取所有知识库名称列表"""
    kbs = mysql.get_all_kb()
    logger.info(f"当前知识库列表：{kbs}")
    return [name for _, name in kbs]


# ---------- 对话逻辑 ----------
def chat_response(kb_name, message, history, session_id):
    """
    医学问答回调
    session_id:当前Gradio会话独立ID
    """
    if not session_id:
        session_id=str(uuid.uuid4())
    if not message or not message.strip():
        yield history or []
        return

    if history is None:
        history = []

    history.append({"role": "user", "content": message})
    history.append({"role": "assistant", "content": ""})
    yield history

    # 获取知识库 ID
    kb_id = None
    for k_id, name in mysql.get_all_kb():
        if name == kb_name:
            kb_id = k_id
            break

    if not kb_id:
        history[-1]["content"] = "请先选择有效知识库"
        yield history
        return

    full_answer = ""
    try:
        scoped_session_id=f"{kb_id}:{session_id}"
        # 调用带引用的方法
        resp_gen, citations = rag_chain.chat_with_citations(kb_id, scoped_session_id, message)
        # 流式输出
        for chunk in resp_gen:
            full_answer += str(chunk)
            history[-1]["content"] = full_answer
            yield history

        # 生成引用文本
        if citations:
            ref_text = "\n\n---\n**参考来源：**\n"
            for i, cit in enumerate(citations, 1):
                source = cit.get("source", "未知来源")
                content = cit.get("content", "")
                page = cit.get("page")

                page_info = (
                    f" 第{page}页"
                    if page is not None
                    else ""
                )

                ref_text += (
                    f"\n{i}. **{source}**{page_info}\n"
                    f"   > {content}\n"
                )
            # 将引用追加到答案末尾
            history[-1]["content"] = full_answer + ref_text
            yield history
        else:
            # 没有引用时，确保已输出完整答案
            yield history

    except Exception:
        logger.exception("医学问答执行失败")
        history[-1]["content"] = "当前问答服务暂时出现异常，请稍后重试"
        yield history

def delete_kb_callback(kb_name):

    if not kb_name:
        return (
            "请先选择需要删除的知识库",
            gr.update(choices=get_kb_list())
        )

    try:
        knowledge_service.delete_knowledge_base(kb_name)

        return (
            f"知识库已删除：{kb_name}",
            gr.update(
                choices=get_kb_list(),
                value=None
            )
        )

    except Exception as e:
        logger.exception("知识库删除失败")

        return (
            f"删除失败：{str(e)}",
            gr.update(
                choices=get_kb_list(),
                value=kb_name
            )
        )

def clear_chat(kb_name,session_id):
    """同时清空前端聊天记录和 Redis 历史。"""
    if not kb_name and not session_id:
        return []

    kds=mysql.get_all_kb()
    kb_id=next(
        (
            kid for kid,name in kds if name == kb_name
        ),
        None
    )
    if not kb_id:
        return []

    sched_session_id=f"{kb_id}:{session_id}"

    try:
        chat_manager.clear_history(sched_session_id)
        logger.info(f"聊天记录已清空:{sched_session_id}")
        return []

    except Exception:
        logger.exception("Redis 历史清理失败")
        raise gr.Error("Redis 历史清理失败，请稍后重试")


# ---------- Gradio 界面 ----------
with gr.Blocks(title="临床指南与药品说明书智能问答助手") as demo:

    gr.Markdown("# 临床指南与药品说明书智能问答助手")

    session_state=gr.State(value=lambda : str(uuid.uuid4()))

    with gr.Row():
        with gr.Column(scale=1):
            kb_select = gr.Dropdown(
                label="选择医学知识库",
                choices=get_kb_list(),
                interactive=True,
                allow_custom_value=True  # 允许手动输入
            )
            file_upload = gr.File(label="上传医学文档", file_types=[".pdf", ".txt", ".docx"],type="filepath")
            upload_btn = gr.Button("上传医学文档")
            delete_btn = gr.Button("删除知识库", variant="stop")
            refresh_btn = gr.Button("刷新知识库列表")
            result_msg = gr.Textbox(label="操作结果", interactive=False, lines=3)

        with gr.Column(scale=3):
            chatbot = gr.Chatbot(height=600,type="messages")
            msg = gr.Textbox(label="医学问题咨询", placeholder="例如：该药品的适应症、用法用量及禁忌症有哪些？")
            clear_btn = gr.Button("清空对话")

    # 事件绑定
    upload_btn.click(
        upload_file,
        inputs=[kb_select, file_upload],
        outputs=result_msg
    ).then(
        lambda: gr.update(choices=get_kb_list()),
        outputs=kb_select
    )

    delete_btn.click(
        delete_kb_callback,
        inputs=kb_select,
        outputs=[result_msg,kb_select]
    )

    refresh_btn.click(
        lambda: gr.update(choices=get_kb_list()),
        outputs=kb_select
    )

    msg.submit(
        chat_response,
        inputs=[kb_select, msg, chatbot,session_state],
        outputs=chatbot
    ).then(
        lambda: "", None, msg
    )

    clear_btn.click(
        clear_chat,
        inputs=[kb_select,session_state],
        outputs=[chatbot],
        queue=False
    )

    # 页面加载时自动刷新知识库列表
    demo.load(
        lambda: gr.update(choices=get_kb_list()),
        outputs=kb_select
    )

if __name__ == "__main__":
    demo.queue()
    demo.launch(server_name="127.0.0.1", server_port=7861,share=False)