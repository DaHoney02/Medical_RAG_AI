
import os
import re

import fitz
from loguru import logger

from langchain_core.documents import Document
from langchain_community.document_loaders import UnstructuredFileLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import CHUNK_SIZE, CHUNK_OVERLAP


# 单个上传文件最大限制：50 MB
MAX_FILE_SIZE = 50 * 1024 * 1024

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".docx"}


class DocumentProcessor:
    """医学文档解析、清洗与分块。"""

    def __init__(self):
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
            separators=["\n\n", "\n", " ", ""],
        )

    @staticmethod
    def _clean_text(text: str) -> str:
        """清理明显的格式噪声，不修改医学术语和数值。"""
        if not text:
            return ""

        text = text.replace("\r\n", "\n").replace("\r", "\n")
        text = text.replace("\x00", "")

        # 清理行首、行尾空白
        lines = [line.strip() for line in text.split("\n")]

        # 连续空行最多保留一行
        cleaned = []
        for line in lines:
            if line:
                cleaned.append(line)
            elif cleaned and cleaned[-1] != "":
                cleaned.append("")

        return "\n".join(cleaned).strip()

    def load_file(self, file_path, original_filename=None):
        """
        加载医学文档并切分。

        支持 PDF、TXT、DOCX。
        返回 LangChain Document 列表。
        """

        if not file_path or not os.path.isfile(file_path):
            raise FileNotFoundError("上传文件不存在或无法访问")

        filename = (
            os.path.basename(original_filename)
            if original_filename
            else os.path.basename(file_path)
        )

        suffix = os.path.splitext(filename)[1].lower()

        if suffix not in SUPPORTED_EXTENSIONS:
            raise ValueError(f"不支持的文件类型：{suffix}")

        file_size = os.path.getsize(file_path)

        if file_size <= 0:
            raise ValueError("上传文件为空")

        if file_size > MAX_FILE_SIZE:
            raise ValueError("文件超过 50 MB，请压缩后重新上传")

        try:
            if suffix == ".pdf":
                docs = self._load_pdf(file_path, filename)

            else:
                loader = UnstructuredFileLoader(file_path)
                docs = loader.load()

                for doc in docs:
                    doc.page_content = self._clean_text(
                        doc.page_content
                    )
                    doc.metadata.update({
                        "source": filename,
                        "file_type": suffix.lstrip("."),
                        "type": "medical_document",
                    })

            # 过滤空文档
            docs = [
                doc for doc in docs
                if doc.page_content and doc.page_content.strip()
            ]

            if not docs:
                raise ValueError("文档没有提取到有效文本")

            chunks = self.text_splitter.split_documents(docs)

            if not chunks:
                raise ValueError("文档切分后没有生成有效内容")

            total = len(chunks)

            for index, chunk in enumerate(chunks):
                chunk.metadata.update({
                    "chunk_index": index,
                    "chunk_count": total,
                    "source": filename,
                })

            logger.info(
                f"文档解析成功：{filename}，"
                f"原始文档段数：{len(docs)}，"
                f"Chunk 数量：{total}"
            )

            return chunks

        except Exception:
            logger.exception(f"医学文档解析失败：{filename}")
            raise

    def _load_pdf(self, file_path, original_filename):
        """按页解析 PDF，保留页码和来源信息。"""

        docs = []

        try:
            with fitz.open(file_path) as pdf:

                if pdf.page_count == 0:
                    raise ValueError("PDF 不包含有效页面")

                for page_num, page in enumerate(pdf, start=1):

                    # sort=True 尽量按照页面阅读顺序提取文本
                    text = page.get_text("text", sort=True)

                    # 尝试提取表格
                    try:
                        tables = page.find_tables()

                        for table in tables:
                            df = table.to_pandas()

                            if not df.empty:
                                text += (
                                    "\n\n表格数据：\n"
                                    + df.to_string(index=False)
                                )

                    except Exception as exc:
                        logger.warning(
                            f"PDF 第 {page_num} 页表格提取失败：{exc}"
                        )

                    text = self._clean_text(text)

                    if not text:
                        logger.warning(
                            f"PDF 第 {page_num} 页没有提取到文本"
                        )
                        continue

                    docs.append(
                        Document(
                            page_content=text,
                            metadata={
                                "source": original_filename,
                                "page": page_num,
                                "file_type": "pdf",
                                "type": "medical_pdf",
                            },
                        )
                    )

        except Exception as exc:
            if isinstance(exc, ValueError):
                raise

            raise ValueError(
                f"PDF 文件无法正常解析：{exc}"
            ) from exc

        if not docs:
            raise ValueError(
                "PDF 未提取到有效文本，可能是扫描版文件，"
                "当前版本暂不支持 OCR 识别"
            )

        return docs


processor = DocumentProcessor()
