
from langchain_core.runnables.history import (
    RunnableWithMessageHistory
)
from langchain_community.chat_message_histories import (
    RedisChatMessageHistory
)

from config import REDIS_URL
from loguru import logger


class ChatManager:
    """Redis 多轮对话历史管理。"""

    def __init__(self):
        self.ttl = 86400 * 7

    def get_history(self, session_id: str):
        """根据 Session ID 获取独立的 Redis 历史。"""

        if not session_id:
            raise ValueError("Session ID 不能为空")

        return RedisChatMessageHistory(
            session_id=session_id,
            url=REDIS_URL,
            ttl=self.ttl
        )

    def wrap_chain(self, chain):
        """为 LCEL 链增加 Redis 对话历史能力。"""

        return RunnableWithMessageHistory(
            chain,
            self.get_history,
            input_messages_key="input",
            history_messages_key="chat_history",
        )

    def clear_history(self, session_id: str):
        """清除指定会话的 Redis 历史。"""

        if not session_id:
            raise ValueError("Session ID 不能为空")

        history = self.get_history(session_id)
        history.clear()

        logger.info(
            f"已清除 Redis 会话历史：{session_id}"
        )


chat_manager = ChatManager()
