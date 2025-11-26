"""简单的 LLM 客户端包装器，用于反馈分析"""
import logging
from typing import Optional, Dict, Any
from semantic_kernel.connectors.ai.ollama import OllamaChatCompletion
from semantic_kernel.contents import ChatHistory
from semantic_kernel import Kernel


class SimpleLLMClient:
    """用于生成建议的简单 LLM 客户端"""

    def __init__(self, config: Optional[Any] = None, logger: Optional[logging.Logger] = None):
        """
        初始化 SimpleLLMClient

        Args:
            config: 包含 ollama 设置的配置对象
            logger: 日志记录器实例
        """
        self.logger = logger or logging.getLogger(__name__)

        # 获取配置
        if config:
            self.ai_model_id = config.get('ollama.model', 'qwen3-coder:30b')
            self.host = config.get('ollama.host', 'http://114.212.84.40:57562')
        else:
            self.ai_model_id = 'qwen3-coder:30b'
            self.host = 'http://114.212.84.40:57562'

        # 初始化 Semantic Kernel
        self.kernel = Kernel()
        self.service = OllamaChatCompletion(
            ai_model_id=self.ai_model_id,
            host=self.host
        )
        self.kernel.add_service(self.service)

        self.logger.info(f"LLM 客户端已初始化，使用模型: {self.ai_model_id}")

    async def generate_async(self, prompt: str, max_tokens: int = 500) -> str:
        """
        异步生成文本响应

        Args:
            prompt: 输入提示
            max_tokens: 生成的最大 token 数

        Returns:
            生成的文本
        """
        try:
            chat_history = ChatHistory()
            chat_history.add_user_message(prompt)

            # 从 LLM 获取响应
            response = await self.service.get_chat_message_content(
                chat_history=chat_history,
                settings=self.service.get_prompt_execution_settings_class()(
                    max_tokens=max_tokens,
                    temperature=0.7
                )
            )

            return str(response)
        except Exception as e:
            self.logger.error(f"生成 LLM 响应时出错: {e}")
            raise

    def generate(self, prompt: str, max_tokens: int = 500) -> str:
        """
        同步生成文本响应（异步方法的包装器）

        Args:
            prompt: 输入提示
            max_tokens: 生成的最大 token 数

        Returns:
            生成的文本
        """
        import asyncio
        try:
            # 尝试使用现有事件循环
            loop = asyncio.get_event_loop()
            if loop.is_running():
                # 如果循环正在运行，创建新任务
                import nest_asyncio
                nest_asyncio.apply()
                return loop.run_until_complete(self.generate_async(prompt, max_tokens))
            else:
                return loop.run_until_complete(self.generate_async(prompt, max_tokens))
        except RuntimeError:
            # 不存在事件循环，创建新的
            return asyncio.run(self.generate_async(prompt, max_tokens))
