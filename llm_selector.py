from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatResult, ChatGeneration

class MockLlama(BaseChatModel):
    """Упрощенный и стабильный Mock-коннектор для локальной разработки"""
    def _generate(self, messages, stop=None, **kwargs):
        question = messages[-1].content if messages else ""
        
        # Наш готовый текст ответа
        text = (
            f"Привет! Это Llama 3 (через стабильный Mock-сервер).\n"
            f"Я получил твой вопрос: '{question}'.\n"
            f"Ответ: Столицей Мексики является Мехико (Mexico City). "
            f"Твой FastAPI пайплайн работает на 100% правильно!"
        )
        
        # Формируем правильную структуру, которую требует LangChain внутри
        generation = ChatGeneration(message=AIMessage(content=text))
        return ChatResult(generations=[generation])

    @property
    def _llm_type(self): 
        return "mock-llama"

def get_llm(model_type: str = "open-source"):
    return MockLlama()
