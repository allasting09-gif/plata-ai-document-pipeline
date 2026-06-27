import os
from dotenv import load_dotenv

# Загружаем переменные из скрытого файла .env
load_dotenv()

class Config:
    """Класс настроек проекта для Plata AI Pipeline"""
    
    # Ключи для коммерческих моделей (OpenAI / Anthropic)
    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
    CLAUDE_API_KEY = os.getenv("CLAUDE_API_KEY", "")
    
    # Ключ для бесплатного доступа к Llama 3 / Mistral через Groq API
    GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
    
    # Настройки векторной базы данных
    VECTOR_DB_DIR = "./chroma_db"
    
    # Настройки сервера FastAPI
    HOST = "0.0.0.0"
    PORT = 8000

# Инициализируем объект конфига, который будем импортировать в другие файлы
config = Config()

