import os
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from config import config

class RAGPipeline:
    def __init__(self):
        """
        Инициализируем RAG пайплайн.
        Используем бесплатную локальную модель эмбеддингов от HuggingFace.
        Она превращает текст в векторы прямо на твоем компьютере.
        """
        self.embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
        
        # Настраиваем разбивщик текста на куски (чанки)
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,       # Размер каждого куска — 500 символов
            chunk_overlap=50      # Нахлест кусков друг на друга, чтобы не терялся контекст
        )
        
        # Инициализируем базу данных ChromaDB в папке, указанной в конфиге
        self.db_dir = config.VECTOR_DB_DIR

    def _get_db(self) -> Chroma:
        """Внутренний метод для подключения к базе данных"""
        return Chroma(persist_directory=self.db_dir, embedding_function=self.embeddings)

    def add_text_to_vector_db(self, text: str, filename: str):
        """
        Метод берет большой текст из OCR, режет его на чанки
        и сохраняет в векторную базу данных ChromaDB.
        """
        # Бьем текст на куски
        chunks = self.text_splitter.split_text(text)
        
        # Добавляем метаданные, чтобы ИИ знал, из какого именно файла этот кусок
        metadatas = [{"source": filename} for _ in chunks]
        
        # Подключаемся к БД и сохраняем куски текста
        db = self._get_db()
        db.add_texts(texts=chunks, metadatas=metadatas)
        return f"Текст успешно разбит на {len(chunks)} кусков и сохранен в ChromaDB."

    def get_relevant_context(self, question: str, k: int = 3) -> str:
        """
        Метод берет вопрос пользователя, ищет в базе ChromaDB 
        'k' самых похожих кусков текста и собирает их в единый контекст для ИИ.
        """
        db = self._get_db()
        
        # Делаем сходственный поиск в базе данных
        docs = db.similarity_search(question, k=k)
        
        # Собираем найденные куски текста в одну строку
        context = "\n---\n".join([doc.page_content for doc in docs])
        return context

# Создаем объект пайплайна для импорта в сервер
rag_pipeline = RAGPipeline()
