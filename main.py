import os
import shutil
from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel
from config import config
from llm_selector import get_llm
from ocr_engine import ocr_engine
from rag_pipeline import rag_pipeline

app = FastAPI(
    title="Plata AI Document Pipeline",
    description="Production-ready RAG & OCR API для обработки деловых документов",
    version="1.0.0"
)

TEMP_DIR = "./temp_docs"
os.makedirs(TEMP_DIR, exist_ok=True)

class AskRequest(BaseModel):
    question: str

@app.get("/")
async def root():
    return {"status": "online", "message": "AI Document Pipeline готов к работе"}

@app.post("/ask-ai")
async def ask_ai(request: AskRequest):
    """
    Эндпоинт умного ИИ-помощника (RAG).
    Ищет релевантный контекст в сохраненных документах и отвечает на основе базы знаний.
    """
    try:
        # 1. Вытаскиваем из векторной базы ChromaDB куски текста, похожие на вопрос
        context = rag_pipeline.get_relevant_context(request.question, k=3)
        
        # 2. Формируем системный промпт для ИИ по канонам Prompt Engineering
        system_prompt = (
            "Ты — профессиональный ИИ-ассистент в банке Plata.\n"
            "Отвечай на вопрос пользователя строго опираясь на предоставленный контекст из документов.\n"
            "Если в контексте нет ответа, так и скажи, не придумывай факты.\n\n"
            f"КОНТЕКСТ ИЗ ДОКУМЕНТОВ:\n{context}\n\n"
            f"ВОПРОС ПОЛЬЗОВАТЕЛЯ: {request.question}\n"
            "ОТВЕТ:"
        )
        
        # 3. Запрашиваем модель Llama 3
        llm = get_llm(model_type="open-source")
        response = llm.invoke(system_prompt)
        
        return {
            "question": request.question,
            "context_found": context if context else "Документы не найдены, ответ по общей базе знаний",
            "ai_response": response.content,
            "model_used": "llama3-8b-8192"
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/upload-doc")
async def upload_document(file: UploadFile = File(...)):
    """
    Эндпоинт загрузки: принимает файл, делает OCR -> сохраняет в векторную базу ChromaDB.
    """
    _, ext = os.path.splitext(file.filename)
    if ext.lower() not in ['.png', '.jpg', '.jpeg']:
        raise HTTPException(status_code=400, detail="Разрешены только изображения (PNG, JPG).")
    
    safe_filename = f"temp_ocr_input{ext.lower()}"
    file_path = os.path.join(TEMP_DIR, safe_filename)
    
    try:
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        
        # Шаг 1: Извлекаем текст через OCR
        recognized_text = ocr_engine.extract_text_from_image(file_path)
        
        # Шаг 2: Отправляем текст в векторную базу данных ChromaDB
        db_status = rag_pipeline.add_text_to_vector_db(recognized_text, file.filename)
        
        if os.path.exists(file_path):
            os.remove(file_path)
            
        return {
            "filename": file.filename,
            "status": "Успешно обработано и добавлено в базу знаний",
            "db_info": db_status,
            "preview_text": recognized_text[:100] + "..."  # Показываем первые 100 символов для проверки
        }
        
    except Exception as e:
        if os.path.exists(file_path):
            os.remove(file_path)
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host=config.HOST, port=config.PORT, reload=True)
