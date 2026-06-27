import os
import easyocr
from PIL import Image

class OCREngine:
    def __init__(self):
        """
        Инициализируем ридер EasyOCR.
        Указываем языки: 'en' (английский) и 'ru' (русский).
        gpu=False гарантирует, что код запустится без ошибок даже на старом ПК без видеокарты Nvidia.
        """
        self.reader = easyocr.Reader(['en', 'ru'], gpu=False)

    def extract_text_from_image(self, image_path: str) -> str:
        """
        Метод принимает путь к картинке, распознает символы
        и собирает их в единый структурированный текст.
        """
        if not os.path.exists(image_path):
            return f"Ошибка: Файл {image_path} не найден."

        try:
            # Запускаем распознавание текста на картинке
            result = self.reader.readtext(image_path, detail=0)
            
            # Соединяем найденные строки через пробел
            extracted_text = " ".join(result)
            return extracted_text if extracted_text.strip() else "Текст на изображении не обнаружен."
            
        except Exception as e:
            return f"Ошибка при распознавании OCR: {str(e)}"

# Создаем объект движка для импорта в основной сервер
ocr_engine = OCREngine()
