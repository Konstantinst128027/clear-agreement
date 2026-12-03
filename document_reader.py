import io  # превращает байты в путь в памяти
import re

import fitz
import numpy as np
import pdfplumber
from PIL import Image

# # создать реадер в main
# reader = eo.Reader(['ru', 'en'])

# убирает дефисы при переносе слов
def fix_hyphenation(text):
    # Паттерн: (буква) + дефис + перенос строки + (строчная буква)
    pattern = r'([а-яА-Яa-zA-Z])-[ \t]*\n[ \t]*([а-яa-z])'

    # Заменяем на первую букву + вторую букву (дефис и пробелы удаляются)
    cleaned_text = re.sub(pattern, r'\1\2', text)

    return cleaned_text

# из фото в текст
def extract_text_from_image(bytes, reader):
    img = Image.open(io.BytesIO(bytes))  # PIL нормально работает с кириллицей, если русское название файла, то без этого корректно не работает
    result = reader.readtext(np.array(img), detail=1) # detail = 0 значит, что вернется список строк, detail = 1 - выдает массив из в каких пикселях, текст, уверенность в предсказании
    # Оставляем только те фрагменты, где уверенность > 0.5
    filtered = [item for item in result if item[2] > 0.5]
    # Теперь извлекаем только текст
    text_list = [item[1] for item in filtered]
    text = "\n".join(text_list)
    # убираем переносы слов
    clean_text = fix_hyphenation(text)
    # склеиваем текст через пробел
    final_text = clean_text.replace('\n', ' ')

    return final_text


# из пдф в текст
def extract_text_from_pdf(bytes, reader, dpi = 300):

    text = ""

    with pdfplumber.open(io.BytesIO(bytes)) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"

    # если текста нет, то конвертируем в фото и с фото считываем текст
    if len(text.strip()) < 50:
        print("PDF похож на сканированный. Запускаем OCR...")
        doc = fitz.open(stream=bytes, filetype="pdf")
        for page in doc:
            pix = page.get_pixmap(dpi=dpi)
            img_data = pix.tobytes("png")
            img = Image.open(io.BytesIO(img_data)) # io.BytesIO - чтобы выглядело как путь к файлу, потому что img_data - это сырые байты, а ожидается путь к файлу
            # текст с картинки
            # detail =0 значит, что вернется список строк
            result = reader.readtext(np.array(img), detail=1)
            # Оставляем только те фрагменты, где уверенность > 0.5
            filtered = [item for item in result if item[2] > 0.5]
            # Теперь извлекаем только текст
            page_text_list = [item[1] for item in filtered]
            page_text = "\n".join(page_text_list)
            # убираем переносы слов
            page_clean_text = fix_hyphenation(page_text)
            # склеиваем текст через пробел
            page_final_text = page_clean_text.replace('\n', ' ')
            text += page_final_text.strip() + "\n\n"

        doc.close()

    return text.strip()
