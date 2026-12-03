import json
import re

import requests  # библиотека для скачивания страницы
from bs4 import BeautifulSoup  # библиотека для работы с объектом html


# Парсим статьи ГК РФ
def parse_gkrf(url):
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36",
        "Accept-Encoding": "identity"
    }
    response = requests.get(url, headers=headers) # скачивает страницу
    response.raise_for_status() # проверяет, что запрос был успешным

    # Сайт может быть в windows-1251, поэтому попробуем разные кодировки
    if response.encoding == 'ISO-8859-1': # проверяем, если эта кодировка, то значит не указана была кодировка
        response.encoding = response.apparent_encoding # apparent_encoding - кодировка, которая используется на самом сайте

    soup = BeautifulSoup(response.text, "html.parser") # превращает html в дерево (объект BeautifulSoup)
    paragraphs = soup.find_all("font", class_="stat") # находим все параграфы, все тексты
    articles = []
    for paragraph in paragraphs:
        header = paragraph.get_text(strip=True)

        number_match = re.search(r"Статья\s+([\d\.]+)", header) # вытаскиваем из паттерна то, что в скобках
        article_num = number_match.group(1) if number_match else "" # group(1) - то, что внутри скобок

        title_match = re.search(r"Статья\s+([\d\.]+)\.\s*(.*)", header)
        title = title_match.group(2) if title_match else ""

        text_parts = []
        for sibling in paragraph.next_siblings:
            # Если это следующий <font class="stat"> — стоп
            # # Проверяем, что это тег, а не текст
            if hasattr(sibling, 'name'):  # noqa: SIM102
                if sibling.name == 'font' and sibling.get('class') == ['stat']:  # pyright: ignore[reportAttributeAccessIssue]
                    break

            # Если это текст — добавить
            if isinstance(sibling, str):
                text_parts.append(sibling.strip())
            else:
                # Если это тег — взять его текст
                text_parts.append(sibling.get_text(strip=True))

        text = " ".join(filter(None, text_parts)) # убирает все пустые элементы text_parts

        articles.append(
            {
                "article_num": article_num, # номер статьи
                "title": title, # название статьи
                "text": text, # текст статьи
            }
        )
    return articles # возвращаем список статей

# Загружаем статьи в файл в формате json Объекта
def save_articles(articles, filename):
    with open(filename, "w", encoding="utf-8") as f:
        json.dump(articles, f, ensure_ascii=False, indent=2) # ensure_ascii=False - чтобы символы были в utf-8, а не в ascii

# Загружаем статьи из файла
def load_articles(filename):
    with open(filename, "r", encoding="utf-8") as f:
        return json.load(f)
