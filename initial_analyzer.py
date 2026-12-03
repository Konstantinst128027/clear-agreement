from gigachat import GigaChat
from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForTokenClassification, AutoTokenizer, logging

from analyse_contract import analyse_contract, format_analyse_contract
from config import (
    COLLECTION_NAME,
    CONFIDENCE_THRESHOLD,
    GIGACHAT_API_KEY,
    GROUP_THRESHOLD,
    MAX_LEN,
    MIN_RISK_LEN,
    MIN_RISK_WORDS,
)
from qdrant_manager import load_matches2qdrant
from rules import RULES

# Переменные для хранения моделей и клиентов
tokenizer = None
model = None
embedder = None
client = None
gigachat = None


# Функция загрузки всех необходимых моделей
def initialize_analyzer():
    global tokenizer, model, embedder, client, gigachat

    # Загружаем модель и токенизатор
    tokenizer = AutoTokenizer.from_pretrained("data/model")
    model = AutoModelForTokenClassification.from_pretrained("data/model")

    # Переводим модель в режим оценки
    model.eval()

    # Настраиваем логирование
    logging.set_verbosity_error()

    # Загружаем модель для создания эмбеддингов
    embedder = SentenceTransformer("cointegrated/rubert-tiny2")

    # Создаём клиента Qdrant
    client = QdrantClient(":memory:")

    # Создаём клиента GigaChat
    gigachat = GigaChat(
        credentials=GIGACHAT_API_KEY,
        timeout=60.0,
        verify_ssl_certs=False,
        model="GigaChat-2"
    )

    # Загружаем статьи в Qdrant
    client, point_id = load_matches2qdrant(
        "data/articles_34.json",
        embedder,
        COLLECTION_NAME,
        client
    )

    client, _ = load_matches2qdrant(
        "data/articles_35.json",
        embedder,
        COLLECTION_NAME,
        client,
        point_id
    )


# Функция анализа текста
def analyze_text(text):

    if model is None:
        raise RuntimeError("Модель анализа не загружена")

    # Выполняем анализ договора
    risks = analyse_contract(text, model, tokenizer, embedder, client, gigachat, COLLECTION_NAME, RULES, MAX_LEN, GROUP_THRESHOLD, MIN_RISK_LEN, MIN_RISK_WORDS, CONFIDENCE_THRESHOLD)

    # Формируем итоговый результат
    result = format_analyse_contract(text, risks)

    return result
