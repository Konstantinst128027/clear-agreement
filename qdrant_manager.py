import json

from qdrant_client.models import (
    Distance,  # способ измерения схожести векторов
    FieldCondition,  # условие фильтрации по полю payload
    Filter,  # контейнер для поиска подходящих векторов (там условия для фильтрации)
    MatchValue,  # точное совпадение
    PointStruct,  # Одна точка в базе id + vector + payload (так называемая наклейка на сам вектор, чтобы понять какая это статья)
    VectorParams,  # настройка векторов коллекции, ее параметры размер и как сравнивать вектора
)

from rules import ARTICLE_TO_RISKS


# Загружаем статьи ГК РФ в коллекцию
def load_matches2qdrant(path_matches, embedder, collection_name, qdrant, start_id = 0):
    with open(path_matches, "r", encoding="utf-8") as f:
        articles = json.load(f)
    texts = [article["text"] for article in articles]
    embeddings = embedder.encode(texts)

    # Создаем коллекцию для хранения векторов
    if not qdrant.collection_exists(collection_name):
            # Создаём коллекцию только если её нет
              qdrant.create_collection(
                collection_name=collection_name,
                vectors_config=VectorParams(
                    size=embeddings.shape[1],
                    distance=Distance.COSINE
                )
            )

    # Создаем точки для загрузки в Qdrant
    points = [
        PointStruct(
            id=start_id + i,
            vector=embeddings[i].tolist(),
            payload={
                "article_num": articles[i]["article_num"],
                "title": articles[i]["title"],
                "text": articles[i]["text"],
                "risk_tag": ARTICLE_TO_RISKS.get(articles[i]["article_num"], [])
            }
        )
        for i in range(len(articles))
    ]
    # Загружаем точки в Qdrant
    qdrant.upsert(collection_name=collection_name, points=points)

    return qdrant, start_id + len(articles)

# Вытаскиваем самые подходящие статьи из коллекции
def search_matches(client, query, embedder, collection_name, top_k=1):
    query_emb = embedder.encode([query["text"]]).squeeze(0)
    query_filter = Filter(
        must = [FieldCondition(
            key = "risk_tag",
            match=MatchValue(value = query["tag"])
        )]
    )
    result = client.query_points(
        collection_name=collection_name,
        query=query_emb.tolist(),
        query_filter=query_filter,
        limit=top_k
    ).points # объект QueryResponse из которого достаем список обектов PointStruct из которых далее вытаскиваем первых k результатов и вытаскивает их поля payload

    return [point.payload for point in result] # Возращаем топ_k статей
