import json

import numpy as np

from find_risk import find_risk, split_into_chunks
from gigachat_client import explain_risk
from qdrant_manager import search_matches
from rules import get_level_risk


# группируем риски по косинусному сходству
def group_similar_risks(all_risks, embedder, threshold):
    if not all_risks:
        return []

    # Получаем тексты всех рисков
    texts = [risk["text"] for risk in all_risks]

    # Превращаем тексты в векторы
    embeddings = embedder.encode(
        texts,
        normalize_embeddings=True
    )

    groups = []

    # Перебираем каждый найденный риск
    for risk, embedding in zip(all_risks, embeddings):

        best_group = None
        best_similarity = -1

        # Сравниваем риск с уже существующими группами
        for group in groups:

            # Не объединяем риски с разными тегами
            if risk["tag"] != group["tag"]:
                continue

            # Получаем средний вектор группы
            group_embedding = np.mean(
                group["embeddings"],
                axis=0
            )

            group_embedding = group_embedding / np.linalg.norm(group_embedding)
            # Считаем косинусное сходство
            similarity = np.dot(embedding, group_embedding)

            # Запоминаем наиболее похожую группу
            if similarity > best_similarity:
                best_similarity = similarity
                best_group = group

        # Если нашли достаточно похожую группу
        if best_group is not None and best_similarity >= threshold:

            best_group["risks"].append(risk)
            best_group["embeddings"].append(embedding)

        else:
            # Если похожей группы нет — создаём новую
            groups.append({"tag": risk["tag"], "risks": [risk], "embeddings": [embedding]})

    # Выбираем самый уверенно распознанный риск в каждой группе
    result = []

    for group in groups:

        main_risk = max(
            group["risks"],
            key=lambda risk: risk["confidence"]
        )

        result.append({"main_risk": main_risk, "risks": group["risks"]})

    return result


def analyse_contract(text, model, tokenizer, embedder, client, llm, collection_name, rules, max_len, group_threshold, min_risk_len, min_risk_words, confidence_threshold):

    chunks = split_into_chunks(text)

    all_risks = []

    # Находим все риски
    for chunk in chunks:
        risks = find_risk(model, tokenizer, chunk, max_len, min_risk_len, min_risk_words, confidence_threshold)
        if risks:
            # Сортируем по уверенности (по убыванию) и берем только один самый уверенный риск
            best_risk = max(risks, key=lambda x: x["confidence"])
            all_risks.append(best_risk)
            best_risk["_chunk"] = chunk
    # Если рисков нет
    if not all_risks:
        return [{
            "text": "Рисков не найдено. Проверьте, действительно ли это договор аренды.",
            "tag": "None"
        }]

    # Группируем похожие риски
    grouped_risks = group_similar_risks(all_risks, embedder,group_threshold)

    # Обрабатываем главные риски каждой группы
    result = []

    for group in grouped_risks:

        # Берём самый уверенно распознанный риск
        risk = group["main_risk"]
        chunk = risk["_chunk"]
        # Определяем уровень риска
        risk["level"] = get_level_risk(rules, risk["text"], risk["tag"])
        # Ищем соответствующие статьи закона
        laws = search_matches(client, risk, embedder, collection_name, top_k=3)
        risk["laws"] = laws
        # Генерируем объяснение
        explanation = explain_risk(chunk, risk, llm)
        if isinstance(explanation, dict):
            summary = str(explanation.get("summary", ""))
        elif isinstance(explanation, str):
            try:
                summary = str(json.loads(explanation).get("summary", ""))
            except json.JSONDecodeError:
                summary = ""
        else:
            summary = ""

        if "заголовок раздела" in summary.lower():
            continue

        risk["explanation"] = explanation
        result.append(risk)


    return result


def format_analyse_contract(text, all_risks):
    result = "# Анализ договора\n\n"
    result += "## Исходный текст:\n\n"
    result += text[:500] + ("..." if len(text) > 500 else "")
    result += "\n\n"

    if len(all_risks) == 1 and all_risks[0].get("tag") == "None":
        message = all_risks[0]["text"]
        result += f"#### {message}"
        return result

    result += f"## Найдено рисков: {len(all_risks)}\n\n"

    for i, risk in enumerate(all_risks, 1):
        expl = risk["explanation"]
        result += f"#### Риск {i}: {risk['text']}\n"
        result += "**Чанк, из которого извлекается риск:**\n\n"

        chunk = risk.get("_chunk", "Фрагмент не найден")

        quoted_chunk = "\n".join(
            "> " + (line.lstrip().lstrip("#").lstrip() if line.strip() else "")
            for line in chunk.splitlines()
        )

        result += quoted_chunk + "\n\n"
        result += f"**Уровень риска:** {risk['level']}\n\n"
        result += f"**Суть:** {expl['summary']}\n\n"
        result += f"{expl['explanation']}\n\n"
        result += "**Последствия:**\n"
        for c in expl["consequences"]:
            result += f"- {c}\n"
        result += "\n"

        result += "**Вопросы арендодателю по этому риску:**\n"
        for q in expl["questions_to_landlord"]:
            result += f"- {q}\n"
        result += "\n"
        if expl["relevant_article"]:
            result += "**Статья ГК РФ, на которую опирались при объяснении:**\n"
            for law in expl["relevant_article"]:
                result += f"- Ст. {law['article_num'].rstrip('.')}: {law['title']}\n"
            result += "\n"

    return result
