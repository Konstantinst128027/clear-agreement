import re

import torch


# Функция, которая разбивает текст на чанки (на пункты договора)
def split_into_chunks(text):
    # Нормализуем переводы строк
    text = text.replace('\r\n', '\n').replace('\r', '\n')

    # Режем по номерам пунктов в начале строки.
    #    (?m)      — многострочный режим, ^ = начало строки
    #    (?=...)   — lookahead: не съедаем сам номер, оставляем его в чанке
    #    ^\s*      — начало строки + возможные пробелы
    #    \d+       — первая цифра (1, 4, 12)
    #    (?:\.\d+){1,3} — минимум одна точка с цифрой (1.1, 4.1.2, 7.3.1)
    #    \.?       — необязательная точка в конце (7.3.1.)
    #    \s+\S     — пробел(ы) + хотя бы один непробельный символ (слово после номера)
    pattern = r'(?m)(?=^\s*\d+(?:\.\d+)+\.?\s+\S)'
    parts = re.split(pattern, text)

    # Если нашли только один кусок (номеров нет) — режем по абзацам
    if len(parts) == 1:
        parts = text.split('\n\n')  # по пустым строкам
        # Если и абзацев нет — режем по предложениям
        if len(parts) == 1:
            parts = re.split(r'(?<=[.!?])\s+', text)  # по точкам/вопросам/восклицаниям

    chunks = []
    for part in parts:
        part = part.strip()

        #  Фильтр мусора
        if not part:
            continue
        if len(part) < 20:              # слишком короткий — это огрызок
            continue
        if re.fullmatch(r'\d+\.?', part):  # чистый номер пункта: "2", "6.", "3"
            continue
        if re.fullmatch(r'[\W_]+', part):  # только знаки препинания
            continue

        chunks.append(part)

    return chunks

# Функция, которая убирает пробелы между словами после склейки (.join) и убирает пробелы справа и слева
def _clean_spaces(text):
    # Убираем пробел ПЕРЕД знаками препинания (включая запятые)
    text = re.sub(r'\s+([,.;:!?%])', r'\1', text)

    # Убираем пробел МЕЖДУ цифрами и знаком (например, "0, 1" → "0,1")
    text = re.sub(r'(\d)\s*,\s*(\d)', r'\1,\2', text)

    # Убираем пробел ПОСЛЕ открывающих скобок
    text = re.sub(r'\(\s+', '(', text)

    # Убираем пробел ПЕРЕД закрывающими скобками
    text = re.sub(r'\s+\)', ')', text)

    # Схлопываем множественные пробелы в один
    text = re.sub(r'\s+', ' ', text)

    # Убираем пробелы и висячие знаки по краям
    return text.strip(' ,;')

# Функция, которая склеивает токены в слова (так как tokenizer RuBERT-а делит текст не только на слова, но и делит слова на части)
def merge_tokens(tokens):
    words = []
    current = ""

    for token in tokens:

        if token in ("[UNK]", "[PAD]", "[CLS]", "[SEP]"):
                    continue

        if token.startswith("##"):
            # Продолжение слова — убрать ## и добавить без пробела
            current += token[2:]

        else:
            # Новое слово — сохранить предыдущее
            if current:
                words.append(current)
            current = token

    # Последнее слово
    if current:
        words.append(current)

    return words

# Проверяет минимальные требования к риску (не меньше там чего - то или не состоит ли он только из слов и есть ли он в тексте)
def _is_valid_entity(text, min_risk_len, min_risk_words):
    text = text.strip()

    # Слишком короткий — огрызок
    if len(text) < min_risk_len:
        return False

    # Слишком мало слов — не фраза
    if len(text.split()) < min_risk_words:
        return False

    # Чистое число или номер пункта
    if re.fullmatch(r'\d+(?:[.,]\d+)*\.?', text):
        return False

    # Нет ни одной буквы
    return re.search(r'[А-Яа-яЁёA-Za-z]', text)

# Функция, которая собиравет все слово, если модель обнаружила один из токенов слова, а другие нет
def _expand_to_word_boundaries(tokens, start, end):

    # Тянем начало назад, пока токен начинается с ##
    while start > 0 and tokens[start].startswith("##"):
        start -= 1

    # Тянем конец вперёд, пока следующий токен начинается с ##
    while end + 1 < len(tokens) and tokens[end + 1].startswith("##"):
        end += 1

    return start, end

# Функция, которая подсвечивает нам все риски в одном чанке
def find_risk(model, tokenizer, text, max_len, min_risk_len, min_risk_words, confidence_threshold):
    if not text or not text.strip():
        return []
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=max_len
    )
    with torch.no_grad():
        outputs = model(**inputs)  # зачем распаковывать? - так как модель ждет аргументы input_ids, attention_mask, маска - показывает слово (1) или паддинг(0)

    probs = torch.nn.functional.softmax(outputs.logits, dim=-1).squeeze(0)  # вытаскивает поле logits из outputs, находит индекс максимального значения и удаляет первую размерность (batch size)
    max_probs, predictions = probs.max(dim=-1)
    tokens = tokenizer.convert_ids_to_tokens(inputs["input_ids"].squeeze(0))  # inputs["input_ids"] - исходные токены (размер (1, 128))

    indexed_pairs = []
    for idx, (token, prediction, prob) in enumerate(zip(tokens, predictions, max_probs)):
        if token.startswith("["):  # проверка, что токен - специальный токен (например, [CLS], [SEP])
            continue

        tag = model.config.id2label[prediction.item()]
        indexed_pairs.append((idx, token, tag, prob.item()))

    entities = []
    current = None

    # зачем нам current? Оно нам помогает собрать сущности по токенам, то есть, он будет становиться None после окончания сущности (одного риска), а пока не станет None, сущность продолжает собираться
    for idx, token, tag, confidence in indexed_pairs:
        if tag.startswith("B-"):
            # делаем проверку риска на корректность и если дак добавляем его в риски
            if current:
                entities.append(current)
            # Начинаем записывать новый риск
            current = {"start": idx, "end": idx, "tokens": [token], "tag": tag[2:], "confidences": [confidence]}   # собираем токены в список
        elif tag.startswith("I-") and current:
            current["tokens"].append(token)   # добавляем токен в список
            current["end"] = idx
            # Сохраняем уверенность следующего токена
            current["confidences"].append(confidence)
        else:
            if current:
                entities.append(current)
            current = None

    # если current не None, то это означает, что сущность продолжается, и мы ее добавляем в список
    if current:
        entities.append(current)

    # Дотягиваем наши слова целиком
    for entity in entities:
        new_start, new_end = _expand_to_word_boundaries(tokens, entity["start"], entity["end"])
        entity["start"] = new_start
        entity["end"] = new_end
        entity["tokens"] = tokens[new_start:new_end + 1]

    # Склеиваем токены и валидируем наши риски
    result = []
    for entity in entities:
        words = merge_tokens(entity["tokens"])
        entity_text = _clean_spaces(" ".join(words))
        if not _is_valid_entity(entity_text, min_risk_len, min_risk_words):
            continue
        confidence = sum(entity["confidences"]) / len(entity["confidences"])
        # Проверяем среднюю уверенность всей сущности
        if confidence < confidence_threshold:
            continue

        result.append({
            "text": entity_text,
            "tag": entity["tag"],
            "confidence": confidence
        })

    # если же нет рисков возвращаем пустой список
    if not result:
        return []

    return result
