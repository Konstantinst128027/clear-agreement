import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

import easyocr
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from starlette.concurrency import run_in_threadpool

from app.models import Base
from app.requests import create_material
from config import DATABASE_URL, HTML_FILE, IMAGE_EXTENSIONS, MAX_FILE_SIZE
from document_reader import extract_text_from_image, extract_text_from_pdf
from initial_analyzer import analyze_text, initialize_analyzer

# создаем базу данных для нашего сервиса
engine = create_async_engine(DATABASE_URL, echo=False) # echo=False - отключает вывод сгенерированных SQL-запросов в консоль
AsyncSessionLocal = async_sessionmaker(engine, expire_on_commit=False) #  expire_on_commit=False - гарантирует, что даже после выхода из сессии прочитанные поля останутся доступными без лишних запросов.


# Загружаем модели, БД и OCR при запуске сервера
# это функция - жизненный цикл приложения Fastapi
@asynccontextmanager
async def lifespan(app: FastAPI):
    initialize_analyzer()

    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
        print("База main.py:", Path("./materials.db").resolve())

    app.state.reader = easyocr.Reader(["ru", "en"], gpu=False)
    yield
    await engine.dispose()


# Создаём приложение FastAPI
app = FastAPI(lifespan=lifespan)


# Главная страница сайта
@app.get("/")
async def index():
    return FileResponse(HTML_FILE)


# Приём текста и/или файла, запуск анализа и сохранение в БД
@app.post("/upload")
async def upload(text: str = Form(""), file: Annotated[UploadFile | None, File()] = None):
    # создаем все нужные параметры для работы модели
    raw_input_text = text.strip()
    extracted_text: str | None = None
    reader: easyocr.Reader = app.state.reader

    original_filename: str | None = None
    stored_filename: str | None = None
    file_type: str | None = None

    if file is not None and file.filename:
        original_filename = file.filename
        raw_bytes = await file.read()

        if len(raw_bytes) > MAX_FILE_SIZE:
            raise HTTPException(
                status_code=413,
                detail="Файл слишком большой (максимум 10 МБ)",
            )

        if not raw_bytes:
            raise HTTPException(
                status_code=400,
                detail="Загруженный файл пуст",
            )

        ext = Path(file.filename).suffix.lower()
        is_pdf = ext == ".pdf" or file.content_type == "application/pdf" # file.content_type == "application/pdf" - проверка, что тип содержимого файла соответствует формату PDF
        is_image = ext in IMAGE_EXTENSIONS or (file.content_type is not None and file.content_type.startswith("image/"))

        if is_pdf:
            file_type = "pdf"
            extracted_text = await run_in_threadpool(extract_text_from_pdf, raw_bytes, reader) # run_in_threadpool запускает функцию в отдельном потоке и ждет ее завершение, сам сервер в это время может выполнять другие запросы
        elif is_image:
            file_type = "image"
            extracted_text = await run_in_threadpool(extract_text_from_image, raw_bytes, reader) # run_in_threadpool запускает функцию в отдельном потоке и ждет ее завершение, сам сервер в это время может выполнять другие запросы
        else:
            file_type = "text"
            try:
                extracted_text = raw_bytes.decode("utf-8").strip()
            except UnicodeDecodeError:
                raise HTTPException(
                    status_code=400,
                    detail="Неподдерживаемый формат файла. Загрузите PDF, изображение или текст.",
                )

    # Формируем итоговый текст для анализатора
    text_for_analysis = raw_input_text or (extracted_text or "").strip()
    print("ТЕКСТ, ПЕРЕДАННЫЙ НА АНАЛИЗ:")
    print(text_for_analysis)

    if not text_for_analysis:
        raise HTTPException(
            status_code=400,
            detail="Введите текст или загрузите файл с читаемым содержимым",
        )

    try:
        result = await run_in_threadpool(analyze_text, text_for_analysis) # run_in_threadpool запускает функцию в отдельном потоке и ждет ее завершение, сам сервер в это время может выполнять другие запросы

        async with AsyncSessionLocal() as session:
            await create_material(
                session=session,
                text=text_for_analysis,
                response=result,
                filename=stored_filename,
                original_filename=original_filename,
                file_type=file_type,
            )

        return {"response": result}
    except Exception:
        logging.exception("Ошибка при обработке материала")

        raise HTTPException(
            status_code=500,
            detail="Произошла ошибка при анализе материала",
        )
