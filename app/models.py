
from datetime import datetime

from sqlalchemy import DateTime, Integer, String, Text
from sqlalchemy.ext.asyncio import AsyncAttrs
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


# Базовый класс SQLAlchemy
class Base(AsyncAttrs, DeclarativeBase):
    pass


# Таблица материалов
class Material(Base):
    __tablename__ = "materials"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True) # Уникальный ID материала, autoincrement - сам считает по порядку
    text: Mapped[str | None] = mapped_column(Text, nullable=True) # Текст, добавленный посетителем
    response: Mapped[str | None] = mapped_column(Text, nullable=True) # Ответ сервиса
    filename: Mapped[str | None] = mapped_column(String(255), nullable=True) # Имя файла на сервере
    original_filename: Mapped[str | None] = mapped_column(String(255), nullable=True) # Оригинальное название файла
    file_type: Mapped[str | None] = mapped_column(String(20), nullable=True) # Тип файла: pdf / image / text
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow, nullable=False) # Дата добавления, utcnow - время в настоящий момент по utc
