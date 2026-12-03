
from sqlalchemy.ext.asyncio import AsyncSession

from app.models import Material


# Создание новой записи в таблице materials
async def create_material(session: AsyncSession, text: str | None = None, response: str | None = None, filename: str | None = None, original_filename: str | None = None, file_type: str | None = None):

    material = Material(
        text=text,
        response=response,
        filename=filename,
        original_filename=original_filename,
        file_type=file_type
    )

    session.add(material)

    await session.commit()

    await session.refresh(material)

    print("ваш текст был добавлен в базу данных")

    return material
