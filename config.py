import re
from pathlib import Path

GIGACHAT_API_KEY = ""
COLLECTION_NAME = "laws"
MAX_LEN = 256

# для корректировки работы модели
MIN_RISK_LEN = 15
MIN_RISK_WORDS = 2
CONFIDENCE_THRESHOLD = 0.8
GROUP_THRESHOLD = 0.75

# main
BASE_DIR = Path(__file__).resolve().parent
HTML_FILE = BASE_DIR / "app" / "app.html" # что отправляем в браузер, какую страницу загружаем

MAX_FILE_SIZE = 10 * 1024 * 1024  # Максимальный размер файла — 10 МБ
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tiff", ".tif"} # какие разрешены

# ссылка на базу данных
DATABASE_URL = ""

# для сплита чанков паттерны
SECTION_HEADING = re.compile(r'^\s*\d+\.\s+\S')      # "3. Плата за аренду"
CLAUSE          = re.compile(r'^\s*\d+\.\d+')        # "3.1. ..."
SPLIT_CLAUSE    = re.compile(r'(?m)(?=^\s*\d+\.\d+(?:\.\d+)*\.?\s+\S)')
