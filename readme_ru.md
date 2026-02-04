# Поисковый движок изображений

Мультиязычный поиск изображений на Elasticsearch + семантические эмбеддинги. Поддержка 50+ языков.

## Установка

### 1. Установка зависимостей

```bash
pip install elasticsearch sentence-transformers fastapi uvicorn tqdm aiohttp aiofiles
```

### 2. Запуск Elasticsearch

```bash
docker run -d --name elasticsearch \
  -p 9200:9200 \
  -e "discovery.type=single-node" \
  -e "xpack.security.enabled=false" \
  -e "ES_JAVA_OPTS=-Xms512m -Xmx512m" \
  elasticsearch:8.11.0
```

Проверка (~30 сек на запуск):

```bash
curl http://localhost:9200
```

### 3. Скачивание изображений из Open Images

```bash
# Выбор лучших изображений (сначала скачает ~2ГБ аннотаций)
python open_images_selector.py -n 15  # 15 изображений на категорию

# Скачивание изображений
python open_images_downloader.py
```

### 4. Индексация

```bash
python image_search_setup.py
```

### 5. Запуск сервера

```bash
uvicorn search_api:app --reload --port 8000
```

### 6. Использование

Откройте `search_frontend.html` или вызовите API:

```bash
curl "http://localhost:8000/search?q=диван"
```

## API

| Эндпоинт | Описание |
|----------|----------|
| `GET /search?q=...&size=20&mode=hybrid` | Поиск |
| `GET /suggest?q=...` | Автодополнение |
| `GET /categories` | Список категорий |
| `GET /image/{id}` | Детали изображения |

Режимы: `hybrid` (по умолчанию), `text`, `semantic`
