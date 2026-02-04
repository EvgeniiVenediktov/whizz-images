# Поисковый движок изображений

Мультиязычный семантический поиск изображений на Elasticsearch и sentence embeddings.

## Датасеты

Поддерживаются два источника изображений:

| Датасет | Изображения | Категории | Коммерческое использование |
|---------|-------------|-----------|---------------------------|
| **Open Images** | ~600 категорий, настраиваемое кол-во | Фиксированные категории (объекты, животные и т.д.) | ✅ Да |
| **Unsplash Lite** | 25,000 фото | Динамические ключевые слова | ✅ Да |

**Open Images**: Фильтруем полный датасет, выбирая лучшие изображения по центрированности и размеру объекта. Можно настроить количество изображений на категорию (по умолчанию: 15, можно 80+).

**Unsplash**: Качественные фотографии с ключевыми словами, описаниями и AI-сгенерированными подписями.

## Поддерживаемые языки

Поиск работает на 50+ языках, включая:
- Английский, русский, испанский, немецкий, французский, китайский, японский, корейский, португальский, итальянский, голландский, польский, турецкий, арабский, хинди

<details>
<summary>Full list</summary>
<br>
ar (Arabic), bg (Bulgarian), ca (Catalan), cs (Czech), da (Danish), de (German), el (Greek), en (English), es (Spanish), et (Estonian), fa (Persian), fi (Finnish), fr (French), fr-ca (Canadian French), gl (Galician), gu (Gujarati), he (Hebrew), hi (Hindi), hr (Croatian), hu (Hungarian), hy (Armenian), id (Indonesian), it (Italian), ja (Japanese), ka (Georgian), ko (Korean), ku (Kurdish), lt (Lithuanian), lv (Latvian), mk (Macedonian), mn (Mongolian), mr (Marathi), ms (Malay), my (Burmese), nb (Norwegian Bokmål), nl (Dutch), pl (Polish), pt (Portuguese), pt-br (Brazilian Portuguese), ro (Romanian), ru (Russian), sk (Slovak), sl (Slovenian), sq (Albanian), sr (Serbian), sv (Swedish), th (Thai), tr (Turkish), uk (Ukrainian), ur (Urdu), vi (Vietnamese), zh-cn (Simplified Chinese), zh-tw (Traditional Chinese).
</details>

## Установка

### 1. Установка зависимостей

```bash
pip install -r requirements.txt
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

### 3. Скачивание датасетов

**Open Images** (скачает ~2ГБ аннотаций, затем изображения):

```bash
# Выбор лучших изображений на категорию
python open_images_selector.py -n 80  # 80 изображений на категорию

# Скачивание выбранных изображений
python open_images_downloader.py
```

**Unsplash** (опционально):

```bash
python unsplash_downloader.py
```

Примечание: Может потребоваться ручное скачивание с https://unsplash.com/data (Lite dataset). Распакуйте в `unsplash_data/`.

### 4. Обработка изображений

При скачивании изображения автоматически оптимизируются:
- Изображения больше 500KB уменьшаются (макс. 1280px)
- JPEG качество 85 для уменьшенных
- Оригинал сохраняется, если уже оптимизирован

### 5. Синонимы

`synonyms.json` содержит 5-15 синонимов на категорию для улучшения поиска:

```json
{
  "Couch": ["sofa", "settee", "loveseat", "divan", "sectional"],
  "Car": ["automobile", "vehicle", "auto", "sedan", "motor car"]
}
```

Синонимы загружаются в Elasticsearch для расширения запросов.

### 6. Индексация изображений

```bash
python image_search_setup.py
```

Индексирует Open Images (`images/`) и Unsplash (`unsplash_images/`).

### 7. Запуск сервера

```bash
uvicorn search_api:app --reload --port 8000
```

### 8. Использование

Откройте `search_frontend.html` или вызовите API:

```bash
curl "http://localhost:8000/search?q=sofa"
curl "http://localhost:8000/search?q=диван"
```

## API

| Эндпоинт | Описание |
|----------|----------|
| `GET /search?q=...&size=20&mode=hybrid` | Поиск изображений |
| `GET /suggest?q=...` | Автодополнение |
| `GET /categories` | Список категорий |
| `GET /image/{id}` | Детали изображения |

**Режимы поиска:**
- `hybrid` (по умолчанию) — ключевые слова + семантический поиск
- `text` — поиск по ключевым словам с расширением синонимов
- `semantic` — только векторное сходство

## Структура проекта

```
├── open_images_selector.py   # Выбор лучших изображений из Open Images
├── open_images_downloader.py # Скачивание Open Images
├── unsplash_downloader.py    # Скачивание Unsplash
├── image_search_setup.py     # Индексация в Elasticsearch
├── search_api.py             # FastAPI сервер
├── search_frontend.html      # Веб-интерфейс
├── synonyms.json             # Синонимы категорий
├── requirements.txt          # Python зависимости
├── images/                   # Open Images по категориям
│   ├── Couch/
│   ├── Car/
│   └── ...
└── unsplash_images/          # Фотографии Unsplash
```
