# Дашборд контроля качества

Flask-приложение для анализа датчиков изделий и поиска признаков брака.

## Возможности

- загрузка данных из `.data` или SQLite;
- анализ ключевых датчиков, границ отклонений и пропусков;
- страницы по датам, датчикам, риску, пробелам и последнему изделию;
- фильтрация по периоду и загрузка новых наборов через интерфейс.

## Запуск

Требуется Python 3.11.

```bash
python3.11 -m venv .venv311
source .venv311/bin/activate
python -m pip install -r requirements.txt
python dashboard.py
```

Откройте <http://localhost:5001>.

На macOS также можно запустить `run.command`, в Windows — `run.bat`.

## Данные

Исходные файлы хранятся в `data/`:

- `features.data` — значения датчиков построчно;
- `labels.data` — метка изделия и дата;
- `quality.sqlite3` — SQLite-база с таблицей `products`.

База активируется автоматически, если существует таблица `products`.
Путь к базе можно изменить переменной `DATABASE_PATH`.

```bash
DATABASE_PATH=/path/to/quality.sqlite3 python dashboard.py
```

## Документация

- [Установка и запуск](docs/installation.md)
- [Краткая инструкция](docs/quick-start.md)
- [Руководство пользователя](docs/user-guide.md)
- [Руководство администратора](docs/admin-guide.md)

Для синтетической проверки используйте:

```bash
python generate_synthetic_dataset.py
python upload_synthetic_dataset.py
```
