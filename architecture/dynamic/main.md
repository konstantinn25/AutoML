```mermaid
sequenceDiagram
    actor user as Бизнес пользователь
    participant page as Web Page
    participant server as Server
    participant redis as Redis
    participant worker as Celery Worker<br>(AutoGluon)
    participant database as Metadata DB
    participant storage as File Storage
    participant provider as LLM Provider

    user ->> page: Вводит учётные данные
    page ->> server: Запрашивает токен
    server ->> server: Проверяет учётные данные, подписывает JWT
    server -->> page: Access token (JWT)

    user ->>page: Загружает датасет
    page ->> server: POST /datasets, файл, JWT и member для нескольких CSV
    server ->> storage: Проверяет и сохраняет исходник
    server ->> database: Регистрирует dataset_id и владельца
    database -->> server: Загрузка зафиксирована
    server -->> page: 201, dataset_id и profile_status = pending
    opt Подключён отправитель заданий
        Note over server,worker: Подключение брокера выполняется при общей интеграции
        server ->> redis: ProfileJob с ID загрузки и владельца, разделителем и именем CSV
        redis ->> worker: Доставка задания
        worker ->> database: Проверяет владельца и резервирует pending
        alt Задание зарезервировано
            database -->> worker: running, ключ файла и размер
            worker ->> storage: Читает CSV по частям из общего тома
            storage -->> worker: Блоки выбранной таблицы
            worker ->> worker: Строит структуру без настройки модели
            worker ->> database: Публикует профиль и ready или причину ошибки и failed
        else Повторная доставка
            database -->> worker: Задание уже взято или завершено
        end
    end

    loop Опрос статуса профилирования (пока статус не терминальный)
        page ->> server: Запрашивает статус задачи
        server ->> database: Читает статус задачи
        database -->> server: Статус
        server -->> page: Статус
        alt Профилирование ещё идёт
            page ->> page: Продолжает опрос
        else Профилирование не удалось
            page -->> user: Показывает причину ошибки
        else Профилирование завершено
            page -->> user: Уведомление: профиль датасета готов
        end
    end

    user ->> page: Открывает диалог по датасету
    page ->> server: Создаёт сессию диалога (dataset_id)
    server ->> database: Сохраняет сессию (user_id, dataset_id, статус)
    database -->> server: Сессия сохранена
    server -->> page: Сессия (ID, статус)

    note over server: Сессия уникальна для пары (user_id, dataset_id):<br/>один диалог на датасет у пользователя

    user ->> page: Вводит промпт
    page ->> server: Передаёт промпт

    loop Цикл взаимодействия (выход: конфигурация подтверждена или достигнут лимит итераций)
        server ->> database: Запрашивает историю и профиль по пользователю, датасету и разбиению
        database -->> server: История и подготовленные факты
        server ->> server: Собирает тулы по фактам и запускает цикл агента

        loop Цикл агента (выход: вопрос к пользователю, конфигурация валидна или достигнут лимит итераций)
            server ->> provider: Передаёт историю чата
            provider -->> server: Сообщение LLM

            alt Вопрос к пользователю
                server ->> database: Сохраняет историю чата
                database -->> server: История сохранена
                server ->> server: Выход из цикла агента
                server -->> page: Вопрос
                page -->> user: Вопрос
                user ->> page: Ответ
                page ->> server: Ответ
            else Вызов тула
                server ->> server: Выполнение тула

                alt Тул submit_task: постановка задачи
                    server ->> database: Сохраняет историю и статус сессии "ожидает подтверждения"
                    server -->> page: Постановка задачи (таргет, тип)
                    page -->> user: Показывает постановку задачи
                    user ->> page: Подтверждает или отклоняет постановку
                    page ->> server: Решение пользователя

                    alt Постановка отклонена
                        server ->> server: Продолжает уточняющий диалог
                    else Постановка подтверждена
                        server ->> server: Готовит train вне графа агента
                        server ->> database: Сохраняет полные факты и статус сессии "конфигурация"
                        server ->> server: Пересобирает граф с полным набором тулов
                    end
                else Обычный тул
                    server ->> server: Возвращает результат агенту
                end
            else Сгенерирована конфигурация
                server ->> server: Валидирует конфигурацию

                alt Конфигурация невалидна
                    server ->> server: Возвращает агенту на исправление
                else Конфигурация валидна
                    server ->> database: Сохраняет историю чата
                    database -->> server: История сохранена
                    server ->> server: Выход из цикла агента
                    server -->> page: Конфигурация на подтверждение
                    page -->> user: Показывает конфигурацию
                    user ->> page: Подтверждает или отклоняет конфигурацию
                    page ->> server: Решение пользователя

                    alt Конфигурация отклонена
                        server ->> server: Добавляет обратную связь в историю чата
                    else Конфигурация подтверждена
                        server ->> server: Выход из цикла взаимодействия
                    end
                end
            end
        end
    end

    alt Лимит итераций достигнут, конфигурация не подтверждена
        server -->> page: Сообщение о неудаче
        page -->> user: Пользователь видит ошибку
    else Конфигурация подтверждена пользователем
        server ->> database: Сохраняет конфигурацию
        database -->> server: Конфигурация сохранена
        server ->> redis: Ставит задачу обучения в очередь
        redis -->> server: Задача принята, ID задачи
        redis ->> worker: Запуск обучения
        worker ->> storage: Запрашивает датасет
        storage -->> worker: Датасет
        worker ->> worker: Обучает модель
        worker ->> storage: Сохраняет артефакты
        storage -->> worker: Артефакты сохранены
        worker ->> database: Сохраняет результат задачи
        database -->> worker: Результат сохранён

        loop Опрос статуса задачи (пока статус не терминальный)
            page ->> server: Запрашивает статус задачи
            server ->> database: Читает статус задачи
            database -->> server: Статус
            server -->> page: Статус
            alt Обучение ещё идёт
                page ->> page: Продолжает опрос
            else Обучение завершилось ошибкой
                page -->> user: Сообщение об ошибке
            else Обучение успешно
                page -->> user: Пользователь видит результаты
            end
        end
    end
```

## Фиксация выборок и доступ к результатам

```mermaid
sequenceDiagram
    participant S as Server
    participant D as PostgreSQL
    participant W as Worker
    participant F as Общий том
    S->>D: Регистрация загрузки и владельца
    W->>D: Профиль структуры
    S->>D: Сохраняет подтверждённый таргет, признаки и правило разбиения
    D-->>S: split_id со статусом pending
    S->>W: Передаёт ID владельца и split_id
    W->>D: Проверяет владельца и переводит pending в running
    W->>F: Читает исходник по ключу из БД
    W->>W: Строит таргет и делит данные после согласования правил
    W->>F: Публикация проверенных частей Parquet
    W->>D: Профиль train и готовность разбиения либо failed
    S->>D: Закрепляет готовый split_id за чатом владельца
    S->>D: Диалог и подтверждённая версия настроек
    S->>D: Создание pending перед отправкой в очередь
    W->>D: Захват job_id и чтение конкретных выборок
    W->>F: Чтение train и проверка отпечатка
    W->>F: Сохранение Predictor
    W->>D: Модель, метрики, отчёт и completed
    S->>D: Сохранение результата forward
    S->>D: Чтение или удаление своей истории
```

Очередь передаёт ID запуска. Операции с файлами, обучение, ожидание прогноза исполнителя и запросы к LLM происходят вне транзакций PostgreSQL. При ошибке запуска результатом служит статус `failed` и краткая причина. Доставка задач, выпуск JWT и вызов AutoGluon принадлежат соответствующим компонентам команды.

При подготовке выборок сервер создаёт версию через `datasets.create_split`. Обработчик `worker.prepare_split.run_split_job` использует параметры этой версии. Для локальной проверки его можно вызвать напрямую после завершения транзакции. Транспорт заданий подключается отдельно. При следующем обращении к чату сервер использует существующие `dataset_id` и `split_id`. Для новой версии выборок нужен отдельный чат.
