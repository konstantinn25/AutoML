```mermaid
sequenceDiagram
    actor user as Пользователь
    participant page as Web Page (Jinja2 + htmx)
    participant server as Server
    participant db as Metadata DB

    user ->> page: Вводит учётные данные
    page ->> server: POST /login
    alt режим PostgreSQL
        server ->> db: Проверяет логин и хеш пароля (users)
    else локальный режим
        server ->> server: Сверяет учётные данные из настроек
    end
    server ->> server: Подписывает JWT (sub = user_id)
    server -->> page: HttpOnly-cookie (JWT), редирект на /chat

    user ->> page: Нажимает «Новый диалог», выбирает файл
    page ->> server: POST /chat/dialogs
    alt режим PostgreSQL
        server ->> server: Публикует исходник как POST /api/v1/datasets
        server ->> db: Регистрирует загрузку, ставит задание профилирования
        server -->> page: Пока профиль не готов - панель запуска с ошибкой
        server ->> db: Открывает единственный диалог пары (user_id, dataset_id)
    else локальный режим
        server ->> server: Сохраняет файл в каталог загрузок
        server ->> server: Регистрирует датасет: структурный профиль из файла
        server ->> server: Открывает единственный диалог пары (user_id, dataset_id)
    end
    server -->> page: Панель диалога «{dataset_id}» + меню (OOB)

    loop Диалог (двухфазный цикл)
        user ->> page: Вводит сообщение
        page ->> server: POST /chat/dialogs/{id}/messages
        server ->> server: Проверяет владельца (чужой диалог - 403, как в API)
        server ->> server: DialogService: ход графа по фактам датасета в коротких транзакциях
        server -->> page: HTML-поток: строки тулов в реальном времени, ответ агента
        page -->> user: Лента сообщений
        alt тулом submit_task поставлена задача
            server ->> db: Статус диалога - awaiting_confirmation
            server -->> page: Блок подтверждения (таргет, тип задачи)
            user ->> page: Нажимает «Подтвердить»
            page ->> server: POST /chat/dialogs/{id}/confirm-task
            server ->> server: Готовит train вне графа, статус - configuring
            server ->> server: Автоматический ход конфигурации (без сообщения пользователя)
            server -->> page: HTML-поток: строки тулов, панель конфигурации или вопрос
        else тулом submit_config передана конфигурация
            server ->> db: Статус диалога - config_ready
            server -->> page: Панель конфигурации (параметры обучения)
            user ->> page: Нажимает «Подтвердить и запустить обучение»
            page ->> server: POST /chat/dialogs/{id}/launch-training (htmx)
            server ->> server: Подтверждение конфигурации и отправка задания в Celery, статус - training
            server -->> page: Обновлённая панель и меню
            loop Пока задание в очереди или выполняется
                page ->> server: GET /chat/dialogs/{id}/training каждые 3 секунды
                server ->> db: Проверяет владельца, читает задание и результат
                server -->> page: Карточка статуса, метрики или сообщение об ошибке
            end
        end
    end
```
