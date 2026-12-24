```mermaid
sequenceDiagram
    actor user as Пользователь
    participant page as Web Page (Jinja2 + htmx)
    participant server as Server

    user ->> page: Вводит учётные данные
    page ->> server: POST /login
    server ->> server: Проверяет учётные данные, подписывает JWT
    server -->> page: HttpOnly-cookie (JWT), редирект на /chat

    user ->> page: Нажимает «Новый диалог», выбирает файл
    page ->> server: POST /chat/sessions
    server ->> server: Сохраняет файл в каталог загрузок
    alt датасет ещё не зарегистрирован у пользователя
        server ->> server: Регистрирует датасет: структурный профиль из файла
    end
    server ->> server: Открывает единственную сессию пары (user_id, dataset_id)
    server -->> page: Панель диалога «{dataset_id}»

    loop Диалог (двухфазный цикл)
        user ->> page: Вводит сообщение
        page ->> server: POST /chat/sessions/{id}/messages
        server ->> server: Проверяет владельца (чужая сессия - 404)
        server ->> server: DialogService: ход графа по фактам датасета
        server -->> page: HTML-поток: строки тулов в реальном времени, ответ агента
        page -->> user: Лента сообщений
        alt тулом submit_task поставлена задача
            server ->> server: Статус сессии - awaiting_confirmation
            server -->> page: Блок подтверждения (таргет, тип задачи)
            user ->> page: Нажимает «Подтвердить»
            page ->> server: POST /chat/sessions/{id}/confirm-task
            server ->> server: Готовит train вне графа, статус - configuring
            server ->> server: Автоматический ход конфигурации (без сообщения пользователя)
            server -->> page: HTML-поток: строки тулов, панель конфигурации или вопрос
        else тулом submit_config передана конфигурация
            server ->> server: Статус сессии - config_ready
            server -->> page: Панель конфигурации (параметры обучения)
            user ->> page: Нажимает «Подтвердить и запустить обучение»
            page ->> server: POST /chat/sessions/{id}/launch-training (htmx)
            server ->> server: Конфигурация уходит в worker (заглушка), статус - training
            server -->> page: Обновлённая панель и меню
        end
    end
```
