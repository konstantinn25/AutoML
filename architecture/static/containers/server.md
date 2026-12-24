# Диаграмма компонента - Server (C4 - L3)

```mermaid
flowchart TB
    classDef external stroke:#888888,stroke-dasharray: 4 4

    webpage["Web Page"]
    provider["LLM Provider"]
    redis[("Redis")]
    database[("Metadata DB")]
    storage[("File Storage")]

    subgraph server ["FastAPI Server"]
        direction TB
        api["API Routers"]
        core["Core"]
        validator["Config Validator"]
        models["Data Models\n(Pydantic)"]
        langgraph["LangGraph\nEngine"]
        tools["AutoML Tools"]
        storage_if["Storage\nInterface"]
    end

    class webpage,provider,redis,database,storage external

    webpage --> api

    api --> core
    api --> models

    core --> langgraph
    core --> redis
    core --> models
    core --> validator

    langgraph --> provider
    langgraph --> database
    langgraph --> tools

    tools --> storage_if
    storage_if --> storage

    storage_if --> database
```

### Сессия БД и доступ к истории

Сервер создаёт фабрику коротких сессий БД по `AUTOML_DATABASE_URL`. Синхронные маршруты получают сессию и владельца через `Depends`. Для временного контракта с модулем авторизации клиент предъявляет JWT HS256 с обязательными `sub` и `exp`. Сервис принимает только существующего пользователя. Ключ задаётся через `AUTOML_JWT_SECRET`. При отсутствии настроек защищённые операции запрещены. Публичный ID чата уникален в пределах пользователя. Чтение и запись ограничены его ID.

```mermaid
flowchart TD
    api["HTTP-запрос"] --> auth["Проверка JWT"]
    auth --> service["Сервис FastAPI"]
    service --> repo["Репозитории automl-db"]
    repo --> db[("PostgreSQL")]
    worker["Worker"] --> repo
```

Справочник и границы подключения описаны в [AutoML_tables.md](AutoML_tables.md).
