# Схема PostgreSQL

## Связи

```mermaid
erDiagram
    users ||--o{ datasets : "загружает"
    users ||--o{ chat_sessions : "ведёт"
    datasets ||--o{ dataset_splits : "подготовлен"
    datasets ||--o{ dataset_profiles : "описан"
    dataset_splits |o--o| dataset_profiles : "профиль train"
    datasets |o--o{ chat_sessions : "предмет диалога"
    dataset_profiles |o--o{ chat_sessions : "профиль выборок"
    chat_sessions ||--o{ messages : "содержит"
    chat_sessions ||--o{ configurations : "версии"
    configurations ||--o{ training_jobs : "запуски"
    training_jobs ||--o| models : "результат"
    models ||--o{ training_metrics : "оценки"
    models ||--o{ predictions : "предсказания"
```

## Доступ к данным

- Приложение проверяет владельца при чтении и изменении данных.
- Составные внешние ключи связывают чат с датасетом его владельца и выбранным профилем.
- Миграция [0001](../../../packages/automl-db/migrations/versions/0001_initial.py) задаёт ограничения целостности и уникальности.
- Миграция [0002](../../../packages/automl-db/migrations/versions/0002_dialog_phase.py) добавляет фазу диалога и частичный уникальный индекс для чатов с фазой.
