.PHONY: help sync hooks lint format format-check lock-check typecheck test check clean

.DEFAULT_GOAL := help

PATHS := services packages

ARGS ?=

help: ## Доступные команды
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-15s\033[0m %s\n", $$1, $$2}'

run: ## Запуск сервера с автообновлением
	uv run --package server uvicorn server.main:app --reload

debug: ## Запуск агента через CLI для дебага
	uv run --package server python -m server.cli $(ARGS)

sync: ## Синхронизация зависимостей
	uv sync --all-packages

lock-check: ## Проверка синхронизированности зависимостей
	uv lock --check

lint: ## Запуск Ruff линтера
	uv run ruff check $(PATHS)

format: ## Авто-форматирование
	uv run ruff check --fix $(PATHS)
	uv run ruff format $(PATHS)

format-check: ## Проверка форматирования без исправления
	uv run ruff format --check $(PATHS)

typecheck: ## Запуск проверки типов mypy
	uv run mypy $(PATHS)

test: ## Запуск юнит-тестов
	uv run pytest $(PATHS)

check: ## Запуск всех проверок из Git хуков
	uv run pre-commit run --all-files

setup-hooks: ## Разовая настройка Git хуков
	uv run pre-commit install --hook-type pre-commit
