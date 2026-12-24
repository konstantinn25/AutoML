from automl_core.worker_payload import WorkerPayload
from fastapi import APIRouter, HTTPException, Request
from langgraph.graph.state import CompiledStateGraph
from pydantic import BaseModel, Field

from server.agent.chat import append_user_message, extract_reply, extract_worker_payload
from server.agent.state import AgentState
from server.storage.interface import ChatStore

router = APIRouter()


class ChatRequest(BaseModel):
    """Запрос на ход диалога с агентом"""

    session_id: str = Field(description="Идентификатор сессии диалога", min_length=1)
    message: str = Field(description="Сообщение пользователя", min_length=1)
    dataset_id: str = Field(
        min_length=1,
        max_length=128,
        description="ID заранее зарегистрированных фактов",
    )


class ChatResponse(BaseModel):
    """Ответ агента на ход диалога"""

    reply: str = Field(description="Текст ответа агента либо заданный им вопрос")
    awaiting_user: bool = Field(
        description="True, если агент задал вопрос и ждёт ответа пользователя",
    )
    config: WorkerPayload | None = Field(
        default=None,
        description="Проверенный payload worker, если отправлен в текущем ходе",
    )


@router.post("/chat", response_model=ChatResponse, response_model_exclude_none=True)
async def chat(request: ChatRequest, http_request: Request) -> ChatResponse:
    """Проводит один ход диалога с агентом"""
    graphs: dict[str, CompiledStateGraph[AgentState, None, AgentState, AgentState]] = (
        http_request.app.state.graphs
    )

    store: ChatStore = http_request.app.state.store

    sessions: dict[str, str] = http_request.app.state.session_datasets
    bound = sessions.get(request.session_id)

    # Привязка сессии проверяется до запуска цикла: без датасета агенту нечего делать.
    if bound is not None and bound != request.dataset_id:
        raise HTTPException(409, "Для другого датасета нужна новая сессия")

    graph = graphs.get(request.dataset_id)
    if graph is None:
        raise HTTPException(404, "Датасет не зарегистрирован")

    if bound is None and store.load_history(request.session_id):
        raise HTTPException(409, "Для привязки датасета нужна новая сессия")

    sessions[request.session_id] = request.dataset_id

    messages = append_user_message(
        store.load_history(request.session_id), request.message
    )

    initial: AgentState = {"messages": messages, "iterations": 0}
    state = graph.invoke(initial)

    result_messages = state["messages"]

    store.save(request.session_id, result_messages)

    reply, awaiting_user = extract_reply(result_messages[-1])

    return ChatResponse(
        reply=reply,
        awaiting_user=awaiting_user,
        config=extract_worker_payload(result_messages[len(messages) :]),
    )
