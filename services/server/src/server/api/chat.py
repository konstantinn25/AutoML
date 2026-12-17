from fastapi import APIRouter, Request
from langgraph.graph.state import CompiledStateGraph
from pydantic import BaseModel, Field

from server.agent.chat import append_user_message, extract_reply
from server.agent.state import AgentState
from server.storage.interface import ChatStore

router = APIRouter()


class ChatRequest(BaseModel):
    """Запрос на ход диалога с агентом"""

    session_id: str = Field(description="Идентификатор сессии диалога", min_length=1)
    message: str = Field(description="Сообщение пользователя", min_length=1)


class ChatResponse(BaseModel):
    """Ответ агента на ход диалога"""

    reply: str = Field(description="Текст ответа агента либо заданный им вопрос")
    awaiting_user: bool = Field(
        description="True, если агент задал вопрос и ждёт ответа пользователя",
    )


@router.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest, http_request: Request) -> ChatResponse:
    """Проводит один ход диалога с агентом"""
    graph: CompiledStateGraph[AgentState, None, AgentState, AgentState] = (
        http_request.app.state.graph
    )

    store: ChatStore = http_request.app.state.store

    messages = append_user_message(
        store.load_history(request.session_id), request.message
    )

    state = graph.invoke({"messages": messages, "iterations": 0})

    result_messages = state["messages"]

    store.save(request.session_id, result_messages)

    reply, awaiting_user = extract_reply(result_messages[-1])

    return ChatResponse(reply=reply, awaiting_user=awaiting_user)
