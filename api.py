import os
import json
import time
import uuid
import logging
import asyncio
import contextlib
from contextlib import asynccontextmanager

import chromadb
from dotenv import load_dotenv
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.middleware.cors import CORSMiddleware

from langchain_chroma import Chroma
from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import ToolNode, tools_condition
from langchain_openai import OpenAIEmbeddings

from models import ContextSchema, State
from tools import (
    run_sparql_subagent_tool,
    validate_sparql_tool,
    describe_knowledge_graphs_tool,
    scope_checker_tool,
)

from agent_utils.agent_constants import MODEL_ID
from agent_utils.agent_config import SPARQL_ENDPOINT, MAX_AGENT_STEPS
from agent_utils.agent_runtime_state import runtime_state
from agent_utils.provider_router import (
    build_llm_from_health,
    build_tool_client_from_health,
    periodic_health_check,
    periodic_tool_health_check,
    update_runtime_llm,
    update_runtime_tool_client,
)
from helpers.message_format_helpers import (
    _extract_messages,
    _make_chat_completion,
    _make_openai_error,
    _message_content_to_text,
)
from helpers.tool_helpers import _TOOL_DISPLAY_NAMES
from agent_utils.agent_helpers import _run_agent, _stream_agent, _load_prompt
from helpers.tool_helpers import _after_tool, validation_enabled
from agent_utils.mcp_client import (
    initialize_mcp_tools,
    get_mcp_server_url,
    shutdown_mcp_client,
    initialize_mcp_session,
    set_current_thread_id,
    get_mcp_tools,
)

load_dotenv()


# disable this for now as we are not enabling the local model mode for the agent API
# USE_OLLAMA = os.getenv("LOCAL_MODE", "False") == "True"
MERGE_SYSTEM_MESSAGES = os.getenv("MERGE_SYSTEM_MESSAGES") == "True"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["LANGCHAIN_VERBOSE"] = "false"

logger = logging.getLogger("quagga-sparql-agent-api")
logging.basicConfig(level=logging.INFO)


def is_openwebui_internal(message: str) -> bool:
    stripped_message = message.strip()
    return stripped_message.startswith("### Task:") or stripped_message.startswith(
        "### TASK:"
    )


def check_for_follow_up_and_tags(value_string: str) -> bool:
    try:
        val_dict = json.loads(value_string)
        if "tags" in val_dict or "follow_ups" in val_dict:
            return True
        return False
    except (json.JSONDecodeError, ValueError):
        return False


def sparql_chat(state: State, config: RunnableConfig):
    runtime = config["configurable"]["__pregel_runtime"]
    _shex_prefixes = runtime.context["shex_prefixes"]
    prefix_anchor = "You might need to use these prefixes in the SPARQL query:"
    clean_prefixes = (_shex_prefixes or "").replace(prefix_anchor, "").strip()

    # Seed system messages are never stored in state; always injected fresh so they
    # remain at the very start of every LLM call and never appear mid-conversation.
    added_system_messages: list[SystemMessage] = [
        SystemMessage(content=_load_prompt("seed_prompt.txt")),
        SystemMessage(content=_load_prompt("scope_checker_rules.txt")),
        SystemMessage(content=_load_prompt("shex_retriever_rules.txt")),
        SystemMessage(content=_load_prompt("shex_explanation.txt")),
    ]
    if validation_enabled(config):
        added_system_messages.append(
            SystemMessage(content=_load_prompt("validate_sparql_rules.txt"))
        )
    inject_prefix_for_llm = bool(clean_prefixes)

    # Strip all system messages from state history (seeds + any stale prefix messages).
    # Seeds are re-injected fresh above; the current prefix is appended below.
    # This guarantees all SystemMessages appear before any human/AI/tool messages.
    filtered_state_messages = []
    for msg in state["messages"]:
        if isinstance(msg, (tuple, list)) and len(msg) >= 2 and msg[0] == "system":
            continue
        if getattr(msg, "type", "") == "system":
            continue
        filtered_state_messages.append(msg)

    llm_system_messages = list(added_system_messages)
    if inject_prefix_for_llm:
        llm_system_messages.append(
            SystemMessage(content=f"{prefix_anchor}\n{clean_prefixes}")
        )

    # Merge all system messages into one — vLLM (and many small models) only
    # accept a single system message at position 0. Controlled via MERGE_SYSTEM_MESSAGES.
    if MERGE_SYSTEM_MESSAGES and len(llm_system_messages) > 1:
        merged_system_content = "\n\n".join(
            m.content for m in llm_system_messages if isinstance(m.content, str)
        )
        llm_system_messages = [SystemMessage(content=merged_system_content)]

    llm_input = llm_system_messages + filtered_state_messages
    llm_message = runtime_state.llm_with_tools.invoke(llm_input)
    # Only store the LLM response in state — system messages are always rebuilt fresh.
    return {"messages": [llm_message]}


def force_validate(state: State, config: RunnableConfig):
    """Force validation immediately after SPARQL subagent execution."""
    return {
        "messages": [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": f"call_validate_{uuid.uuid4().hex[:8]}",
                        "name": "validate_sparql_tool",
                        # Keep arg present for strict tool schemas; real content still comes from injected state.
                        "args": {"summary": ""},
                        "type": "tool_call",
                    }
                ],
            )
        ]
    }


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialise the LangGraph agent once at startup."""

    # Initialize ChromaDB client and embedding model
    chroma_path = (
        "/data/chroma_db" if os.getenv("LOCAL_MODE", "False") != "True" else "chroma_db"
    )
    runtime_state.chroma_client = chromadb.PersistentClient(path=chroma_path)
    runtime_state.embedding_model = OpenAIEmbeddings(
        model="Qwen/Qwen3-Embedding-0.6B",
        openai_api_base="https://qwen-embedding-route-graphia-app1-staging.apps.bst2.paas.psnc.pl/v1",
        openai_api_key="EMPTY",
    )

    base_url = os.getenv("PSNC_OKD_BASE_URL")
    model = os.getenv("PSNC_OKD_MEDIUM_MODEL")
    api_key = os.getenv("PSNC_OKD_API_KEY")
    fallback_base_url = os.getenv("QUAGGA_OPENROUTER_BASE_URL")
    fallback_api_key = os.getenv("QUAGGA_OPENROUTER_API_KEY")
    fallback_model = os.getenv("QUAGGA_OPENROUTER_MODEL")
    tool_base_url = os.getenv("PSNC_SMALL_TOOL_BASE_URL")
    tool_api_key = os.getenv("PSNC_SMALL_TOOL_API_KEY")
    tool_model = os.getenv("PSNC_SMALL_TOOL_MODEL")
    tool_fallback_base_url = os.getenv("QUAGGA_OPENROUTER_BASE_URL")
    tool_fallback_api_key = os.getenv("QUAGGA_OPENROUTER_API_KEY")
    tool_fallback_model = os.getenv("QUAGGA_OPENROUTER_MODEL")

    # validate_sparql_tool is intentionally excluded from llm_tools — the LLM must never
    # call it directly. It is only invoked by force_validate (graph-enforced) to ensure
    # it always runs AFTER run_sparql_subagent_tool's result is committed to state.
    llm_tools = [
        run_sparql_subagent_tool,
        describe_knowledge_graphs_tool,
        scope_checker_tool,
    ]
    all_tools = [
        run_sparql_subagent_tool,
        validate_sparql_tool,
        describe_knowledge_graphs_tool,
        scope_checker_tool,
    ]

    # TODO: Uncomment this when MCP is more stable from the GoTriple side
    # mcp_server_url = get_mcp_server_url()
    # if mcp_server_url:
    #     mcp_tools = await initialize_mcp_tools(mcp_server_url)
    #     if mcp_tools:
    #         llm_tools = llm_tools + mcp_tools
    #         all_tools = all_tools + mcp_tools
    #         logger.info(f"Added {len(mcp_tools)} MCP tools to agent")

    startup_llm, is_healthy, reason = await build_llm_from_health(
        base_url=base_url,
        api_key=api_key,
        model_name=model,
        fallback_base_url=fallback_base_url,
        fallback_api_key=fallback_api_key,
        fallback_model_name=fallback_model,
        temperature=0.1,
        top_p=0.9,
    )
    update_runtime_llm(runtime_state, startup_llm, llm_tools)
    if is_healthy:
        logger.info("Primary model healthy at startup")
    else:
        logger.warning(f"Primary model unhealthy at startup ({reason}), using fallback")

    tool_client, active_tool_model, tool_is_healthy, tool_reason = (
        await build_tool_client_from_health(
            base_url=tool_base_url,
            api_key=tool_api_key,
            model_name=tool_model,
            fallback_base_url=tool_fallback_base_url,
            fallback_api_key=tool_fallback_api_key,
            fallback_model_name=tool_fallback_model,
        )
    )
    update_runtime_tool_client(runtime_state, tool_client, active_tool_model)
    if tool_is_healthy:
        logger.info("Primary tool model healthy at startup")
    else:
        logger.warning(
            "Primary tool model unhealthy at startup (%s), using fallback", tool_reason
        )
    # runtime_state.scope_graph = scope_subgraph()

    graph_builder = StateGraph(State)
    # graph_builder.add_node("scope_subgraph", scope_subgraph())
    graph_builder.add_node("sparql_chat_agent", sparql_chat)
    graph_builder.add_node("force_validate", force_validate)

    tool_node = ToolNode(tools=all_tools)
    graph_builder.add_node("tools", tool_node)

    # graph_builder.add_edge(START, "scope_subgraph")
    # graph_builder.add_edge("scope_subgraph", "sparql_chat_agent")
    graph_builder.add_conditional_edges("sparql_chat_agent", tools_condition)
    graph_builder.add_conditional_edges("tools", _after_tool)
    graph_builder.add_edge("force_validate", "tools")

    graph_builder.set_entry_point("sparql_chat_agent")
    await runtime_state.pool.open()
    await runtime_state.checkpointer.setup()
    runtime_state.graph = graph_builder.compile(checkpointer=runtime_state.checkpointer)
    health_check_task = asyncio.create_task(
        periodic_health_check(
            base_url=base_url,
            api_key=api_key,
            model_name=model,
            fallback_base_url=fallback_base_url,
            fallback_api_key=fallback_api_key,
            fallback_model_name=fallback_model,
            temperature=0.1,
            top_p=0.9,
            runtime_state=runtime_state,
            llm_tools=llm_tools,
            interval=120,
        )
    )
    tool_health_check_task = asyncio.create_task(
        periodic_tool_health_check(
            base_url=tool_base_url,
            api_key=tool_api_key,
            model_name=tool_model,
            fallback_base_url=tool_fallback_base_url,
            fallback_api_key=tool_fallback_api_key,
            fallback_model_name=tool_fallback_model,
            runtime_state=runtime_state,
            interval=120,
        )
    )

    logger.info("Quagga SPARQL agent is ready")

    try:
        # application is running
        yield
    finally:
        logger.info("Shutting down Quagga SPARQL Agent API")
        await runtime_state.pool.close()
        health_check_task.cancel()
        tool_health_check_task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await health_check_task
        with contextlib.suppress(asyncio.CancelledError):
            await tool_health_check_task
        await shutdown_mcp_client()
        logger.info("Shutted down Quagga SPARQL Agent API")


app = FastAPI(
    title="Quagga SPARQL Agent API",
    description="OpenAI-compatible API wrapping the LangGraph ShEx-based SPARQL agent",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/v1/models")
async def list_models():
    """Return the list of available models (single agent model)."""
    return {
        "object": "list",
        "data": [
            {
                "id": MODEL_ID,
                "object": "model",
                "created": int(time.time()),
                "owned_by": "Odoma",
            }
        ],
    }


@app.post("/v1/chat/completions")
async def chat_completions(request: Request):
    """
    Handle a chat completion request.

    Supports both streaming (``stream: true``) and non-streaming modes,
    matching the OpenAI Chat Completions API contract expected by OpenWebUI.
    """
    try:
        body = await request.json()
    except Exception:
        return JSONResponse(
            status_code=400,
            content=_make_openai_error("Invalid JSON body.", "invalid_request_error"),
        )

    try:
        messages = _extract_messages(body)
        stream = body.get("stream", False)
        verbose_progress = body.get("verbose_progress", False)
        if not isinstance(verbose_progress, bool):
            return JSONResponse(
                status_code=400,
                content=_make_openai_error(
                    "verbose_progress must be a boolean", "invalid_request_error"
                ),
            )
        last_message = messages[-1][1] if messages else ""
        internal_task = isinstance(last_message, str) and is_openwebui_internal(
            last_message
        )

        # Use a stable thread_id per conversation when provided, else throw an error as it should come from OpenWebUI.
        thread_id = body.get("chat_id", None)
        if not internal_task and thread_id is None:
            raise ValueError("chat_id is required")

        # OpenWebUI sends internal metadata requests (title/tags/follow-ups)
        # as regular chat completions. Handle them directly to avoid running scope/tools.
        if internal_task and not stream and runtime_state.llm is not None:
            sys_msgs = [
                m
                for m in messages
                if isinstance(m, (tuple, list)) and len(m) >= 2 and m[0] == "system"
            ]
            other_msgs = [
                m
                for m in messages
                if not (
                    isinstance(m, (tuple, list)) and len(m) >= 2 and m[0] == "system"
                )
            ]
            ordered_messages = sys_msgs + other_msgs
            response = await asyncio.to_thread(
                lambda: runtime_state.llm.invoke(ordered_messages)
            )
            content = _message_content_to_text(getattr(response, "content", ""))
            return JSONResponse(_make_chat_completion(content))

        # Optional per-request switch; validation is on unless explicitly false.
        validate_sparql = body.get("validate_sparql", True)
        if not isinstance(validate_sparql, bool):
            raise ValueError("validate_sparql must be a boolean")

        if stream:
            return StreamingResponse(
                _stream_agent(
                    messages,
                    thread_id,
                    validate_sparql,
                    verbose_progress=verbose_progress,
                ),
                media_type="text/event-stream",
                headers={
                    "Cache-Control": "no-cache",
                    "Connection": "keep-alive",
                    "X-Accel-Buffering": "no",
                },
            )

        content = await _run_agent(messages, thread_id, validate_sparql)
        return JSONResponse(_make_chat_completion(content))
    except Exception as exc:
        logger.exception("chat_completions failed")
        return JSONResponse(
            status_code=500,
            content=_make_openai_error(str(exc), "internal_server_error"),
        )


@app.get("/health")
async def health():
    return {"status": "Agent is functioning"}


@app.get("/get_chat_by_id")
async def get_chat_by_id(chat_id: str):
    if runtime_state.graph is None:
        return JSONResponse(
            status_code=500,
            content={"error": "runtime_state.graph is not initialized"},
        )

    config = {"configurable": {"thread_id": chat_id}}

    try:
        snaps = [s async for s in runtime_state.graph.aget_state_history(config)]
    except Exception as exc:
        logger.exception("get_chat_by_id failed while reading state history")
        return JSONResponse(
            status_code=500,
            content={"error": str(exc)},
        )

    snaps.reverse()
    openai_messages = []
    seen_keys = set()

    for snap in snaps:
        values = snap.values or {}
        messages = values.get("messages", [])

        for msg in messages:
            message_content = getattr(msg, "content", "")
            if_it_follow_up_or_tags = check_for_follow_up_and_tags(message_content)
            if isinstance(message_content, str) and (
                is_openwebui_internal(message_content) or if_it_follow_up_or_tags
            ):
                continue

            key = (
                type(msg).__name__,
                getattr(msg, "id", None),
                getattr(msg, "tool_call_id", None),
                str(message_content)[:200],
            )
            if key in seen_keys:
                continue
            seen_keys.add(key)

            if isinstance(msg, HumanMessage):
                openai_messages.append(
                    {
                        "role": "user",
                        "content": message_content,
                    }
                )
            elif isinstance(msg, SystemMessage):
                openai_messages.append(
                    {
                        "role": "system",
                        "content": message_content,
                    }
                )
            elif isinstance(msg, AIMessage):
                assistant = {
                    "role": "assistant",
                    "content": message_content,
                }
                tool_calls = getattr(msg, "tool_calls", None) or []
                if tool_calls:
                    assistant["tool_calls"] = []
                    for tc in tool_calls:
                        assistant["tool_calls"].append(
                            {
                                "id": tc.get("id"),
                                "type": "function",
                                "function": {
                                    "name": _TOOL_DISPLAY_NAMES.get(
                                        tc.get("name"), tc.get("name")
                                    ),
                                    "arguments": json.dumps(
                                        tc.get("args", {}), ensure_ascii=False
                                    ),
                                },
                            }
                        )
                openai_messages.append(assistant)
            elif isinstance(msg, ToolMessage):
                openai_messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": getattr(msg, "tool_call_id", None),
                        "content": message_content,
                    }
                )

    return {"chat_id": chat_id, "messages": openai_messages}
