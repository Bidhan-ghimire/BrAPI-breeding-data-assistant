"""Sol exercises the installed async OpenAI SDK against a local mock transport."""

from contextlib import asynccontextmanager
import json
from types import SimpleNamespace

import anyio
import httpx
from openai import AsyncOpenAI
import pytest

from brapi_assistant import llm


def settings(**updates):
    # The Space can retain the previous model and unsupported Chat parameters.
    env = {"PART2_IGNORE_DOTENV": "true", "LLM_BASE_URL": "https://api.openai.com/v1",
           "LLM_ALLOW_REMOTE": "true", "LLM_MODEL": "gpt-6-luna",
           "LLM_REASONING_EFFORT": "none", "LLM_REPLY_LIMIT_PARAM": "max_completion_tokens"}
    return llm.load_llm_settings(environ={**env, **updates})


def message(text, phase="final_answer"):
    return {"type": "message", "id": "msg_1", "role": "assistant", "phase": phase, "status": "completed",
            "content": [{"type": "output_text", "text": text, "annotations": []}]}


def call():
    return {"type": "function_call", "call_id": "call_2", "id": "fc_1", "status": "completed",
            "name": "add", "arguments": '{"a":2,"b":3}'}


def response(*items, **overrides):
    return {"id": "resp_1", "object": "response", "created_at": 1, "model": "gpt-6.2-sol",
            "output": items, "status": "completed", "error": None, "parallel_tool_calls": True,
            "tools": [], "tool_choice": "auto", "usage": {
                "input_tokens": 100, "input_tokens_details": {"cached_tokens": 40, "cache_write_tokens": 10},
                "output_tokens": 20, "output_tokens_details": {"reasoning_tokens": 12}, "total_tokens": 120},
            **overrides}


@asynccontextmanager
async def client_for(replies, sent):
    def handle(req):
        assert req.url.path == "/v1/responses"
        sent.append(json.loads(req.content))
        return httpx.Response(200, json=replies.pop(0))

    client = llm.make_model_client(settings(SPACE_ID="owner/space"))
    http = httpx.AsyncClient(transport=httpx.MockTransport(handle))
    async with AsyncOpenAI(api_key="synthetic", base_url="https://api.openai.com/v1",
                           max_retries=0, http_client=http) as sdk:
        client._client = sdk
        yield client


def test_sol_settings_keep_the_remote_guard_and_local_endpoint():
    with pytest.raises(llm.LlmConfigError, match="refused"):
        settings(LLM_ALLOW_REMOTE="false")
    for config in (settings(), settings(LLM_MODEL=""), settings(SPACE_ID="owner/space"),
                   settings(LLM_MODEL="gpt-6.2-sol", LLM_REASONING_EFFORT="low")):
        assert config.model == "gpt-6.2-sol"
        assert config.reply_limit_param == "max_output_tokens"
        assert config.reasoning_effort == "medium"
    assert settings(LLM_MODEL="local", LLM_BASE_URL="http://localhost:11434/v1").model == "local"


def test_all_roles_use_sol_even_without_tools():
    sent = []

    async def exercise():
        roles = ["front_door", "coordinator", "coordinator_next", "retriever", "analyst"]
        async with client_for([response(message("ok")) for _ in roles], sent) as model:
            for role in roles:
                reply = await llm.for_role(model, role).complete(
                    [{"role": "system", "content": "Role"}, {"role": "user", "content": "Hi"}], [], max_tokens=512)
                assert reply.content == "ok" and reply.finish_reason == "stop"
                assert reply.usage.total_tokens == 120
                assert reply.usage_detail == {"input_tokens": 50, "cache_read_input_tokens": 40,
                                              "cache_creation_input_tokens": 10, "output_tokens": 20}

    anyio.run(exercise)
    assert len(sent) == 5
    for payload in sent:
        assert payload["model"] == "gpt-6.2-sol" and payload["reasoning"] == {"effort": "medium"}
        assert payload["store"] is False and payload["max_output_tokens"] == 512
        assert not {"messages", "tools", "max_tokens", "max_completion_tokens", "reasoning_effort"} & payload.keys()


def test_sol_calls_the_validated_tool_and_replays_only_within_the_same_turn(tmp_path):
    sent, tools = [], llm.SmokeTools()
    reasoning = {"type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": "opaque-synthetic-value"}
    preamble = message("Checking the calculation.", "commentary")
    output = [reasoning, preamble, call()]
    final = message('{"status":"completed","payload":{"answer":5}}')

    async def exercise():
        async with client_for([response(*output), response(final)], sent) as client:
            return await llm.run_agent_loop(
                client, tools, agent_name="analyst", system_prompt=llm.SMOKE_SYSTEM, user_message=llm.SMOKE_QUESTION,
                budget=llm.Budget(), log_dir=tmp_path, run_id="sol_add", model_requested=llm.SOL_MODEL)

    result = anyio.run(exercise)
    assert result.status == "completed" and result.payload == {"answer": 5}
    assert result.usage.total_tokens == 240 and result.model_reported == llm.SOL_MODEL
    assert tools.calls == [{"name": "add", "args": {"a": 2, "b": 3}}]
    assert len(sent) == 2
    spec = sent[0]["tools"][0]
    assert spec["name"] == "add" and spec["type"] == "function" and spec["strict"] is False
    assert spec["parameters"] == llm.SmokeTools.SCHEMA["inputSchema"]
    assert sent[1]["input"][2:-1] == output
    returned = sent[1]["input"][-1]
    assert returned["type"] == "function_call_output" and returned["call_id"] == "call_2"
    assert "5" in returned["output"]
    assert "opaque-synthetic-value" not in (tmp_path / result.log_path).read_text(encoding="utf-8")
    assert "opaque-synthetic-value" not in result.model_dump_json()


@pytest.mark.parametrize("body,expected", [
    (response(call(), status="incomplete", incomplete_details={"reason": "max_output_tokens"}), "incomplete"),
    (response(call(), status="incomplete", incomplete_details={"reason": "content_filter"}), "blocked"),
    (response({**message(""), "content": [{"type": "refusal", "refusal": "Declined"}]}, call()), "blocked"),
    (response(call(), call()), "failed"),
    (response(call(), status="failed"), "failed"),
    (response(message("working", "commentary")), "failed"),
])
def test_partial_failed_or_refused_outputs_never_run_a_tool(tmp_path, body, expected):
    tools = llm.SmokeTools()

    async def exercise():
        async with client_for([body], []) as client:
            return await llm.run_agent_loop(
                client, tools, agent_name="retriever", system_prompt=llm.SMOKE_SYSTEM, user_message=llm.SMOKE_QUESTION,
                budget=llm.Budget(), log_dir=tmp_path, run_id="sol_refused", model_requested=llm.SOL_MODEL)

    assert anyio.run(exercise).status == expected
    assert not tools.calls


def test_unreported_or_inconsistent_usage_stays_unknown():
    assert llm._sol_usage(None) == (None, None)
    assert llm._sol_usage(SimpleNamespace(input_tokens=4, output_tokens=4, total_tokens=0)) == (None, None)
