import asyncio
import json

import httpx

from voiceagent.analysis.judge import MAX_REFERENCE_CHARS, judge_answer


def _client(handler):
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


def test_long_reference_is_truncated():
    seen = {}

    def handler(request):
        seen["user"] = json.loads(request.content)["messages"][1]["content"]
        return httpx.Response(200, json={"choices": [{"message": {"content": '{"verdict": "correct"}'}}]})

    async def go():
        async with _client(handler) as http:
            return await judge_answer(http, "http://x", "m", "q", "r" * (3 * MAX_REFERENCE_CHARS), "a")

    assert asyncio.run(go())["verdict"] == "correct"
    assert "[reference truncated]" in seen["user"]
    assert len(seen["user"]) < MAX_REFERENCE_CHARS + 200


def test_rejected_request_gives_no_verdict_instead_of_crashing():
    async def go():
        async with _client(lambda r: httpx.Response(400, text="too long")) as http:
            return await judge_answer(http, "http://x", "m", "q", "ref", "a")

    assert asyncio.run(go())["verdict"] is None
