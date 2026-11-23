import uvicorn

from voiceagent.clients import KEEPALIVE_EXPIRY_S, make_http


def test_idle_connections_expire_before_the_server_closes_them():
    # A request on a connection the server is closing fails with an empty httpx.ReadError.
    # Our servers and vLLM run uvicorn, so the client must drop idle connections sooner.
    server_keep_alive = uvicorn.Config(app=None).timeout_keep_alive
    assert KEEPALIVE_EXPIRY_S < server_keep_alive
    pool = make_http(10)._transport._pool
    assert pool._keepalive_expiry == KEEPALIVE_EXPIRY_S
