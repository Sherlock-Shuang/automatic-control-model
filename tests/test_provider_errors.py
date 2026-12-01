"""Provider failures are classified without reflecting potentially secret text."""

import httpx
from openai import APIConnectionError, BadRequestError
import pytest

from backend.services.provider_errors import provider_error_hint


SENSITIVE = "sk-synthetic-private https://private.invalid/path?token=secret"


def provider_error(body, status=400):
    error = RuntimeError(SENSITIVE)
    error.body = body
    error.status_code = status
    return error


@pytest.mark.parametrize("wrapped", [True, False])
def test_actual_sdk_arrearage_response_is_explained_without_echoing_provider_text(wrapped):
    payload = {"code": "Arrearage", "message": SENSITIVE, "param": None,
               "type": "invalid_request_error"}
    error = BadRequestError(
        SENSITIVE,
        response=httpx.Response(400, request=httpx.Request("POST", "https://private.invalid")),
        body={"error": payload} if wrapped else payload,
    )
    hint = provider_error_hint(error)
    assert hint == "模型服务账户欠费或额度状态异常，请检查账户后重试。"
    assert "sk-" not in hint and "https://" not in hint and "secret" not in hint


@pytest.mark.parametrize("code,status,expected", [
    ("InvalidApiKey", 400, "身份验证失败"),
    ("invalid_api_key", 400, "身份验证失败"),
    (None, 401, "身份验证失败"),
    ("model_not_found", 404, "核对模型名称"),
    (None, 429, "请求受限"),
    ("Arrearage", 429, "账户欠费"),
])
def test_only_known_structured_codes_and_statuses_get_fixed_hints(code, status, expected):
    hint = provider_error_hint(provider_error({"code": code, "message": SENSITIVE}, status))
    assert expected in hint
    assert "sk-" not in hint and "https://" not in hint and "secret" not in hint


@pytest.mark.parametrize("error", [
    TimeoutError(SENSITIVE),
    ConnectionError(SENSITIVE),
    httpx.ConnectError(SENSITIVE),
    APIConnectionError(message=SENSITIVE, request=httpx.Request("POST", "https://private.invalid")),
])
def test_network_error_messages_and_request_urls_are_not_exposed(error):
    assert provider_error_hint(error) == "模型服务连接失败或超时，请检查网络后重试。"


@pytest.mark.parametrize("body", [
    None,
    "Arrearage " + SENSITIVE,
    {"code": "unknown", "message": "Arrearage " + SENSITIVE},
    {"code": SENSITIVE},
    {"error": {"code": ["Arrearage"], "message": SENSITIVE}},
])
def test_unknown_or_malformed_error_keeps_callers_generic_fallback(body):
    assert provider_error_hint(provider_error(body)) is None


def test_exception_text_is_never_parsed_for_billing_codes():
    assert provider_error_hint(RuntimeError("Arrearage " + SENSITIVE)) is None
