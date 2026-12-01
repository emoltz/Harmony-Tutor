"""Tests for ai_connect.py — provider configs and the _build_llm factory."""

import sys
from unittest.mock import MagicMock, patch

import pytest

from ai_connect import (
    AnthropicConfig,
    OpenAIConfig,
    OpenRouterConfig,
    _build_llm,
)

# ── _build_llm factory ────────────────────────────────────────────────────────


class TestBuildLlm:
    def test_anthropic_config_returns_chat_anthropic(self):
        mock_cls = MagicMock()
        with patch.dict(
            sys.modules, {"langchain_anthropic": MagicMock(ChatAnthropic=mock_cls)}
        ):
            result = _build_llm(AnthropicConfig(api_key="fake-key"))
        mock_cls.assert_called_once()
        assert result is mock_cls.return_value

    def test_openai_config_returns_chat_openai(self):
        mock_cls = MagicMock()
        with patch.dict(
            sys.modules, {"langchain_openai": MagicMock(ChatOpenAI=mock_cls)}
        ):
            result = _build_llm(OpenAIConfig(api_key="fake-key"))
        mock_cls.assert_called_once()
        assert result is mock_cls.return_value

    def test_openrouter_config_returns_chat_openrouter(self):
        mock_cls = MagicMock()
        with patch.dict(
            sys.modules, {"langchain_openrouter": MagicMock(ChatOpenRouter=mock_cls)}
        ):
            result = _build_llm(OpenRouterConfig(api_key="fake-key"))
        mock_cls.assert_called_once()
        assert result is mock_cls.return_value

    def test_openrouter_passes_model_and_key(self):
        mock_cls = MagicMock()
        with patch.dict(
            sys.modules, {"langchain_openrouter": MagicMock(ChatOpenRouter=mock_cls)}
        ):
            _build_llm(OpenRouterConfig(api_key="k", model="google/some-model"))
        _, kwargs = mock_cls.call_args
        assert kwargs["model"] == "google/some-model"
        assert kwargs["openrouter_api_key"] == "k"

    def test_unsupported_config_raises_type_error(self):
        with pytest.raises(TypeError):
            _build_llm("not-a-config")


# ── Config dataclasses ────────────────────────────────────────────────────────


class TestConfigDefaults:
    def test_anthropic_default_model(self):
        c = AnthropicConfig(api_key="k")
        assert "claude" in c.model.lower()

    def test_openai_default_model(self):
        c = OpenAIConfig(api_key="k")
        assert c.model.startswith("gpt-")

    def test_openrouter_default_model_is_provider_prefixed(self):
        c = OpenRouterConfig(api_key="k")
        assert "/" in c.model

    def test_anthropic_reads_key_from_env(self, monkeypatch):
        monkeypatch.setenv("ANTHROPIC_API_KEY", "env-ant-key")
        c = AnthropicConfig()
        assert c.api_key == "env-ant-key"

    def test_openai_reads_key_from_env(self, monkeypatch):
        monkeypatch.setenv("OPENAI_API_KEY", "env-oai-key")
        c = OpenAIConfig()
        assert c.api_key == "env-oai-key"

    def test_openrouter_reads_key_from_env(self, monkeypatch):
        monkeypatch.setenv("OPENROUTER_API_KEY", "env-or-key")
        c = OpenRouterConfig()
        assert c.api_key == "env-or-key"

    def test_explicit_key_overrides_env(self, monkeypatch):
        monkeypatch.setenv("ANTHROPIC_API_KEY", "env-key")
        c = AnthropicConfig(api_key="explicit-key")
        assert c.api_key == "explicit-key"
