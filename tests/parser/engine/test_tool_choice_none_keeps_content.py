# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Regression coverage for issue #74696.

When tool calls are not returned, engine-based parsers must not consume the
tool-call markup out of the generated text. It should be returned as content,
matching the behavior of legacy parsers, in both streaming and batch mode.
"""

from __future__ import annotations

import pytest

from tests.parser.engine.replay_harness import make_mock_tokenizer
from tests.parser.engine.trace_builder import build_samples
from vllm.entrypoints.openai.chat_completion.message_assembly import (
    assemble_chat_message_fields,
)
from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.entrypoints.openai.chat_completion.stream_processor import (
    ChatStreamProcessor,
)
from vllm.parser.parser_manager import ParserManager

ENGINE_PARSERS = {"glm47": "glm47_moe", "deepseek_v41": "deepseek_v41"}
SAMPLE_SCENARIOS = ("think-content-tool", "tool-only")
NO_TOOL_CALL_CASES = [
    ("none-with-tools", True, "none"),
    ("null-no-tools", False, None),
]


def _parser_cls(name: str, tokenizer):
    return ParserManager.get_parser(
        tool_parser_name=name,
        reasoning_parser_name=name,
        enable_auto_tools=True,
        tokenizer=tokenizer,
        model_name="m",
    )


def _request(tools: list | None, tool_choice) -> ChatCompletionRequest:
    request = ChatCompletionRequest(
        model="m",
        messages=[{"role": "user", "content": "hi"}],
        tools=tools,
    )
    # Bypass the API-level validator so the parser sees the raw value.
    request.tool_choice = tool_choice
    return request


def _sample(engine_family: str, scenario: str):
    return next(
        sample
        for sample in build_samples(engine_family)
        if sample.id.endswith(f"-{scenario}")
    )


def _after_reasoning(parser, sample) -> str:
    """Raw generated text after reasoning, with tool markup intact."""
    cfg = parser._tool_parser._parser_engine.parser_engine_config
    full_text = "".join(text for _, text in sample.tokens)
    reasoning = sample.expected_reasoning or ""
    think_end = cfg.terminal_literal("THINK_END") or ""
    index = full_text.find(reasoning)
    text = full_text[index + len(reasoning) :] if index >= 0 else full_text
    if think_end:
        pos = text.find(think_end)
        if pos >= 0:
            text = text[pos + len(think_end) :]
    return text


def _batch(request, parser_cls, tokenizer, sample):
    parser = parser_cls(tokenizer, request.tools, chat_template_kwargs={})
    full_text = "".join(text for _, text in sample.tokens)
    token_ids = [token_id for token_id, _ in sample.tokens]
    reasoning, content, tool_calls = parser.parse(
        full_text,
        request,
        enable_auto_tools=True,
        model_output_token_ids=token_ids,
    )
    return assemble_chat_message_fields(
        request,
        reasoning,
        content,
        tool_calls,
        enable_auto_tools=True,
        parser_cls=parser_cls,
    )


def _stream(request, parser_cls, tokenizer, sample, tokens=None):
    tokens = tokens if tokens is not None else sample.tokens
    parser = parser_cls(tokenizer, request.tools, chat_template_kwargs={})
    processor = ChatStreamProcessor(
        request,
        parser,
        enable_auto_tools=True,
        parser_cls=parser_cls,
    )
    content = ""
    tool_deltas = 0
    for index, (token_id, text) in enumerate(tokens):
        step = processor.step(
            text,
            [token_id],
            "length" if index == len(tokens) - 1 else None,
            (sample.prompt_token_ids or []) if index == 0 else None,
        )
        if step.delta is not None:
            content += step.delta.content or ""
            tool_deltas += len(step.delta.tool_calls or [])
    return content, tool_deltas


@pytest.mark.parametrize("parser_name", list(ENGINE_PARSERS))
@pytest.mark.parametrize("scenario", SAMPLE_SCENARIOS)
@pytest.mark.parametrize("label,with_tools,tool_choice", NO_TOOL_CALL_CASES)
def test_tool_choice_none_preserves_text_in_batch(
    parser_name, scenario, label, with_tools, tool_choice
):
    sample = _sample(ENGINE_PARSERS[parser_name], scenario)
    tokenizer = make_mock_tokenizer(sample)
    parser_cls = _parser_cls(parser_name, tokenizer)
    tools = sample.tools if with_tools else None
    request = _request(tools, tool_choice)
    parser = parser_cls(tokenizer, tools, chat_template_kwargs={})

    fields = _batch(request, parser_cls, tokenizer, sample)

    assert fields.tool_calls == []
    assert fields.content == _after_reasoning(parser, sample)


@pytest.mark.parametrize("parser_name", list(ENGINE_PARSERS))
@pytest.mark.parametrize("scenario", SAMPLE_SCENARIOS)
@pytest.mark.parametrize("label,with_tools,tool_choice", NO_TOOL_CALL_CASES)
def test_tool_choice_none_preserves_text_in_stream(
    parser_name, scenario, label, with_tools, tool_choice
):
    sample = _sample(ENGINE_PARSERS[parser_name], scenario)
    tokenizer = make_mock_tokenizer(sample)
    parser_cls = _parser_cls(parser_name, tokenizer)
    tools = sample.tools if with_tools else None
    request = _request(tools, tool_choice)
    parser = parser_cls(tokenizer, tools, chat_template_kwargs={})

    content, tool_deltas = _stream(request, parser_cls, tokenizer, sample)

    assert tool_deltas == 0
    assert content == _after_reasoning(parser, sample)


@pytest.mark.parametrize("parser_name", list(ENGINE_PARSERS))
@pytest.mark.parametrize("scenario", SAMPLE_SCENARIOS)
def test_auto_tool_choice_still_extracts(parser_name, scenario):
    sample = _sample(ENGINE_PARSERS[parser_name], scenario)
    tokenizer = make_mock_tokenizer(sample)
    parser_cls = _parser_cls(parser_name, tokenizer)
    request = _request(sample.tools, "auto")

    fields = _batch(request, parser_cls, tokenizer, sample)
    assert [call.function.name for call in fields.tool_calls] == [
        call["name"] for call in sample.expected_tool_calls
    ]

    _content, tool_deltas = _stream(request, parser_cls, tokenizer, sample)
    assert tool_deltas > 0


@pytest.mark.parametrize("parser_name", list(ENGINE_PARSERS))
def test_truncated_tool_call_text_is_not_dropped(parser_name):
    sample = _sample(ENGINE_PARSERS[parser_name], "tool-only")
    tokenizer = make_mock_tokenizer(sample)
    parser_cls = _parser_cls(parser_name, tokenizer)
    request = _request(sample.tools, "none")

    tokens = sample.tokens[: len(sample.tokens) // 2]
    content, tool_deltas = _stream(
        request, parser_cls, tokenizer, sample, tokens=tokens
    )

    parser = parser_cls(tokenizer, request.tools, chat_template_kwargs={})
    expected_prefix = "".join(text for _, text in tokens)
    think_end = (
        parser._tool_parser._parser_engine.parser_engine_config.terminal_literal(
            "THINK_END"
        )
        or ""
    )
    if think_end and expected_prefix.startswith(think_end):
        expected_prefix = expected_prefix[len(think_end) :]

    assert tool_deltas == 0
    assert content == expected_prefix
