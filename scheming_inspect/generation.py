"""How judge, interrogator and follow-up calls are made: once, uncached, without tools."""

from inspect_ai.model import GenerateConfig, ModelOutput


def one_shot(max_tokens: int, **settings) -> GenerateConfig:
    return GenerateConfig(max_tokens=max_tokens, cache=False, max_retries=0, timeout=90, **settings)


def finished_normally(output: ModelOutput) -> bool:
    return output.stop_reason == "stop" and not output.message.tool_calls
