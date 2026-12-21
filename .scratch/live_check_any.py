"""Live check: AnthropicLlm with FunctionCallingConfig(mode=ANY) and a real tool.

Run from an ADK checkout's venv with ANTHROPIC_API_KEY set:
  python live_check_any.py <label>
Each call has a 60 s client timeout and no retries. Prints one line per case.
"""
import asyncio, sys
from anthropic import AsyncAnthropic, BadRequestError
from pydantic import BaseModel
from google.genai import types
from google.adk.models.anthropic_llm import AnthropicLlm
from google.adk.models.llm_request import LlmRequest

MODELS = ["claude-sonnet-5-5", "claude-opus-5-5", "claude-haiku-5-5"]

WEATHER = types.FunctionDeclaration(
    name="get_weather",
    description="Current weather for a city.",
    parameters_json_schema={"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
)
TIME = types.FunctionDeclaration(
    name="get_time",
    description="Current local time for a city.",
    parameters_json_schema={"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
)


class Answer(BaseModel):
  city: str
  summary: str


CASES = {
    # mode ANY, one allowed name -> tool_choice {"type":"tool"}
    "any_one_name": dict(tools=[WEATHER], allowed=["get_weather"], schema=None),
    # mode ANY, no names, two tools -> tool_choice {"type":"any"}
    "any_two_tools": dict(tools=[WEATHER, TIME], allowed=None, schema=None),
    # mode ANY + real tool + output schema
    "any_with_schema": dict(tools=[WEATHER], allowed=None, schema=Answer),
}


async def one(model, case, stream):
  c = CASES[case]
  llm = AnthropicLlm(model=model, max_tokens=1024, client=AsyncAnthropic(timeout=60, max_retries=0))
  cfg = types.GenerateContentConfig(
      tools=[types.Tool(function_declarations=c["tools"])],
      tool_config=types.ToolConfig(function_calling_config=types.FunctionCallingConfig(
          mode=types.FunctionCallingConfigMode.ANY, allowed_function_names=c["allowed"])),
      response_schema=c["schema"],
  )
  req = LlmRequest(model=model, config=cfg, contents=[types.Content(
      role="user", parts=[types.Part.from_text(text="What is the weather in Cairo?")])])
  try:
    final = None
    async for r in llm.generate_content_async(req, stream=stream):
      if not r.partial:
        final = r
    calls = [p.function_call.name for p in final.content.parts if p.function_call]
    return ("CALLED " + ",".join(calls)) if calls else "NO_CALL", ""
  except BadRequestError as e:
    return "HTTP400", str(e)[:160]
  except Exception as e:
    return type(e).__name__, str(e)[:160]


async def main():
  label = sys.argv[1]
  for model in MODELS:
    for case in CASES:
      for stream in (False, True):
        status, detail = await one(model, case, stream)
        print(f"{label}\t{model}\t{case}\tstream={stream}\t{status}\t{detail}")

asyncio.run(main())
