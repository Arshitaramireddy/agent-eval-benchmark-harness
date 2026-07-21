"""
agent.py

The support agent itself: an LLM that can call three tools
(check_booking_status, cancel_booking, search_policy) to answer customer
questions, using OpenAI's native tool-calling API.

HOW TOOL CALLING WORKS (conceptually, before the code):
  1. We describe each tool to the model up front: its name, what it
     does, and what arguments it takes (as a JSON schema).
  2. We send the model the conversation so far.
  3. The model can respond in one of two ways: (a) a normal text reply,
     or (b) a request to call one or more tools with specific arguments.
  4. If it requests a tool call, WE run the actual Python function
     (the model never executes code itself), then send the result back
     to the model as part of the conversation.
  5. The model then sees that tool result and produces its final text
     reply to the customer.

This is a loop, not a single call, because a question might require
multiple tool calls in sequence (e.g. look up a booking, THEN cancel it).
"""

import json
import os
from openai import OpenAI
from dotenv import load_dotenv

from mock_bookings import check_booking_status, cancel_booking
from rag_retrieval import search_policy
from db import log_conversation
from feedback import build_failure_summary

load_dotenv()

DEFAULT_MODEL = "gpt-4o-mini"

SYSTEM_PROMPT = (
    "You are a helpful customer support agent for a travel booking company. "
    "You can look up booking status, cancel bookings, and search company "
    "policy documents to answer questions accurately. "
    "Always use the search_policy tool before answering any question about "
    "refunds, cancellations, baggage, fees, or other policies — do not "
    "answer policy questions from memory, since your training data may be "
    "wrong or outdated for this specific company's rules. "
    "If search_policy returns no relevant results, tell the customer you "
    "don't have information on that topic rather than guessing. "
    "Be concise and professional."
)

# Tool schemas — this is the JSON format OpenAI's API expects, describing
# each tool's name, purpose, and parameters so the model can decide when
# and how to call them.
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "check_booking_status",
            "description": "Look up the current status and details of a booking by its reference code.",
            "parameters": {
                "type": "object",
                "properties": {
                    "booking_ref": {
                        "type": "string",
                        "description": "The booking reference code, e.g. 'BK1001'.",
                    }
                },
                "required": ["booking_ref"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "cancel_booking",
            "description": "Cancel a booking by its reference code.",
            "parameters": {
                "type": "object",
                "properties": {
                    "booking_ref": {
                        "type": "string",
                        "description": "The booking reference code to cancel, e.g. 'BK1001'.",
                    }
                },
                "required": ["booking_ref"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_policy",
            "description": (
                "Search company policy documents (refunds, cancellations, "
                "baggage, fees, etc.) for information relevant to a customer "
                "question. Always use this before answering policy questions."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The customer's question, used to search policy docs semantically.",
                    }
                },
                "required": ["query"],
            },
        },
    },
]

# Maps tool names (as strings, which is what the API sends back) to the
# actual Python functions that implement them.
TOOL_FUNCTIONS = {
    "check_booking_status": check_booking_status,
    "cancel_booking": cancel_booking,
    "search_policy": search_policy,
}

MAX_TOOL_ITERATIONS = 5  # safety cap: stop if the model keeps calling tools without answering


def _get_client() -> OpenAI:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("OPENAI_API_KEY not found. Check your .env file.")
    return OpenAI(api_key=api_key)


def _execute_tool_call(tool_call, tool_functions: dict) -> str:
    function_name = tool_call.function.name
    arguments = json.loads(tool_call.function.arguments)
    """
    Given a single tool call requested by the model, run the actual
    Python function and return its result as a JSON string (the format
    tool results need to be sent back to the API in).
    """

    if function_name not in tool_functions:
        return json.dumps({"error": f"Unknown tool: {function_name}"})

    tool_function = tool_functions[function_name]
    result = tool_function(**arguments)
    return json.dumps(result)


def run_agent(
    user_message: str,
    conversation_history: list[dict] | None = None,
    model: str = DEFAULT_MODEL,
    config_label: str = "default",
    include_rag: bool = True,
) -> dict:
    """
    Run the agent on a single user message, given optional prior
    conversation history (for multi-turn conversations).

    Returns a dict with:
      - "reply": the agent's final text response to the customer
      - "tool_calls": a list of every tool call made along the way,
        each with its name, arguments, and result (this is what we'll
        log to SQLite and use for eval scoring later)
      - "conversation_history": the updated full history, to pass into
        the next turn of a multi-turn conversation
    """
    client = _get_client()

    # When RAG is disabled, drop search_policy from the tools the model
    # can call -- this forces it to answer policy questions from its own
    # training knowledge (or admit it doesn't know), which is exactly
    # the "no retrieval" baseline we want to benchmark against.
    active_tools = TOOLS if include_rag else [t for t in TOOLS if t["function"]["name"] != "search_policy"]
    active_tool_functions = TOOL_FUNCTIONS if include_rag else {
        k: v for k, v in TOOL_FUNCTIONS.items() if k != "search_policy"
    }

    if conversation_history is None:
        failure_summary = build_failure_summary()
        full_system_prompt = SYSTEM_PROMPT
        if failure_summary:
            full_system_prompt = SYSTEM_PROMPT + "\n\n" + failure_summary
        messages = [{"role": "system", "content": full_system_prompt}]
    else:
        messages = conversation_history
    messages = messages + [{"role": "user", "content": user_message}]

    tool_call_log = []

    for _ in range(MAX_TOOL_ITERATIONS):
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            tools=active_tools,
        )
        choice = response.choices[0]
        assistant_message = choice.message

        if assistant_message.tool_calls:
            # The model wants to call one or more tools before answering.
            # We must append the assistant's tool-call request to the
            # conversation, run each tool, then append each tool's
            # result — this exact structure is required by the API so
            # the model can see what it asked for and what it got back.
            messages.append(
                {
                    "role": "assistant",
                    "content": assistant_message.content,
                    "tool_calls": [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {"name": tc.function.name, "arguments": tc.function.arguments},
                        }
                        for tc in assistant_message.tool_calls
                    ],
                }
            )

            for tool_call in assistant_message.tool_calls:
                result_json = _execute_tool_call(tool_call, active_tool_functions)
                tool_call_log.append(
                    {
                        "name": tool_call.function.name,
                        "arguments": json.loads(tool_call.function.arguments),
                        "result": json.loads(result_json),
                    }
                )
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "content": result_json,
                    }
                )
            # Loop again — the model needs another turn to see the tool
            # results and either call more tools or give a final answer.
            continue

        # No tool calls requested — this is the model's final answer.
        messages.append({"role": "assistant", "content": assistant_message.content})
        log_conversation(
            user_message=user_message,
            agent_reply=assistant_message.content,
            tool_calls=tool_call_log,
            model=model,
            config_label=config_label,
        )
        return {
            "reply": assistant_message.content,
            "tool_calls": tool_call_log,
            "conversation_history": messages,
        }

    # Safety fallback if the model somehow never stops calling tools
    return {
        "reply": "I'm having trouble completing this request. Please contact support directly.",
        "tool_calls": tool_call_log,
        "conversation_history": messages,
    }


if __name__ == "__main__":
    # Simple manual smoke test — run this file directly with a real
    # OPENAI_API_KEY set to see the agent in action.
    result = run_agent("What's your refund policy if I cancel 3 days before my flight?")
    print("REPLY:", result["reply"])
    print()
    print("TOOL CALLS MADE:")
    for call in result["tool_calls"]:
        print(f"  {call['name']}({call['arguments']})")