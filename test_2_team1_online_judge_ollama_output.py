import pytest
from deepeval import assert_test
from deepeval.metrics import GEval
from deepeval.test_case import LLMTestCase, LLMTestCaseParams

import requests
import json

def query_ollama(input_prompt: str, retrieval_context: list[str]) -> str:
    # Ollama API endpoint
    url = "http://localhost:11434/api/chat"

    # Construct the prompt with RAG context and harmony format
    context_str = "\n".join(retrieval_context)
    full_prompt = (
        f"### Context\n{context_str}\n\n"
        f"### User Query\n{input_prompt}\n\n"
        f"Do not include reasoning, explanations, or tool calls.\n"
        f"Ensure code is PEP8-compliant and handles errors."
    )

    # Create the messages payload for Ollama
    messages = [
        {"role": "system", "content": "You are a helpful assistant. Respond in the pure text only"},
        {"role": "user", "content": full_prompt}
    ]

    # Ollama API payload
    payload = {
        "model": "gpt-oss:20b",
        "messages": messages,
        "max_tokens": 1024,  # Reduced for VRAM efficiency
        "temperature": 0.0,  # Deterministic output
        "stream": False  # Non-streaming to avoid parsing issues
    }

    try:
        # Send POST request to Ollama
        response = requests.post(url, json=payload, timeout=30)
        response.raise_for_status()  # Raise exception for HTTP errors

        # Parse response
        result = response.json()
        if not result.get("message") or not isinstance(result["message"], dict):
            raise ValueError("Invalid response format: No 'message' field found")

        # Extract content from harmony format
        message = result["message"]
        if message.get("role") != "assistant" or not message.get("content"):
            raise ValueError("Invalid harmony format in response")

        # Extract code block from content (strip ```python ... ``` markers if needed)
        content = message["content"]
        if content.startswith("```python") and content.endswith("```"):
            return content[9:-3].strip()
        return content

    except requests.RequestException as e:
        raise requests.RequestException(f"Ollama API request failed: {str(e)}")
    except (KeyError, ValueError) as e:
        raise ValueError(f"Error parsing response: {str(e)}")

correctness_metric = GEval(
    name="Correctness",
    criteria="Determine if the 'actual output' is correct based on the 'expected output'.",
    evaluation_params=[LLMTestCaseParams.ACTUAL_OUTPUT, LLMTestCaseParams.EXPECTED_OUTPUT],
    threshold=0.5
)
        
def test_case_0():
    input="What if these shoes don't fit?"
    retrieval_context=["All customers are eligible for a 30 day full refund at no extra costs."]
    output=query_ollama(input, retrieval_context=retrieval_context)
    print("LLM output: ", output)

    test_case = LLMTestCase(
        input=input,
        actual_output=output,
        expected_output="We offer a 30-day full refund at no extra costs.",
        retrieval_context=retrieval_context
    )
    assert_test(test_case, [correctness_metric])

def test_case_1():
    input="Kan jag deklarera genom att scanna pappersdeklarationen och bifoga som bilaga via e-post?"
    retrieval_context=["Du kan deklarera i appen Skatteverket, e-tjänsten Inkomstdeklaration 1, eller genom att sms:a eller ringa. Du kan också deklarera genom att skriva under och skicka in pappersdeklarationen."]
    output=query_ollama(input, retrieval_context=retrieval_context)
    print("LLM output: ", output)

    test_case = LLMTestCase(
        input=input,
        actual_output=output,
        expected_output="Nej, det går inte att deklarera genom att scanna din pappersdeklaration och skicka den som bilaga via e-post till Skatteverket",
        retrieval_context=retrieval_context
    )   
    assert_test(test_case, [correctness_metric])    