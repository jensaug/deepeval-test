# DeepEval Test

Code for presentation [Evaluate LLM Deployments](https://docs.google.com/presentation/d/1FKSKkWA30XN5HPDnXTobORjjG1ONOqZUxrdqWRWyVjU/edit?usp=sharing)

## Dependencies

* uv
* Access to online LLM such as OpenAI
* Access to GPU for offline LLM

## Online judge static (fake) LLM output

```
# Set judge
uv run deepeval set-openai --model gpt-5-mini

# Execute test
uv run deepeval test run test_1_team1_online_judge_static_output.py
```

## Online judge dynamic (Ollama) LLM output

```
# Execute test
uv run deepeval test run test_2_team1_online_judge_ollama_output.py
```

## Offline judge static (fake) LLM output

```
# Execute test
uv run deepeval test run test_3_team1_offline_judge_static_output.py
```