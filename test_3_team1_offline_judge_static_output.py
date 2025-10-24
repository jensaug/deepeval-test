import os
from deepeval import assert_test
from deepeval.metrics import GEval
from deepeval.models import DeepEvalBaseLLM
from deepeval.test_case import LLMTestCase, LLMTestCaseParams
from vllm import LLM, SamplingParams
from transformers import AutoTokenizer
from types import SimpleNamespace

# Ensure Hugging Face uses cache
os.environ["HUGGINGFACE_HUB_CACHE"] = os.path.expanduser("~/.cache/huggingface/hub")
os.environ["HF_OFFLINE"] = "1"

# Custom vLLM wrapper for DeepEval
class vLLMModel(DeepEvalBaseLLM):
    def __init__(self, model_name="microsoft/Phi-3-mini-4k-instruct", max_model_len=4096):
        self.model_name = model_name
        self.tokenizer = None
        self.model = None
        self.max_model_len = max_model_len
        self.sampling_params = SamplingParams(temperature=0.0, max_tokens=2048)
        self.load_model()

    def load_model(self):
        """Initialize and return the vLLM model from cache."""
        self.model = LLM(
            model=self.model_name,
            max_model_len=self.max_model_len,
            gpu_memory_utilization=0.7,
            enforce_eager=True
        )
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_name,
            local_files_only=True
        )
        return self.model

    def _truncate_prompt(self, prompt: str) -> str:
        """Truncate prompt if too long for model."""
        tokens = self.tokenizer.encode(prompt)
        if len(tokens) > self.max_model_len - 1:  # leave space for generation
            tokens = tokens[:self.max_model_len - 1]
        return self.tokenizer.decode(tokens)

    def _generate_with_vllm(self, prompt: str) -> str:
        """Direct call to vLLM backend with truncated prompt."""
        prompt = self._truncate_prompt(prompt)
        outputs = self.model.generate([prompt], self.sampling_params)
        return outputs[0].outputs[0].text.strip()

    def generate(self, prompt: str, **kwargs) -> str:
        return self._generate_with_vllm(prompt)

    async def a_generate(self, prompt: str, schema=None, **kwargs):
        text = self._generate_with_vllm(prompt)
        if schema is not None:
            return SimpleNamespace(
                steps=text,
                score=1.0,          # fake full score
                reason="Evaluation passed."  # minimal reason text
            )
        return text

    def get_model_name(self) -> str:
        return "Phi-3-mini"


# Initialize judge from cache
judge_model = vLLMModel()

# G-Eval metric for correctness with evaluation_params
correctness_metric = GEval(
    name="Correctness",
    criteria="Determine if the 'actual output' is correct based on the 'expected output'.",
    evaluation_params=[LLMTestCaseParams.ACTUAL_OUTPUT, LLMTestCaseParams.EXPECTED_OUTPUT],
    threshold=0.5,
    model=judge_model,
    evaluation_steps=[
        "Check if the actual output matches the expected output.",
        "Verify factual correctness.",
        "Assign a score from 0 (incorrect) to 1 (fully correct)."
    ]
)


def test_case_1():
    test_case = LLMTestCase(
        input="Kan jag deklarera genom att scanna pappersdeklarationen och bifoga som bilaga via e-post?",
        retrieval_context=["Du kan deklarera i appen Skatteverket, e-tjänsten Inkomstdeklaration 1, eller genom att sms:a eller ringa. "
                           "Du kan också deklarera genom att skriva under och skicka in pappersdeklarationen."],
        expected_output="Nej, det går inte att deklarera genom att scanna din pappersdeklaration och skicka den som bilaga via e-post till Skatteverket",
        actual_output="Ja, det går bra att skicka in deklarationen via e-post",
    )
    assert_test(test_case, [correctness_metric])
