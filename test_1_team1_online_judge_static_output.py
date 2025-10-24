import pytest
from deepeval import assert_test
from deepeval.metrics import GEval
from deepeval.test_case import LLMTestCase, LLMTestCaseParams

correctness_metric = GEval(
    name="Correctness",
    criteria="Determine if the 'actual output' is correct based on the 'expected output'.",
    evaluation_params=[LLMTestCaseParams.ACTUAL_OUTPUT, LLMTestCaseParams.EXPECTED_OUTPUT],
    threshold=0.5
)

def test_case_0():
    test_case = LLMTestCase(
        input="What if these shoes don't fit?",
        retrieval_context=["All customers are eligible for a 30 day full refund at no extra costs."],
        expected_output="We offer a 30-day full refund at no extra costs.",
        # Replace this with the actual output from your LLM application
        actual_output="You have 30 days to get a full refund at no extra cost.",
    )
    assert_test(test_case, [correctness_metric])

def test_case_1():
    test_case = LLMTestCase(
        input="Kan jag deklarera genom att scanna pappersdeklarationen och bifoga som bilaga via e-post?",
        retrieval_context=["Du kan deklarera i appen Skatteverket, e-tjänsten Inkomstdeklaration 1, eller genom att sms:a eller ringa. \
            Du kan också deklarera genom att skriva under och skicka in pappersdeklarationen."],
        expected_output="Nej, det går inte att deklarera genom att scanna din pappersdeklaration och skicka den som bilaga via e-post till Skatteverket",
        # Replace this with the actual output from your LLM application
        actual_output="Ja, det går bra att skicka in deklarationen via e-post",
    )    
    assert_test(test_case, [correctness_metric])    