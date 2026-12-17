"""Independent CPU-only regression tests for the registered generation parser.

Run with ``python -B -m unittest discover -s deployment -p test_answer_parser.py``
from the audit directory, or with pytest. No runner, model, or remote imports.
The normal-generation tests use generated continuations only: R0 does not
generate the empty thinking block already present in its input template.
"""
from __future__ import annotations

import importlib.util
from itertools import product
from pathlib import Path
import unittest


PARSER_PATH = Path(__file__).with_name("answer_parser.py")
SPEC = importlib.util.spec_from_file_location("independent_answer_parser", PARSER_PATH)
PARSER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(PARSER)
parse_answer = PARSER.parse_answer


class AnswerParserTests(unittest.TestCase):
    def assert_prediction(self, text, mode, strict, recognized, final_text=None):
        actual = parse_answer(text, mode, "stop")
        self.assertEqual(actual["strict_prediction"], strict, actual)
        self.assertEqual(actual["recognized_prediction"], recognized, actual)
        self.assertEqual(
            actual["status"], "ok" if strict is not None else "recognized_non_strict", actual
        )
        self.assertEqual(
            actual["format"], "strict" if strict is not None else "predeclared_expression", actual
        )
        if final_text is not None:
            self.assertEqual(actual["final_text"], final_text, actual)

    def assert_invalid(self, text, mode, finish="stop", status=None):
        actual = parse_answer(text, mode, finish)
        self.assertIsNone(actual["strict_prediction"], actual)
        self.assertIsNone(actual["recognized_prediction"], actual)
        self.assertIsNone(actual["format"], actual)
        self.assertNotIn(actual["status"], {"ok", "recognized_non_strict"}, actual)
        if status is not None:
            self.assertEqual(actual["status"], status, actual)
        return actual

    def test_r0_exact_answers_need_no_thinking_boundary(self):
        for answer, padding in product(("false", "true"), ("", "\n", " \n\t")):
            with self.subTest(answer=answer, padding=repr(padding)):
                self.assert_prediction(
                    padding + answer + padding, "R0", int(answer == "true"),
                    int(answer == "true"), answer,
                )

    def test_r2_only_the_post_thinking_answer_is_scored(self):
        decoys = (
            "", "false true false", "Answer: true\nFinal answer: false",
            r"\boxed{true}" + "\n" + r"\boxed{false}",
            "<think>\nA provisional answer is false.\n",
        )
        for answer, decoy in product(("false", "true"), decoys):
            with self.subTest(answer=answer, decoy=decoy):
                self.assert_prediction(
                    decoy + "</think>\n" + answer, "R2", int(answer == "true"),
                    int(answer == "true"), answer,
                )

    def test_actual_eos_tokens_are_allowed_only_at_the_end(self):
        for mode, answer, marker in product(
            ("R0", "R2"), ("false", "true"), ("<|im_end|>", "<|endoftext|>")
        ):
            prefix = "Reasoning.\n</think>\n" if mode == "R2" else ""
            with self.subTest(mode=mode, answer=answer, marker=marker):
                self.assert_prediction(
                    prefix + answer + marker, mode, int(answer == "true"),
                    int(answer == "true"), answer,
                )
                self.assert_invalid(prefix + marker + answer, mode)
                self.assert_invalid(prefix + answer + marker + " extra", mode)

    def test_new_turn_markers_are_never_eos(self):
        # Pinned tokenizer: im_start=248045, while EOS IDs are 248046/248044.
        for mode, answer, suffix in product(
            ("R0", "R2"), ("false", "true"),
            ("<|im_start|>", "<|im_start|><|im_end|>", "<|im_start|><|endoftext|>"),
        ):
            prefix = "Reasoning.</think>" if mode == "R2" else ""
            with self.subTest(mode=mode, answer=answer, suffix=suffix):
                self.assert_invalid(prefix + answer + suffix, mode)

    def test_truncation_overrides_even_a_valid_final_answer(self):
        answers = ("false", "true", "True", "Answer: false", r"\boxed{true}", "")
        for mode, answer in product(("R0", "R2"), answers):
            prefix = "Reasoning.</think>" if mode == "R2" else ""
            with self.subTest(mode=mode, answer=answer):
                actual = self.assert_invalid(prefix + answer, mode, "length", "truncated")
                self.assertIsNone(actual["final_text"])

    def test_missing_stop_never_becomes_a_valid_answer(self):
        for mode, finish in product(("R0", "R2"), (None, "", "error", "missing_stop", "unrun")):
            prefix = "Reasoning.</think>" if mode == "R2" else ""
            with self.subTest(mode=mode, finish=finish):
                self.assert_invalid(prefix + "true", mode, finish, "missing_stop")

    def test_r0_rejects_generated_thinking_blocks(self):
        for text in ("</think>true", "<think>reasoning</think>false", "true<think>"):
            with self.subTest(text=text):
                self.assert_invalid(text, "R0", status="unexpected_thinking")

    def test_r2_requires_one_and_only_one_final_boundary(self):
        for text in (
            "true", "<think>true", "reasoning with false but no final answer",
            "reasoning</think>true</think>false",
            "reasoning</think><think>again</think>false",
        ):
            with self.subTest(text=text):
                self.assert_invalid(text, "R2", status="missing_or_multiple_final_boundary")

    def test_r2_rejects_a_new_thinking_block_after_the_boundary(self):
        self.assert_invalid("reasoning</think><think>false", "R2")

    def test_fixed_secondary_expressions_are_not_strict_answers(self):
        examples = (
            ("True", 1), ("FALSE", 0), ("true.", 1), ("FALSE!", 0),
            ("**false**", 0), ("Answer: true", 1), ("Answer=false", 0),
            ("Final answer: true.", 1), ("The answer is false.", 0),
            ("The final answer is true.", 1), (r"\boxed{false}", 0),
            ("The dependencies fail.\nFinal answer: false", 0),
            ("The supports pass.\n" + r"\boxed{true}", 1),
        )
        for mode, (text, value) in product(("R0", "R2"), examples):
            prefix = "Provisional answer: " + str(1 - value) + "</think>" if mode == "R2" else ""
            with self.subTest(mode=mode, text=text):
                self.assert_prediction(prefix + text, mode, None, value, text)

    def test_no_first_label_or_substring_extraction(self):
        invalid = (
            "", " \n", "truefalse", "false true", "true or false", "not true",
            "untrue", "falsehood", "1", "0", '"true"',
            "It is true because all groups pass.",
            "false\nThis explains the answer.",
            "The dependencies fail.\nfalse",
            "Answer: false\nAdditional explanation after the final line.",
        )
        for mode, text in product(("R0", "R2"), invalid):
            prefix = "Thinking.</think>" if mode == "R2" else ""
            with self.subTest(mode=mode, text=text):
                self.assert_invalid(prefix + text, mode)

    def test_contradictory_marked_answers_are_rejected_in_both_orders(self):
        # Boxed and textual labels must share one ambiguity rule. Only checking
        # textual labels lets one syntactic format silently override the other.
        forms = (lambda x: f"Answer: {x}", lambda x: f"Final answer: {x}",
                 lambda x: "\\boxed{" + x + "}")
        for mode, first, second, first_value in product(
            ("R0", "R2"), forms, forms, ("false", "true")
        ):
            second_value = "false" if first_value == "true" else "true"
            body = first(first_value) + "\n" + second(second_value)
            prefix = "Reasoning.</think>" if mode == "R2" else ""
            with self.subTest(mode=mode, body=body):
                self.assert_invalid(prefix + body, mode, status="ambiguous_final_answer")

    def test_repeated_consistent_marked_answers_remain_recognizable(self):
        for mode, value in product(("R0", "R2"), ("false", "true")):
            text = f"Answer: {value}\nFinal answer: {value}"
            prefix = "Reasoning.</think>" if mode == "R2" else ""
            with self.subTest(mode=mode, value=value):
                self.assert_prediction(prefix + text, mode, None, int(value == "true"), text)

    def test_unknown_mode_fails_loudly(self):
        for mode in ("R1", "normal", "thinking", "", None):
            with self.subTest(mode=mode):
                with self.assertRaises(ValueError):
                    parse_answer("true", mode, "stop")


if __name__ == "__main__":
    unittest.main()
