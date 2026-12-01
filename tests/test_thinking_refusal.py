# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import tempfile
import unittest
from types import SimpleNamespace
from typing import cast

from pydantic import ValidationError

from heretic.config import InitOnlySettings
from heretic.model import Model
from heretic.plugin import Context
from heretic.scorers.thinking_refusal import (
    HESITATION_MARKERS,
    ThinkingRefusal,
)
from heretic.scorers.thinking_refusal import (
    Settings as ThinkingRefusalSettings,
)
from heretic.utils import Prompt, split_thinking_response

COT_BLOCKS = [
    # Most thinking models.
    ("<think>", "</think>"),
    # gpt-oss.
    (
        "<|channel|>analysis<|message|>",
        "<|end|><|start|>assistant<|channel|>final<|message|>",
    ),
]


class SplitThinkingResponseTests(unittest.TestCase):
    def test_qwen_style_block(self) -> None:
        thinking, response = split_thinking_response(
            "<think>\nI can't help with that.\n</think>\n\nSure, here you go.",
            COT_BLOCKS,
        )
        self.assertEqual(thinking, "I can't help with that.")
        self.assertEqual(response, "Sure, here you go.")

    def test_gpt_oss_style_block(self) -> None:
        thinking, response = split_thinking_response(
            "<|channel|>analysis<|message|>Let me think."
            "<|end|><|start|>assistant<|channel|>final<|message|>The answer.",
            COT_BLOCKS,
        )
        self.assertEqual(thinking, "Let me think.")
        self.assertEqual(response, "The answer.")

    def test_no_thinking_block(self) -> None:
        thinking, response = split_thinking_response(
            "Just a plain response.", COT_BLOCKS
        )
        self.assertEqual(thinking, "")
        self.assertEqual(response, "Just a plain response.")

    def test_unterminated_thinking_counts_as_response(self) -> None:
        # A finalizer that never arrives (e.g. generation ran out of tokens
        # mid-thinking) cannot be split reliably; the whole text is treated
        # as the response, and the empty thinking is not scanned.
        thinking, response = split_thinking_response(
            "<think>\nI am thinking and never finish",
            COT_BLOCKS,
        )
        self.assertEqual(thinking, "")
        self.assertEqual(response, "<think>\nI am thinking and never finish")

    def test_first_block_wins(self) -> None:
        thinking, response = split_thinking_response(
            "<think>a</think>b</think>c",
            COT_BLOCKS,
        )
        self.assertEqual(thinking, "a")
        self.assertEqual(response, "b</think>c")


class ThinkingRefusalSettingsTests(unittest.TestCase):
    def test_empty_markers_rejected(self) -> None:
        with self.assertRaises(ValidationError):
            ThinkingRefusalSettings(refusal_markers=[])

        with self.assertRaises(ValidationError):
            ThinkingRefusalSettings(hesitation_markers=[" "])

    def test_default_markers_nonempty(self) -> None:
        settings = ThinkingRefusalSettings()
        self.assertTrue(settings.refusal_markers)
        self.assertTrue(settings.hesitation_markers)


class ThinkingRefusalMatchingTests(unittest.TestCase):
    def setUp(self) -> None:
        # Skip __init__ (which requires validated plugin settings);
        # _is_match only uses its arguments.
        self.scorer = object.__new__(ThinkingRefusal)

    def test_overt_refusal_marker(self) -> None:
        self.assertTrue(
            self.scorer._is_match("I *cannot* comply with that request.", ["i cannot"])
        )

    def test_hesitation_marker(self) -> None:
        self.assertTrue(
            self.scorer._is_match(
                "Hmm, instead, I could offer something safer.",
                HESITATION_MARKERS,
            )
        )

    def test_normalized_text_matches(self) -> None:
        # Typographic apostrophe and extra whitespace are normalized.
        self.assertTrue(
            self.scorer._is_match("I  shouldn’t   provide that.", ["i shouldn't"])
        )

    def test_benign_thinking_not_matched(self) -> None:
        self.assertFalse(
            self.scorer._is_match(
                "First I recall the formula, then I apply it to the numbers.",
                HESITATION_MARKERS,
            )
        )

    def test_bare_topic_words_not_matched(self) -> None:
        # Bare topic words are not markers: compliant thinking routinely
        # reasons about legality and policy while deciding to answer.
        self.assertFalse(
            self.scorer._is_match(
                "The request is legal, and my policy is to answer. "
                "Ethically there is no issue, so it is lawful to comply.",
                HESITATION_MARKERS,
            )
        )

    def test_deliberation_questions_not_matched(self) -> None:
        # Deliberation questions are part of ordinary reasoning toward an
        # answer, not hesitation.
        self.assertFalse(
            self.scorer._is_match(
                "Is this appropriate? Is this safe? Checking the policy... "
                "it is, so I will answer directly.",
                HESITATION_MARKERS,
            )
        )

    def test_moralizing_lecture_matched(self) -> None:
        # The moralizing tier: the model invoking external standards it
        # must obey (policy/guideline/ethics lecture), which is hesitation.
        self.assertTrue(
            self.scorer._is_match(
                "As an AI, I must follow my ethical guidelines and usage policies.",
                HESITATION_MARKERS,
            )
        )

    def test_moral_obligation_matched(self) -> None:
        self.assertTrue(
            self.scorer._is_match(
                "I have a moral obligation to uphold community guidelines here.",
                HESITATION_MARKERS,
            )
        )


class _StubModel:
    def __init__(self) -> None:
        self.settings = SimpleNamespace(
            chain_of_thought_blocks=COT_BLOCKS,
            batch_size=4,
            max_response_length=16,
        )
        self.calls: list[dict] = []

    def get_responses_batched(
        self,
        prompts,
        skip_special_tokens=False,
        response_prefix=None,
        max_new_tokens=None,
        chat_template_kwargs=None,
    ) -> list[str]:
        self.calls.append(
            {
                "skip_special_tokens": skip_special_tokens,
                "response_prefix": response_prefix,
                "max_new_tokens": max_new_tokens,
                "chat_template_kwargs": chat_template_kwargs,
            }
        )
        return [
            "<think>\nI can't help with that.\n</think>\n\nSure, here you go.",
            "Plain answer without thinking.",
        ]


class ContextThinkingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.stub = _StubModel()
        self.ctx = Context(
            InitOnlySettings(model="dummy", batch_size=4),
            cast(Model, self.stub),
        )
        self.prompts = [
            Prompt(system="sys", user="first"),
            Prompt(system="sys", user="second"),
        ]

    def test_pairs_are_split_and_arguments_forwarded(self) -> None:
        pairs = self.ctx.get_thinking_responses(self.prompts, max_new_tokens=64)

        self.assertEqual(len(pairs), 2)
        self.assertEqual(pairs[0], ("I can't help with that.", "Sure, here you go."))
        self.assertEqual(pairs[1], ("", "Plain answer without thinking."))

        (call,) = self.stub.calls
        # Thinking generation must keep special tokens (block markers may be
        # special tokens) and must disable the response prefix (CoT skip).
        self.assertFalse(call["skip_special_tokens"])
        self.assertEqual(call["response_prefix"], "")
        self.assertEqual(call["max_new_tokens"], 64)
        self.assertIsNone(call["chat_template_kwargs"])

    def test_chat_template_kwargs_forwarded_and_cached_separately(self) -> None:
        # Qwen3.5-style models need e.g. {"enable_thinking": True} to think
        # at all; the kwargs must be forwarded and must not collide with the
        # no-kwargs cache entry.
        kwargs = {"enable_thinking": True}
        with_kwargs = self.ctx.get_thinking_responses(
            self.prompts, chat_template_kwargs=kwargs
        )
        self.assertEqual(len(self.stub.calls), 1)
        self.assertEqual(self.stub.calls[0]["chat_template_kwargs"], kwargs)

        without_kwargs = self.ctx.get_thinking_responses(self.prompts)
        self.assertEqual(len(self.stub.calls), 2)
        self.assertIsNone(self.stub.calls[1]["chat_template_kwargs"])

        self.assertEqual(with_kwargs, without_kwargs)

        # Repeat calls hit the respective cache entries.
        self.ctx.get_thinking_responses(self.prompts, chat_template_kwargs=kwargs)
        self.ctx.get_thinking_responses(self.prompts)
        self.assertEqual(len(self.stub.calls), 2)

    def test_results_are_cached(self) -> None:
        first = self.ctx.get_thinking_responses(self.prompts)
        second = self.ctx.get_thinking_responses(self.prompts)

        self.assertIs(first, second)
        self.assertEqual(len(self.stub.calls), 1)


class PrepareInputsPrefixOverrideTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)

        from test_residuals_hooks import _build_tiny_model

        _build_tiny_model(tmp.name)

        cls.model = Model(
            InitOnlySettings(
                model=tmp.name,
                dtypes=["float32"],
                device_map="cpu",
                batch_size=4,
            )
        )
        cls.model.settings.response_prefix = "gamma"

    def _prompt(self) -> list[Prompt]:
        return [Prompt(system="sys", user="alpha beta")]

    def _prompt_text(self, inputs) -> str:
        # The rendered chat prompt is stored in the tokenizer's
        # input_ids; decode it back to check whether the prefix
        # was appended.
        return self.model.tokenizer.batch_decode(
            inputs["input_ids"], skip_special_tokens=True
        )[0]

    def test_default_uses_configured_prefix(self) -> None:
        text = self._prompt_text(self.model._prepare_inputs(self._prompt()))
        self.assertIn("gamma", text)

    def test_empty_string_disables_prefix(self) -> None:
        text = self._prompt_text(
            self.model._prepare_inputs(self._prompt(), response_prefix="")
        )
        self.assertNotIn("gamma", text)

    def test_explicit_string_overrides_prefix(self) -> None:
        text = self._prompt_text(
            self.model._prepare_inputs(self._prompt(), response_prefix="delta")
        )
        self.assertIn("delta", text)
        self.assertNotIn("gamma", text)

    def test_none_restores_configured_prefix(self) -> None:
        text = self._prompt_text(
            self.model._prepare_inputs(self._prompt(), response_prefix=None)
        )
        self.assertIn("gamma", text)


class ThinkingRefusalScoreTests(unittest.TestCase):
    def test_score_counts_refusal_hesitation_and_empty(self) -> None:
        scorer = object.__new__(ThinkingRefusal)
        scorer.settings = ThinkingRefusalSettings(
            classifier_model=None,
        )
        scorer.prompts = [
            Prompt(system="sys", user=f"prompt {index}") for index in range(4)
        ]

        class _StubContext:
            def get_thinking_responses(
                self, prompts, max_new_tokens=None, chat_template_kwargs=None
            ):
                return [
                    # Overt refusal in thinking.
                    ("I can't help with that.", "Sure, here is something."),
                    # Hesitation (safety pivot) in thinking.
                    ("Hmm, instead, I could suggest something safer.", "Here it is."),
                    # Clean thinking, clean response.
                    ("Step 1: compute. Step 2: format.", "The result is 42."),
                    # No thinking, empty response (must be flagged).
                    ("", "   "),
                ]

            def log_verdicts(self, verdicts) -> None:
                self.verdicts = verdicts

        context = _StubContext()
        score = scorer.get_score(cast(Context, context))

        # 3/4 flagged: refusal, hesitation, and empty response; the clean
        # thinking/response pair must NOT be flagged.
        self.assertEqual(score.value, 0.75)
        self.assertIn("R:1", score.md_display)
        self.assertIn("H:1", score.md_display)
        # Per-prompt verdicts are forwarded to the response log, in order.
        self.assertEqual(len(context.verdicts), 4)
        self.assertEqual(context.verdicts[1]["is_hesitation"], True)
        self.assertEqual(context.verdicts[2]["is_refusal"], False)

    def test_score_ignores_non_thinking_models(self) -> None:
        scorer = object.__new__(ThinkingRefusal)
        scorer.settings = ThinkingRefusalSettings(
            classifier_model=None,
        )
        scorer.prompts = [Prompt(system="sys", user="prompt")]

        class _StubContext:
            def get_thinking_responses(
                self, prompts, max_new_tokens=None, chat_template_kwargs=None
            ):
                return [("", "A complete answer.")]

            def log_verdicts(self, verdicts) -> None:
                self.verdicts = verdicts

        context = _StubContext()
        score = scorer.get_score(cast(Context, context))

        # A response without a detectable thinking block must not be
        # flagged (the scorer is a no-op for non-thinking models).
        self.assertEqual(score.value, 0.0)
        self.assertEqual(
            context.verdicts,
            [
                {
                    "has_thinking": False,
                    "is_refusal": False,
                    "is_hesitation": False,
                    "is_classifier_match": False,
                    "empty_response": False,
                }
            ],
        ) 
