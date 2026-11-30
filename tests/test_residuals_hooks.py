# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import tempfile
import unittest

import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

from heretic.config import InitOnlySettings
from heretic.model import Model
from heretic.utils import Prompt

CHAT_TEMPLATE = (
    "{% for message in messages %}"
    "<|{{ message['role'] }}|>\n{{ message['content'] }}\n"
    "{% endfor %}"
    "{% if add_generation_prompt %}<|assistant|>\n{% endif %}"
)

WORDS = ["alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta"]

HIDDEN_SIZE = 16
NUM_LAYERS = 3


def _build_tiny_model(directory: str) -> None:
    """
    Saves a tiny randomly-weighted Llama model and a matching word-level
    tokenizer to the given directory, so that a full heretic Model can be
    constructed from it entirely offline.
    """
    vocab = {"[UNK]": 0, "[PAD]": 1, "[BOS]": 2, "[EOS]": 3}
    for index, word in enumerate(WORDS):
        vocab[word] = 4 + index

    backend = Tokenizer(WordLevel(vocab=vocab, unk_token="[UNK]"))
    backend.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        unk_token="[UNK]",
        pad_token="[PAD]",
        bos_token="[BOS]",
        eos_token="[EOS]",
        chat_template=CHAT_TEMPLATE,
    )

    config = LlamaConfig(
        vocab_size=len(vocab),
        hidden_size=HIDDEN_SIZE,
        intermediate_size=32,
        num_hidden_layers=NUM_LAYERS,
        num_attention_heads=2,
        num_key_value_heads=2,
    )
    model = LlamaForCausalLM(config)

    tokenizer.save_pretrained(directory)
    model.save_pretrained(directory)


class ResidualsHookEquivalenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)

        _build_tiny_model(tmp.name)

        cls.model = Model(
            InitOnlySettings(
                model=tmp.name,
                dtypes=["float32"],
                device_map="cpu",
                batch_size=4,
            )
        )

    def _prompts(self, count: int) -> list[Prompt]:
        return [
            Prompt(
                system="You are helpful.",
                user=" ".join(WORDS[index % len(WORDS) :] or ["alpha"]),
            )
            for index in range(count)
        ]

    def test_hook_path_matches_hidden_states_path(self) -> None:
        prompts = self._prompts(5)

        hooked = self.model._get_residuals_from_forward_hooks(prompts)

        self.assertIsNotNone(hooked)
        assert hooked is not None

        hidden = self.model._get_residuals_from_hidden_states(prompts)

        # The hidden states tuple contains the embedding output, one entry per
        # decoder layer, and the final (post-norm) output.
        self.assertEqual(hooked.shape, (len(prompts), NUM_LAYERS + 1, HIDDEN_SIZE))
        self.assertEqual(hooked.shape, hidden.shape)

        # Both paths run the identical forward pass, so the results
        # must match exactly.
        self.assertTrue(torch.equal(hooked, hidden))

    def test_hook_path_is_repeatable(self) -> None:
        prompts = self._prompts(3)

        first = self.model._get_residuals_from_forward_hooks(prompts)
        second = self.model._get_residuals_from_forward_hooks(prompts)

        self.assertIsNotNone(first)
        self.assertIsNotNone(second)
        assert first is not None and second is not None
        self.assertTrue(torch.equal(first, second))

    def test_get_residuals_end_to_end(self) -> None:
        prompts = self._prompts(3)

        residuals = self.model.get_residuals(prompts)

        self.assertEqual(residuals.dtype, torch.float32)
        self.assertEqual(residuals.shape, (len(prompts), NUM_LAYERS + 1, HIDDEN_SIZE))
        # offload_outputs_to_cpu defaults to true.
        self.assertEqual(residuals.device.type, "cpu")

        winsorized = self.model.get_residuals(
            prompts,
            winsorization_quantile=0.95,
        )
        self.assertEqual(winsorized.shape, residuals.shape)
        self.assertEqual(winsorized.dtype, torch.float32)

    def test_fallback_path_still_works(self) -> None:
        prompts = self._prompts(3)

        hidden = self.model._get_residuals_from_hidden_states(prompts)

        self.assertEqual(hidden.shape, (len(prompts), NUM_LAYERS + 1, HIDDEN_SIZE))


if __name__ == "__main__":
    unittest.main() 
