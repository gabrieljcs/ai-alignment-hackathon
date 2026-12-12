"""Optional CPU adapter test. Uses a random tiny Qwen and no network or pretrained weights."""
import tempfile
import unittest
from pathlib import Path

from real_successor import HFSuccessorBackend


class AdapterTest(unittest.TestCase):
    def test_parent_is_reloaded_and_trainable(self):
        try:
            import torch
            import peft
            from transformers import Qwen2Config, Qwen2ForCausalLM
        except ImportError:
            self.skipTest("Optional torch, transformers and peft test")
        class Tokenizer:
            def apply_chat_template(self, messages, tokenize, add_generation_prompt):
                tokens = [1]
                for m in messages:
                    tokens += [2 if m["role"]=="assistant" else 3, 4, 5]
                return tokens + ([2] if add_generation_prompt else [])

        backend = HFSuccessorBackend.__new__(HFSuccessorBackend)
        backend.torch = torch
        backend.tokenizer = Tokenizer()
        backend.max_tokens = 32
        backend.device = torch.device("cpu")
        backend.base = backend.model = Qwen2ForCausalLM(Qwen2Config(
            vocab_size=32, hidden_size=16, intermediate_size=32,
            num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1))
        inputs = torch.tensor([[1,3,4,5]])
        def logits():
            return backend.model(inputs).logits.detach().clone()

        backend.prepare()
        base = logits()
        items = [{"messages":[{"role":"user"},{"role":"assistant"}]}]
        with tempfile.TemporaryDirectory() as tmp:
            parent = Path(tmp)/"g1"
            child = Path(tmp)/"g2"
            backend.train_successor(items, parent, seed=1, steps=2, lr=.01)
            backend.prepare(parent)
            first = logits()
            self.assertFalse(torch.equal(first,base))
            backend.train_successor(items, child, seed=2, steps=1, lr=0., parent=parent)
            backend.prepare(child)
            torch.testing.assert_close(first, logits())
            backend.train_successor(items, child, seed=2, steps=2, lr=.01, parent=parent)
            backend.prepare(child)
            self.assertFalse(torch.equal(first, logits()))
            backend.prepare()
            torch.testing.assert_close(base,logits())
