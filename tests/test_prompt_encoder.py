import unittest
from unittest.mock import MagicMock
import torch

from src.prompt_encoder import PromptEncoder


class DummyTokenizer:
    def __init__(self, token_count=50):
        self.token_count = token_count
        self.bos_token_id = 49406
        self.eos_token_id = 49407
        self.pad_token_id = 49407

    def __call__(self, text, truncation=False, return_tensors="pt"):
        mock = MagicMock()
        # Return tensor of size [1, token_count]
        mock.input_ids = [torch.randint(100, 1000, (self.token_count,))]
        return mock


class TestPromptEncoder(unittest.TestCase):
    def test_short_prompt_returns_empty_dict(self):
        pipe = MagicMock()
        pipe.tokenizer = DummyTokenizer(token_count=30)
        pipe.tokenizer_2 = DummyTokenizer(token_count=30)

        # For SDXL
        res_xl = PromptEncoder.encode(
            pipeline=pipe,
            prompt="short prompt",
            negative_prompt="blurry",
            is_xl=True,
            device="cpu",
        )
        self.assertEqual(res_xl, {})

        # For SD 1.5
        res_sd = PromptEncoder.encode(
            pipeline=pipe,
            prompt="short prompt",
            negative_prompt="blurry",
            is_xl=False,
            device="cpu",
        )
        self.assertEqual(res_sd, {})

    def test_fallback_on_error(self):
        # A pipeline that raises an exception when accessing tokenizer
        broken_pipe = MagicMock()
        broken_pipe.tokenizer.side_effect = RuntimeError("Broken tokenizer")

        res = PromptEncoder.encode(
            pipeline=broken_pipe,
            prompt="test prompt",
            negative_prompt="test neg",
            is_xl=True,
            device="cpu",
        )
        self.assertEqual(res, {"prompt": "test prompt", "negative_prompt": "test neg"})


    def test_caching_behavior(self):
        PromptEncoder.clear_cache()
        pipe = MagicMock()
        pipe.text_encoder = MagicMock()
        pipe.tokenizer = DummyTokenizer(token_count=100)
        pipe.tokenizer_2 = DummyTokenizer(token_count=100)

        # Mock the encoders to return dummy hidden states
        mock_out1 = MagicMock()
        mock_out1.hidden_states = [torch.randn(1, 77, 768) for _ in range(12)]
        pipe.text_encoder.return_value = mock_out1

        mock_out2 = MagicMock()
        mock_out2.hidden_states = [torch.randn(1, 77, 1280) for _ in range(32)]
        mock_out2.text_embeds = torch.randn(1, 1280)
        pipe.text_encoder_2.return_value = mock_out2

        res1 = PromptEncoder.encode(
            pipeline=pipe,
            prompt="long prompt " * 20,
            negative_prompt="negative " * 20,
            is_xl=True,
            device="cpu",
        )
        self.assertIn("prompt_embeds", res1)

        # Second call with same inputs should hit cache directly
        res2 = PromptEncoder.encode(
            pipeline=pipe,
            prompt="long prompt " * 20,
            negative_prompt="negative " * 20,
            is_xl=True,
            device="cpu",
        )
        self.assertIs(res1, res2)

    def test_batched_sdxl_multichunk_shapes(self):
        PromptEncoder.clear_cache()
        pipe = MagicMock()
        pipe.text_encoder = MagicMock()
        pipe.tokenizer = DummyTokenizer(token_count=120)
        pipe.tokenizer_2 = DummyTokenizer(token_count=120)

        def enc1_side_effect(t, output_hidden_states=True):
            batch_size = t.shape[0]
            out = MagicMock()
            out.hidden_states = [torch.ones(batch_size, 77, 768) for _ in range(12)]
            return out

        def enc2_side_effect(t, output_hidden_states=True):
            batch_size = t.shape[0]
            out = MagicMock()
            out.hidden_states = [torch.ones(batch_size, 77, 1280) for _ in range(32)]
            out.text_embeds = torch.arange(batch_size * 1280, dtype=torch.float32).reshape(batch_size, 1280)
            return out

        pipe.text_encoder.side_effect = enc1_side_effect
        pipe.text_encoder_2.side_effect = enc2_side_effect

        res = PromptEncoder.encode(
            pipeline=pipe,
            prompt="long prompt",
            negative_prompt="neg",
            is_xl=True,
            device="cpu",
        )
        # 120 tokens -> 2 chunks -> (1, 154, 2048) and chunk-0 pooled (1, 1280)
        self.assertEqual(tuple(res["prompt_embeds"].shape), (1, 154, 2048))
        self.assertEqual(tuple(res["negative_prompt_embeds"].shape), (1, 154, 2048))
        self.assertEqual(tuple(res["pooled_prompt_embeds"].shape), (1, 1280))
        self.assertEqual(float(res["pooled_prompt_embeds"][0, 0]), 0.0)
        # Batched: each encoder called twice (once for prompt, once for negative_prompt)
        self.assertEqual(pipe.text_encoder.call_count, 2)
        self.assertEqual(pipe.text_encoder_2.call_count, 2)

    def test_batched_sd15_multichunk_shapes(self):
        PromptEncoder.clear_cache()
        pipe = MagicMock()
        pipe.text_encoder = MagicMock()
        pipe.tokenizer = DummyTokenizer(token_count=120)
        pipe.text_encoder.side_effect = lambda t: (torch.ones(t.shape[0], 77, 768),)

        res = PromptEncoder.encode(
            pipeline=pipe,
            prompt="long prompt",
            negative_prompt="neg",
            is_xl=False,
            device="cpu",
        )
        self.assertEqual(tuple(res["prompt_embeds"].shape), (1, 154, 768))
        self.assertEqual(tuple(res["negative_prompt_embeds"].shape), (1, 154, 768))
        self.assertEqual(pipe.text_encoder.call_count, 2)

    def test_lru_cache_eviction_order(self):
        PromptEncoder.clear_cache()
        pipe = MagicMock()
        pipe.text_encoder = MagicMock()
        pipe.tokenizer = DummyTokenizer(token_count=100)
        pipe.text_encoder.side_effect = lambda t: (torch.ones(t.shape[0], 77, 768),)

        orig_max = PromptEncoder._MAX_CACHE_SIZE
        PromptEncoder._MAX_CACHE_SIZE = 2
        try:
            PromptEncoder.encode(pipe, "p1", "n", False, "cpu")
            PromptEncoder.encode(pipe, "p2", "n", False, "cpu")
            # Refresh p1 so p2 becomes least-recently-used
            PromptEncoder.encode(pipe, "p1", "n", False, "cpu")
            # Insert p3 -> should evict p2, keeping p1 and p3
            PromptEncoder.encode(pipe, "p3", "n", False, "cpu")
            cached_prompts = [k[1] for k in PromptEncoder._cache.keys()]
            self.assertEqual(cached_prompts, ["p1", "p3"])
        finally:
            PromptEncoder._MAX_CACHE_SIZE = orig_max
            PromptEncoder.clear_cache()


if __name__ == "__main__":
    unittest.main()
