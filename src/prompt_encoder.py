"""Prompt Encoder Module.

Deep module encapsulating text tokenization, long-prompt chunking (>77 tokens),
and embedding synthesis for both SDXL (Dual-CLIP: ViT-L + ViT-G) and SD 1.5.
"""

from collections import OrderedDict
import logging
from typing import Any, Dict, List, Tuple

import torch

log = logging.getLogger(__name__)


class PromptEncoder:
    """Encode prompts and negative prompts of unlimited length (>77 tokens) via chunking with an LRU cache."""

    _cache: OrderedDict[Tuple[int, str, str, bool, str], Dict[str, Any]] = OrderedDict()
    _MAX_CACHE_SIZE: int = 16
    _CLIP_MAX_TOKENS: int = 77
    _CHUNK_CONTENT_SIZE: int = 75

    @classmethod
    def clear_cache(cls) -> None:
        """Clear all cached embeddings."""
        cls._cache.clear()

    @staticmethod
    def _cache_key(
        pipeline: Any, prompt: str, negative_prompt: str, is_xl: bool, device: str
    ) -> Tuple[int, str, str, bool, str]:
        return id(getattr(pipeline, "text_encoder", None)), prompt, negative_prompt, is_xl, device

    @classmethod
    def is_cached(cls, pipeline: Any, prompt: str, negative_prompt: str, is_xl: bool, device: str) -> bool:
        """Tell whether `encode` can answer without running the text encoders."""
        return cls._cache_key(pipeline, prompt, negative_prompt, is_xl, device) in cls._cache

    @classmethod
    def encode(
        cls,
        pipeline: Any,
        prompt: str,
        negative_prompt: str,
        is_xl: bool,
        device: str,
    ) -> Dict[str, Any]:
        """Encode text prompts into embedding tensors for a diffusion pipeline.

        Returns:
            Dict of embedding kwargs for the pipeline:
            - For SDXL: prompt_embeds, negative_prompt_embeds, pooled_prompt_embeds, negative_pooled_prompt_embeds
            - For SD 1.5: prompt_embeds, negative_prompt_embeds
            - Or an empty dict {} if encoding fails, so the pipeline uses standard handling.
        """
        cache_key = cls._cache_key(pipeline, prompt, negative_prompt, is_xl, device)

        if cache_key in cls._cache:
            cls._cache.move_to_end(cache_key)
            log.info("PromptEncoder: Reusing cached embeddings (saved 50-80ms)")
            return cls._cache[cache_key]

        try:
            if is_xl:
                result = cls._encode_sdxl(pipeline, prompt, negative_prompt, device)
            else:
                result = cls._encode_sd15(pipeline, prompt, negative_prompt, device)

            if "prompt_embeds" in result:
                if len(cls._cache) >= cls._MAX_CACHE_SIZE:
                    cls._cache.popitem(last=False)
                cls._cache[cache_key] = result

            return result
        except Exception as e:
            log.error("Failed to encode prompt, falling back to standard: %s", e, exc_info=True)
            return {}

    @classmethod
    def _tokenize_to_chunks(cls, tokenizer: Any, text: str) -> List[List[int]]:
        """Tokenize text into token IDs and split into 75-token chunks (excluding BOS/EOS)."""
        ids = tokenizer(text, truncation=False, return_tensors="pt").input_ids[0]
        bos, eos = tokenizer.bos_token_id, tokenizer.eos_token_id
        clean_tokens = [t for t in ids.tolist() if t not in (bos, eos)]
        chunks = [
            clean_tokens[i:i + cls._CHUNK_CONTENT_SIZE]
            for i in range(0, len(clean_tokens), cls._CHUNK_CONTENT_SIZE)
        ]
        return chunks or [[]]

    @classmethod
    def _chunks_to_batch_tensor(
        cls,
        tokenizer: Any,
        chunks: List[List[int]],
        target_chunks: int,
        device: str,
    ) -> torch.Tensor:
        """Pack chunks into a batched tensor of shape (target_chunks, 77) for a single GPU forward pass."""
        bos = tokenizer.bos_token_id
        eos = tokenizer.eos_token_id
        pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos

        rows: List[List[int]] = []
        for idx in range(target_chunks):
            chunk = chunks[idx] if idx < len(chunks) else []
            row = [bos] + chunk + [eos]
            row.extend([pad] * (cls._CLIP_MAX_TOKENS - len(row)))
            rows.append(row)

        return torch.tensor(rows, dtype=torch.long, device=device)

    @classmethod
    def _encode_sdxl(
        cls,
        pipeline: Any,
        prompt: str,
        negative_prompt: str,
        device: str,
    ) -> Dict[str, Any]:
        """SDXL Dual-CLIP (CLIP ViT-L + CLIP ViT-G) Encoding with Batched Chunking"""
        tokenizer_1 = pipeline.tokenizer
        tokenizer_2 = pipeline.tokenizer_2
        text_encoder_1 = pipeline.text_encoder
        text_encoder_2 = pipeline.text_encoder_2

        p_chunks_1 = cls._tokenize_to_chunks(tokenizer_1, prompt)
        p_chunks_2 = cls._tokenize_to_chunks(tokenizer_2, prompt)
        n_chunks_1 = cls._tokenize_to_chunks(tokenizer_1, negative_prompt)
        n_chunks_2 = cls._tokenize_to_chunks(tokenizer_2, negative_prompt)

        max_chunks = max(len(p_chunks_1), len(p_chunks_2), len(n_chunks_1), len(n_chunks_2))
        t1 = cls._chunks_to_batch_tensor(tokenizer_1, p_chunks_1, max_chunks, device)
        t2 = cls._chunks_to_batch_tensor(tokenizer_2, p_chunks_2, max_chunks, device)
        nt1 = cls._chunks_to_batch_tensor(tokenizer_1, n_chunks_1, max_chunks, device)
        nt2 = cls._chunks_to_batch_tensor(tokenizer_2, n_chunks_2, max_chunks, device)

        with torch.inference_mode():
            p_emb1 = text_encoder_1(t1, output_hidden_states=True).hidden_states[-2]
            n_emb1 = text_encoder_1(nt1, output_hidden_states=True).hidden_states[-2]

            enc_2_p_out = text_encoder_2(t2, output_hidden_states=True)
            p_emb2 = enc_2_p_out.hidden_states[-2]
            pooled_p_embed = enc_2_p_out.text_embeds[:1]

            enc_2_n_out = text_encoder_2(nt2, output_hidden_states=True)
            n_emb2 = enc_2_n_out.hidden_states[-2]
            pooled_n_embed = enc_2_n_out.text_embeds[:1]

        p_emb1_flat = p_emb1.reshape(1, -1, p_emb1.shape[-1])
        p_emb2_flat = p_emb2.reshape(1, -1, p_emb2.shape[-1])
        n_emb1_flat = n_emb1.reshape(1, -1, n_emb1.shape[-1])
        n_emb2_flat = n_emb2.reshape(1, -1, n_emb2.shape[-1])

        return {
            "prompt_embeds": torch.cat([p_emb1_flat, p_emb2_flat], dim=-1),
            "negative_prompt_embeds": torch.cat([n_emb1_flat, n_emb2_flat], dim=-1),
            "pooled_prompt_embeds": pooled_p_embed,
            "negative_pooled_prompt_embeds": pooled_n_embed,
        }

    @classmethod
    def _encode_sd15(
        cls,
        pipeline: Any,
        prompt: str,
        negative_prompt: str,
        device: str,
    ) -> Dict[str, Any]:
        """SD 1.5 CLIP Encoding with Batched Chunking"""
        tokenizer = pipeline.tokenizer
        text_encoder = pipeline.text_encoder

        p_chunks = cls._tokenize_to_chunks(tokenizer, prompt)
        n_chunks = cls._tokenize_to_chunks(tokenizer, negative_prompt)

        max_chunks = max(len(p_chunks), len(n_chunks))
        t = cls._chunks_to_batch_tensor(tokenizer, p_chunks, max_chunks, device)
        nt = cls._chunks_to_batch_tensor(tokenizer, n_chunks, max_chunks, device)

        with torch.inference_mode():
            p_emb = text_encoder(t)[0]
            n_emb = text_encoder(nt)[0]

        return {
            "prompt_embeds": p_emb.reshape(1, -1, p_emb.shape[-1]),
            "negative_prompt_embeds": n_emb.reshape(1, -1, n_emb.shape[-1]),
        }
