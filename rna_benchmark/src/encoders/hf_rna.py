"""Adapters for open-source RNA foundation models (RNA-FM, RiNALMo, UTR-LM, SpliceBERT, mRNABERT, CodonBERT, ERNIE-RNA, Evo)."""

from __future__ import annotations

import logging
from typing import List, Optional

import torch

from .base import BaseRNAEncoder, pool_hidden_states, to_kmer_string


class HFAutoRNAEncoder(BaseRNAEncoder):
    """Generic HuggingFace `AutoModel` + `AutoTokenizer` adapter for RNA/DNA language models.

    Supports:
    - `multimolecule/*` unified HF checkpoints (rnafm, rinalmo, utrlm, splicebert, ernierna, etc.)
    - Official HuggingFace checkpoints (`trust_remote_code=True` when required)
    - 1-mer raw strings, space-separated 1-mer strings (`space_separate_chars=True`),
      overlapping k-mers (`kmer=6, kmer_stride=1`), and non-overlapping codons (`kmer=3, kmer_stride=3`).
    """

    def __init__(
        self,
        base_model_path: str,
        tokenizer_path: Optional[str] = None,
        features_mode: str = "mean_pooling",
        alphabet: str = "RNA",
        kmer: int = -1,
        kmer_stride: int = 1,
        space_separate_chars: bool = False,
        max_tokenizer_len: Optional[int] = None,
        trust_remote_code: bool = True,
        sliding_window_size: int = 0,
        sliding_window_stride: int = 0,
        **kwargs,
    ):
        super().__init__(
            features_mode=features_mode,
            alphabet=alphabet,
            sliding_window_size=sliding_window_size,
            sliding_window_stride=sliding_window_stride,
        )
        if not base_model_path:
            raise ValueError("HFAutoRNAEncoder requires a non-empty `base_model_path`.")

        from transformers import AutoModel, AutoTokenizer

        tok_source = tokenizer_path or base_model_path
        logging.info(
            "Initializing HFAutoRNAEncoder (model=%s, alphabet=%s, kmer=%d)",
            base_model_path,
            alphabet,
            kmer,
        )
        # Try importing `multimolecule` if installed so its custom AutoModel classes register
        try:
            import multimolecule  # noqa: F401
        except ImportError:
            pass

        self.tokenizer = AutoTokenizer.from_pretrained(
            tok_source, trust_remote_code=trust_remote_code
        )
        if self.tokenizer.pad_token is None and self.tokenizer.eos_token is not None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.base_model = AutoModel.from_pretrained(
            base_model_path, trust_remote_code=trust_remote_code
        )
        cfg = self.base_model.config
        self.output_dim = int(
            getattr(cfg, "hidden_size", None)
            or getattr(cfg, "d_model", None)
            or getattr(cfg, "embed_dim", None)
        )
        self.kmer = kmer
        self.kmer_stride = kmer_stride
        self.space_separate_chars = space_separate_chars
        self.max_tokenizer_len = max_tokenizer_len
        self.base_model_path = base_model_path

    def _preprocess_texts(self, sequences: List[str]) -> List[str]:
        seqs = self.format_sequence_alphabet(sequences)
        if self.kmer > 0:
            return [to_kmer_string(s, k=self.kmer, stride=self.kmer_stride) for s in seqs]
        if self.space_separate_chars:
            return [" ".join(list(s)) for s in seqs]
        return seqs

    def encode_batch(self, sequences: List[str]) -> torch.Tensor:
        device = next(self.base_model.parameters()).device
        texts = self._preprocess_texts(sequences)

        tok_kwargs = {
            "padding": True,
            "return_tensors": "pt",
            "return_special_tokens_mask": (self.features_mode == "mean_pooling_no_special"),
        }
        if self.max_tokenizer_len and self.max_tokenizer_len > 0:
            tok_kwargs["truncation"] = True
            tok_kwargs["max_length"] = self.max_tokenizer_len

        encoded = self.tokenizer(texts, **tok_kwargs)
        input_ids = encoded["input_ids"].to(device)
        attention_mask = encoded.get("attention_mask")
        if attention_mask is not None:
            attention_mask = attention_mask.to(device)
        special_mask = (
            encoded["special_tokens_mask"].to(device)
            if "special_tokens_mask" in encoded
            else None
        )

        model_kwargs = {"input_ids": input_ids}
        if attention_mask is not None:
            model_kwargs["attention_mask"] = attention_mask

        outputs = self.base_model(**model_kwargs)
        hidden = (
            outputs.last_hidden_state
            if hasattr(outputs, "last_hidden_state")
            else outputs[0]
        )
        return pool_hidden_states(
            hidden,
            attention_mask=attention_mask,
            features_mode=self.features_mode,
            special_tokens_mask=special_mask,
        )


class NativeRNAFMEncoder(BaseRNAEncoder):
    """Adapter for the official `rna-fm` pip package (`fm.pretrained.rna_fm_t12()`)."""

    def __init__(
        self,
        base_model_path: Optional[str] = None,
        features_mode: str = "mean_pooling",
        sliding_window_size: int = 0,
        sliding_window_stride: int = 0,
        **kwargs,
    ):
        super().__init__(
            features_mode=features_mode,
            alphabet="RNA",
            sliding_window_size=sliding_window_size,
            sliding_window_stride=sliding_window_stride,
        )
        try:
            import fm
        except ImportError as exc:
            raise ImportError(
                "Package `rna-fm` is not installed. Either `pip install rna-fm` to use "
                "`encoder_type: rna_fm_native` or use `encoder_type: rna_fm` (HF multimolecule/rnafm)."
            ) from exc

        if base_model_path:
            self.base_model, self.alphabet_obj = fm.pretrained.rna_fm_t12(base_model_path)
        else:
            self.base_model, self.alphabet_obj = fm.pretrained.rna_fm_t12()
        self.batch_converter = self.alphabet_obj.get_batch_converter()
        self.output_dim = 640

    def encode_batch(self, sequences: List[str]) -> torch.Tensor:
        device = next(self.base_model.parameters()).device
        formatted = self.format_sequence_alphabet(sequences)
        data = [(f"s{i}", seq) for i, seq in enumerate(formatted)]
        _, _, batch_tokens = self.batch_converter(data)
        batch_tokens = batch_tokens.to(device)

        padding_idx = self.alphabet_obj.padding_idx
        attention_mask = (batch_tokens != padding_idx).float()
        res = self.base_model(batch_tokens, repr_layers=[12])
        hidden = res["representations"][12]
        return pool_hidden_states(hidden, attention_mask=attention_mask, features_mode=self.features_mode)
