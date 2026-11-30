"""Adapters for mainstream RNA foundation models benchmarked in BEACON, RnaBench, RNA-Scope, and mRNABench.

Covers:
  - `multimolecule/*` models via `RnaTokenizer` + `AutoModel`:
    RiNALMo (giga/mega), RNA-FM, mRNA-FM, RNAErnie, ERNIE-RNA, RNA-MSM, RNABERT,
    SpliceBERT (1024 / human.510), UTR-LM (mrl / te_el), 3UTRBERT (3mer..6mer)
  - `Orthrus` (`quietflamingo/orthrus-base-4-track`): Mamba full-length mRNA foundation model
  - `CodonBERT` (`lhallee/CodonBERT`) & generic HuggingFace `AutoModel` checkpoints
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional

import torch
from torch.nn.utils.rnn import pad_sequence

from .base import BaseRNAEncoder, pool_hidden_states, to_kmer_string


class HFAutoRNAEncoder(BaseRNAEncoder):
    """Unified adapter for `multimolecule/*` and standard HuggingFace RNA foundation models."""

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

        tok_source = tokenizer_path or base_model_path
        logging.info(
            "Initializing HFAutoRNAEncoder (model=%s, alphabet=%s, kmer=%d)",
            base_model_path,
            alphabet,
            kmer,
        )

        is_multimolecule = str(base_model_path).startswith("multimolecule/")
        if is_multimolecule:
            try:
                import multimolecule  # noqa: F401
                from multimolecule import AutoModel as MMAutoModel
                from multimolecule import RnaTokenizer
            except ImportError as exc:
                raise ImportError(
                    f"Model '{base_model_path}' requires `multimolecule`. "
                    "Install it in `hf_rna_bench` via `pip install multimolecule`."
                ) from exc
            self.tokenizer = RnaTokenizer.from_pretrained(tok_source)
            self.base_model = MMAutoModel.from_pretrained(base_model_path)
        else:
            from transformers import AutoModel, AutoTokenizer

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


class OrthrusEncoder(BaseRNAEncoder):
    """Adapter for Orthrus (`quietflamingo/orthrus-base-4-track`), Mamba mRNA foundation model.

    Orthrus achieved top performance on full-length mature mRNA tasks (TE, MRL, Half-Life,
    Subcellular Localization) in mRNABench. Uses 4-channel ACGT one-hot input (`U -> T`).
    """

    _BASE_TO_CHANNEL: Dict[str, int] = {"A": 0, "C": 1, "G": 2, "T": 3}

    def __init__(
        self,
        base_model_path: str = "quietflamingo/orthrus-base-4-track",
        features_mode: str = "mean_pooling",
        trust_remote_code: bool = True,
        **kwargs,
    ):
        super().__init__(features_mode=features_mode, alphabet="DNA")
        from transformers import AutoModel

        logging.info("Initializing OrthrusEncoder from %s", base_model_path)
        self.base_model = AutoModel.from_pretrained(
            base_model_path, trust_remote_code=trust_remote_code
        )
        cfg = self.base_model.config
        self.output_dim = int(getattr(cfg, "ssm_model_dim", 256))
        self.base_model_path = base_model_path

    def _batch_one_hot_acgt(self, sequences: List[str], device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        formatted = self.format_sequence_alphabet(sequences)  # uppercase + U->T
        tensors: List[torch.Tensor] = []
        lengths: List[int] = []
        for s in formatted:
            oh = torch.zeros((len(s), 4), dtype=torch.float32)
            for i, ch in enumerate(s):
                c_idx = self._BASE_TO_CHANNEL.get(ch)
                if c_idx is not None:
                    oh[i, c_idx] = 1.0
            tensors.append(oh)
            lengths.append(len(s))
        padded = pad_sequence(tensors, batch_first=True, padding_value=0.0).to(device)
        len_tensor = torch.tensor(lengths, dtype=torch.long, device=device)
        return padded, len_tensor

    def encode_batch(self, sequences: List[str]) -> torch.Tensor:
        device = next(self.base_model.parameters()).device
        padded_oh, lengths = self._batch_one_hot_acgt(sequences, device=device)
        if hasattr(self.base_model, "representation") and self.features_mode.startswith("mean"):
            return self.base_model.representation(padded_oh, lengths, channel_last=True)

        hidden = self.base_model(padded_oh, channel_last=True)
        max_len = hidden.size(1)
        mask = (torch.arange(max_len, device=device)[None, :] < lengths[:, None]).float()
        return pool_hidden_states(hidden, attention_mask=mask, features_mode=self.features_mode)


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
