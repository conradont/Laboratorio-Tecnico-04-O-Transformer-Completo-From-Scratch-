"""
Laboratório Técnico 04: O Transformer Completo "From Scratch"

Implementa um Transformer Encoder-Decoder (sem treinamento) usando:
- NumPy (principal) e, opcionalmente, suporte a tensores PyTorch.
- Atenção Scaled Dot-Product com máscara opcional.
- FFN position-wise com expansão + ReLU.
- Add & Norm: LayerNorm(x + Sublayer(x)).
- EncoderBlock e DecoderBlock empilháveis.
- Loop auto-regressivo no Decoder até gerar <EOS>.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

try:
    import torch  # type: ignore

    _HAS_TORCH = True
except Exception:  # pragma: no cover
    torch = None
    _HAS_TORCH = False


# -----------------------------
# Utilidades de backend
# -----------------------------
def _is_torch_tensor(x: Any) -> bool:
    return _HAS_TORCH and isinstance(x, torch.Tensor)  # type: ignore[attr-defined]


def _backend_of(x: Any) -> str:
    return "torch" if _is_torch_tensor(x) else "numpy"


def _softmax(x: Any, axis: int = -1) -> Any:
    be = _backend_of(x)
    if be == "torch":
        x_max = torch.max(x, dim=axis, keepdim=True).values  # type: ignore[union-attr]
        exp_x = torch.exp(x - x_max)
        return exp_x / torch.sum(exp_x, dim=axis, keepdim=True)

    x_max = np.max(x, axis=axis, keepdims=True)
    exp_x = np.exp(x - x_max)
    return exp_x / np.sum(exp_x, axis=axis, keepdims=True)


def _matmul(a: Any, b: Any) -> Any:
    if _is_torch_tensor(a):
        return a @ b
    return a @ b


def _swapaxes(x: Any, axis1: int, axis2: int) -> Any:
    if _is_torch_tensor(x):
        return x.swapaxes(axis1, axis2)
    return np.swapaxes(x, axis1, axis2)


def _layer_norm(x: Any, gamma: Any, beta: Any, eps: float = 1e-6) -> Any:
    """
    LayerNorm na última dimensão:
    y = gamma * (x - mean) / sqrt(var + eps) + beta
    """
    if _is_torch_tensor(x):
        mean = torch.mean(x, dim=-1, keepdim=True)  # type: ignore[union-attr]
        var = torch.var(x, dim=-1, keepdim=True, unbiased=False)  # type: ignore[union-attr]
        x_hat = (x - mean) / torch.sqrt(var + eps)  # type: ignore[union-attr]
        return gamma * x_hat + beta

    mean = np.mean(x, axis=-1, keepdims=True)
    var = np.var(x, axis=-1, keepdims=True)
    x_hat = (x - mean) / np.sqrt(var + eps)
    return gamma * x_hat + beta


# -----------------------------
# Tarefa 1: Atenção + FFN + Add&Norm
# -----------------------------
def create_causal_mask(tgt_len: int, mask_value: float = -1e9) -> np.ndarray:
    """
    Retorna máscara causal [tgt_len, tgt_len]:
    - permitido (j <= i) => 0
    - futuro (j > i) => mask_value (aproxima -inf)
    """
    mask = np.triu(np.ones((tgt_len, tgt_len), dtype=bool), k=1)
    return np.where(mask, mask_value, 0.0).astype(np.float64)


def scaled_dot_product_attention(
    Q: Any,
    K: Any,
    V: Any,
    mask: Optional[Any] = None,
    d_k: Optional[int] = None,
) -> Any:
    """
    Attention(Q, K, V) = softmax((Q K^T) / sqrt(d_k) + mask) V

    Suporta Q/K/V com shape genérica:
    - Q: (..., seq_q, d_k)
    - K: (..., seq_kv, d_k)
    - V: (..., seq_kv, d_v)
    Resultado: (..., seq_q, d_v)

    A máscara é adicionada aos scores; deve ser broadcastável para
    (..., seq_q, seq_kv).
    """
    if d_k is None:
        d_k = int(Q.shape[-1])  # type: ignore[assignment]

    scores = _matmul(Q, _swapaxes(K, -2, -1)) / math.sqrt(d_k)

    if mask is not None:
        be = _backend_of(scores)
        if be == "torch":
            if isinstance(mask, np.ndarray):
                mask = torch.tensor(mask, dtype=scores.dtype, device=scores.device)  # type: ignore[union-attr]
            scores = scores + mask
        else:
            # NumPy
            if isinstance(mask, np.ndarray):
                scores = scores + mask
            else:
                # Caso mask venha como torch tensor mas Q é numpy (raro em uso normal).
                scores = scores + np.asarray(mask)

    attn_weights = _softmax(scores, axis=-1)
    return _matmul(attn_weights, V)


def position_wise_feed_forward(
    X: Any,
    W1: Any,
    b1: Any,
    W2: Any,
    b2: Any,
    activation: Callable[[Any], Any] = None,
) -> Any:
    """
    FFN(X) = activation(X W1 + b1) W2 + b2
    """
    if activation is None:
        activation = lambda t: (torch.maximum(t, torch.tensor(0.0, dtype=t.dtype, device=t.device))  # type: ignore[union-attr]
                                 if _is_torch_tensor(t)
                                 else np.maximum(t, 0.0))

    hidden = _matmul(X, W1) + b1
    activated = activation(hidden)
    return _matmul(activated, W2) + b2


def add_and_norm(
    x: Any,
    sublayer_out: Any,
    gamma: Any,
    beta: Any,
    eps: float = 1e-6,
) -> Any:
    return _layer_norm(x + sublayer_out, gamma=gamma, beta=beta, eps=eps)


# -----------------------------
# Tarefa 2: EncoderBlock
# -----------------------------
@dataclass
class EncoderBlockParams:
    # Self-attention projections
    Wq: np.ndarray
    Wk: np.ndarray
    Wv: np.ndarray
    # FFN
    W1: np.ndarray
    b1: np.ndarray
    W2: np.ndarray
    b2: np.ndarray
    # LayerNorm (gamma, beta) para 2 pontos
    ln1_gamma: np.ndarray
    ln1_beta: np.ndarray
    ln2_gamma: np.ndarray
    ln2_beta: np.ndarray


class EncoderBlock:
    def __init__(self, params: EncoderBlockParams, d_k: int):
        self.p = params
        self.d_k = d_k

    def forward(self, X: Any) -> Any:
        # Self-attention
        Q = _matmul(X, self.p.Wq)
        K = _matmul(X, self.p.Wk)
        V = _matmul(X, self.p.Wv)
        X_att = scaled_dot_product_attention(Q, K, V, mask=None, d_k=self.d_k)

        # Add & Norm #1
        X_norm1 = add_and_norm(X, X_att, self.p.ln1_gamma, self.p.ln1_beta)

        # FFN
        X_ffn = position_wise_feed_forward(X_norm1, self.p.W1, self.p.b1, self.p.W2, self.p.b2)

        # Add & Norm #2
        return add_and_norm(X_norm1, X_ffn, self.p.ln2_gamma, self.p.ln2_beta)


# -----------------------------
# Tarefa 3: DecoderBlock
# -----------------------------
@dataclass
class DecoderBlockParams:
    # Masked self-attention projections
    Wq_self: np.ndarray
    Wk_self: np.ndarray
    Wv_self: np.ndarray
    # Cross-attention projections
    Wq_cross: np.ndarray
    Wk_cross: np.ndarray
    Wv_cross: np.ndarray
    # FFN
    W1: np.ndarray
    b1: np.ndarray
    W2: np.ndarray
    b2: np.ndarray
    # LayerNorm (gamma, beta) para 3 pontos
    ln1_gamma: np.ndarray
    ln1_beta: np.ndarray
    ln2_gamma: np.ndarray
    ln2_beta: np.ndarray
    ln3_gamma: np.ndarray
    ln3_beta: np.ndarray


class DecoderBlock:
    def __init__(self, params: DecoderBlockParams, d_k: int, eos_bias: float = 0.0):
        self.p = params
        self.d_k = d_k
        self.eos_bias = eos_bias

    def forward(self, Y: Any, Z: Any) -> Any:
        """
        Fluxo exato (conforme enunciado):
        1) Masked Self-Attention
        2) Add & Norm
        3) Cross-Attention (Q vem de Y, K/V vêm de Z)
        4) Add & Norm
        5) FFN + último Add & Norm
        """
        batch, tgt_len, _ = Y.shape
        # Máscara causal para (tgt_len, tgt_len)
        causal_mask = create_causal_mask(tgt_len)

        # Masked Self-Attention
        Q = _matmul(Y, self.p.Wq_self)
        K = _matmul(Y, self.p.Wk_self)
        V = _matmul(Y, self.p.Wv_self)
        Y_att = scaled_dot_product_attention(Q, K, V, mask=causal_mask, d_k=self.d_k)
        Y_norm1 = add_and_norm(Y, Y_att, self.p.ln1_gamma, self.p.ln1_beta)

        # Cross-Attention
        Qc = _matmul(Y_norm1, self.p.Wq_cross)
        Kc = _matmul(Z, self.p.Wk_cross)
        Vc = _matmul(Z, self.p.Wv_cross)
        Y_ctx = scaled_dot_product_attention(Qc, Kc, Vc, mask=None, d_k=self.d_k)
        Y_norm2 = add_and_norm(Y_norm1, Y_ctx, self.p.ln2_gamma, self.p.ln2_beta)

        # FFN
        Y_ffn = position_wise_feed_forward(Y_norm2, self.p.W1, self.p.b1, self.p.W2, self.p.b2)
        return add_and_norm(Y_norm2, Y_ffn, self.p.ln3_gamma, self.p.ln3_beta)


# -----------------------------
# Modelo completo
# -----------------------------
@dataclass
class TransformerConfig:
    d_model: int = 64
    d_k: int = 64
    d_ff: int = 256
    n_encoder_layers: int = 2
    n_decoder_layers: int = 2
    max_seq_len: int = 64
    epsilon: float = 1e-6


class TransformerFromScratch:
    def __init__(
        self,
        vocab_size: int,
        config: TransformerConfig,
        seed: int = 42,
        eos_id: int = 2,
    ):
        self.vocab_size = vocab_size
        self.cfg = config
        self.eos_id = eos_id

        rng = np.random.default_rng(seed)

        # Embeddings
        self.embeddings = rng.standard_normal((vocab_size, config.d_model)).astype(np.float64) * 0.1

        # Positional encoding (senoidal)
        self.pos_encoding = self._build_positional_encoding(max_len=config.max_seq_len, d_model=config.d_model)

        # Encoder blocks
        self.encoder_blocks: List[EncoderBlock] = []
        for i in range(config.n_encoder_layers):
            p = self._init_encoder_block_params(rng=rng, scale=0.1)
            self.encoder_blocks.append(EncoderBlock(p, d_k=config.d_k))

        # Decoder blocks
        self.decoder_blocks: List[DecoderBlock] = []
        for i in range(config.n_decoder_layers):
            p = self._init_decoder_block_params(rng=rng, scale=0.1)
            self.decoder_blocks.append(DecoderBlock(p, d_k=config.d_k))

        # Linear projection to vocab + bias
        self.W_vocab = rng.standard_normal((config.d_model, vocab_size)).astype(np.float64) * 0.1
        self.b_vocab = rng.standard_normal((vocab_size,)).astype(np.float64) * 0.0
        # Bias para facilitar parada no toy: tende a aumentar logit do <EOS>
        self.b_vocab[eos_id] = 5.0

    @staticmethod
    def _build_positional_encoding(max_len: int, d_model: int) -> np.ndarray:
        pe = np.zeros((max_len, d_model), dtype=np.float64)
        position = np.arange(0, max_len, dtype=np.float64)[:, np.newaxis]
        div_term = np.exp(np.arange(0, d_model, 2, dtype=np.float64) * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = np.sin(position * div_term)
        pe[:, 1::2] = np.cos(position * div_term)
        return pe

    def _init_layer_norm_params(self, rng: np.random.Generator, d_model: int, scale: float = 1.0) -> Tuple[np.ndarray, np.ndarray]:
        gamma = np.ones((d_model,), dtype=np.float64) * scale
        beta = np.zeros((d_model,), dtype=np.float64)
        return gamma, beta

    def _init_encoder_block_params(self, rng: np.random.Generator, scale: float = 0.1) -> EncoderBlockParams:
        d_model = self.cfg.d_model
        d_k = self.cfg.d_k
        d_ff = self.cfg.d_ff

        Wq = rng.standard_normal((d_model, d_k)).astype(np.float64) * scale
        Wk = rng.standard_normal((d_model, d_k)).astype(np.float64) * scale
        Wv = rng.standard_normal((d_model, d_model)).astype(np.float64) * scale  # V -> d_model

        W1 = rng.standard_normal((d_model, d_ff)).astype(np.float64) * scale
        b1 = np.zeros((d_ff,), dtype=np.float64)
        W2 = rng.standard_normal((d_ff, d_model)).astype(np.float64) * scale
        b2 = np.zeros((d_model,), dtype=np.float64)

        ln1_gamma, ln1_beta = self._init_layer_norm_params(rng, d_model, scale=1.0)
        ln2_gamma, ln2_beta = self._init_layer_norm_params(rng, d_model, scale=1.0)

        return EncoderBlockParams(
            Wq=Wq,
            Wk=Wk,
            Wv=Wv,
            W1=W1,
            b1=b1,
            W2=W2,
            b2=b2,
            ln1_gamma=ln1_gamma,
            ln1_beta=ln1_beta,
            ln2_gamma=ln2_gamma,
            ln2_beta=ln2_beta,
        )

    def _init_decoder_block_params(self, rng: np.random.Generator, scale: float = 0.1) -> DecoderBlockParams:
        d_model = self.cfg.d_model
        d_k = self.cfg.d_k
        d_ff = self.cfg.d_ff

        # Masked self-attention projections
        Wq_self = rng.standard_normal((d_model, d_k)).astype(np.float64) * scale
        Wk_self = rng.standard_normal((d_model, d_k)).astype(np.float64) * scale
        Wv_self = rng.standard_normal((d_model, d_model)).astype(np.float64) * scale

        # Cross-attention projections
        Wq_cross = rng.standard_normal((d_model, d_k)).astype(np.float64) * scale
        Wk_cross = rng.standard_normal((d_model, d_k)).astype(np.float64) * scale
        Wv_cross = rng.standard_normal((d_model, d_model)).astype(np.float64) * scale

        # FFN
        W1 = rng.standard_normal((d_model, d_ff)).astype(np.float64) * scale
        b1 = np.zeros((d_ff,), dtype=np.float64)
        W2 = rng.standard_normal((d_ff, d_model)).astype(np.float64) * scale
        b2 = np.zeros((d_model,), dtype=np.float64)

        ln1_gamma, ln1_beta = self._init_layer_norm_params(rng, d_model, scale=1.0)
        ln2_gamma, ln2_beta = self._init_layer_norm_params(rng, d_model, scale=1.0)
        ln3_gamma, ln3_beta = self._init_layer_norm_params(rng, d_model, scale=1.0)

        return DecoderBlockParams(
            Wq_self=Wq_self,
            Wk_self=Wk_self,
            Wv_self=Wv_self,
            Wq_cross=Wq_cross,
            Wk_cross=Wk_cross,
            Wv_cross=Wv_cross,
            W1=W1,
            b1=b1,
            W2=W2,
            b2=b2,
            ln1_gamma=ln1_gamma,
            ln1_beta=ln1_beta,
            ln2_gamma=ln2_gamma,
            ln2_beta=ln2_beta,
            ln3_gamma=ln3_gamma,
            ln3_beta=ln3_beta,
        )

    def _embed_ids(self, ids: List[int]) -> np.ndarray:
        # (seq_len, d_model)
        return self.embeddings[np.array(ids, dtype=np.int64)]

    def _with_pos_encoding(self, X: np.ndarray) -> np.ndarray:
        # X: (batch, seq_len, d_model)
        seq_len = X.shape[1]
        return X + self.pos_encoding[:seq_len][np.newaxis, :, :]

    def encode(self, encoder_input_ids: List[int]) -> np.ndarray:
        # batch=1
        src_emb = self._embed_ids(encoder_input_ids)[np.newaxis, :, :]
        X = self._with_pos_encoding(src_emb)
        for block in self.encoder_blocks:
            X = block.forward(X)
        return X  # Z

    def decode_probs(self, decoder_input_ids: List[int], Z: np.ndarray) -> np.ndarray:
        # batch=1
        tgt_emb = self._embed_ids(decoder_input_ids)[np.newaxis, :, :]
        Y = self._with_pos_encoding(tgt_emb)
        for block in self.decoder_blocks:
            Y = block.forward(Y, Z)

        # Linear + Softmax
        logits = _matmul(Y, self.W_vocab) + self.b_vocab  # (batch, tgt_len, vocab)
        probs = _softmax(logits, axis=-1)
        return probs

    def generate_autoregressive(
        self,
        encoder_input_ids: List[int],
        start_id: int,
        eos_id: int,
        id_to_token: Dict[int, str],
        max_steps: int = 20,
    ) -> List[str]:
        Z = self.encode(encoder_input_ids)

        decoder_ids: List[int] = [start_id]
        generated_tokens: List[str] = [id_to_token[start_id]]

        step = 0
        while step < max_steps:
            probs = self.decode_probs(decoder_ids, Z)  # (1, len, vocab)
            next_id = int(np.argmax(probs[0, -1, :]))
            decoder_ids.append(next_id)
            generated_tokens.append(id_to_token.get(next_id, f"token_{next_id}"))
            step += 1
            if next_id == eos_id:
                break

        return generated_tokens


# -----------------------------
# Script de execução (Tarefa 4)
# -----------------------------
def build_toy_vocab() -> Tuple[Dict[str, int], Dict[int, str]]:
    tokens = [
        "<PAD>",
        "<START>",
        "<EOS>",
        "Thinking",
        "Machines",
        "word_0",
        "word_1",
        "word_2",
        "word_3",
        "word_4",
        "word_5",
    ]
    token_to_id = {t: i for i, t in enumerate(tokens)}
    id_to_token = {i: t for t, i in token_to_id.items()}
    return token_to_id, id_to_token


def encode_sentence(sentence: str, token_to_id: Dict[str, int]) -> List[int]:
    # Tokenização simplificada por espaço (toy sequence).
    ids = []
    for tok in sentence.strip().split():
        if tok in token_to_id:
            ids.append(token_to_id[tok])
        else:
            # fallback para um token genérico
            ids.append(token_to_id.get("word_0", 0))
    return ids


def main() -> None:
    vocab_to_id, id_to_token = build_toy_vocab()

    # Config do toy Transformer
    cfg = TransformerConfig(
        d_model=32,
        d_k=32,
        d_ff=128,
        n_encoder_layers=2,
        n_decoder_layers=2,
        max_seq_len=64,
    )

    START_ID = vocab_to_id["<START>"]
    EOS_ID = vocab_to_id["<EOS>"]

    model = TransformerFromScratch(
        vocab_size=len(vocab_to_id),
        config=cfg,
        seed=42,
        eos_id=EOS_ID,
    )

    # Tarefa 4.2: encoder_input simulando "Thinking Machines"
    encoder_sentence = "Thinking Machines"
    encoder_input_ids = encode_sentence(encoder_sentence, vocab_to_id)

    # Tarefa 4.1/4.3: Loop auto-regressivo até <EOS>
    generated = model.generate_autoregressive(
        encoder_input_ids=encoder_input_ids,
        start_id=START_ID,
        eos_id=EOS_ID,
        id_to_token=id_to_token,
        max_steps=20,
    )

    print("=" * 70)
    print("Laboratório Técnico 04 — Transformer Completo (From Scratch)")
    print("=" * 70)
    print(f"Encoder (entrada simulada): {encoder_sentence}")
    print("Decoder (geração auto-regressiva):")
    print(" ".join(generated))


if __name__ == "__main__":
    main()

