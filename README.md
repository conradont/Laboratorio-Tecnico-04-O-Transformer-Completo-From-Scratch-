# Laboratorio Tecnico 04 - Transformer Completo "From Scratch"

Este laboratorio implementa um **Transformer completo (Encoder-Decoder)** em formato "from scratch", integrando as pecas construidas nos laboratorios anteriores:

- **Tarefa 1**: `scaled_dot_product_attention(Q, K, V, mask)` + **FFN** (expansao e ReLU) + **Add & Norm** (LayerNorm apos soma residual)
- **Tarefa 2**: bloco empilhavel do **Encoder**
- **Tarefa 3**: bloco empilhavel do **Decoder** (masked self-attention + cross-attention com memoria do encoder)
- **Tarefa 4**: inferencia auto-regressiva no Decoder, comecando em `<START>` ate gerar `<EOS>` (com vocabulario toy)

O código principal está em:

- `lab4_transformer_complete_from_scratch.py`

## Como o código se conecta ao enunciado

### Tarefa 1 - Atencao, FFN e Add & Norm

O arquivo implementa:

1. **Atencao Scaled Dot-Product**
   - Função: `scaled_dot_product_attention(Q, K, V, mask, d_k)`
   - Usa a fórmula:
     - `softmax((Q K^T) / sqrt(d_k) + mask) V`
   - A mascara e **adicionada nos scores** (por isso usa valores muito negativos, como `-1e9`, para "zerar o futuro" apos o softmax).

2. **FFN (Position-wise Feed-Forward Network)**
   - Função: `position_wise_feed_forward(...)`
   - Fluxo: `X @ W1 + b1` -> **ReLU** -> `@ W2 + b2`
   - Assim garante a expansão de dimensão (por exemplo, `d_model=32` para `d_ff=128`).

3. **Add & Norm**
   - Função: `add_and_norm(x, sublayer_out, gamma, beta, eps)`
   - Implementa exatamente:
     - `LayerNorm(x + Sublayer(x))`

### Tarefa 2 - Pilha do Encoder (empilhavel)

O bloco do Encoder está em:

- `class EncoderBlock`

O metodo `forward(X)` segue o fluxo pedido:

1. Self-Attention (Q, K, V vêm de `X`)
2. **Add & Norm** #1
3. FFN
4. **Add & Norm** #2

O Encoder empilha múltiplas instâncias desses blocos em:

- `TransformerFromScratch.encode(...)`

### Tarefa 3 - Pilha do Decoder (empilhavel)

O bloco do Decoder está em:

- `class DecoderBlock`

O método `forward(Y, Z)` segue o fluxo pedido:

1. **Masked Self-Attention**
   - Mascara causal criada por `create_causal_mask(tgt_len)`
   - Impede que o token na posição `i` "veja" posições `j > i`
2. **Add & Norm** #1
3. **Cross-Attention**
   - `Q` vem de `Y_norm1`
   - `K`/`V` vem de `Z` (memoria do Encoder)
4. **Add & Norm** #2
5. FFN + **Add & Norm** final #3

No final de `TransformerFromScratch.decode_probs(...)`, o Decoder aplica:

- Projecao linear para o tamanho do vocabulario
- `softmax` para converter logits em probabilidades

### Tarefa 4 - Inferencia auto-regressiva (do `<START>` ao `<EOS>`)

O loop está em:

- `TransformerFromScratch.generate_autoregressive(...)`

Fluxo:

1. Codifica a frase de entrada no Encoder: obtém `Z`
2. Inicia o Decoder com `[<START>]`
3. A cada iteração:
   - calcula `probs = decode_probs(...)`
   - escolhe `next_id = argmax(probs[0, -1, :])`
   - concatena esse token ao contexto do Decoder
4. Para ao gerar `<EOS>` ou quando atingir `max_steps`

## Como executar

No terminal (PowerShell), dentro de `Lab 4`:

```powershell
python "C:\Users\conra\Desktop\Lab 4\lab4_transformer_complete_from_scratch.py"
```

O script monta um Transformer "toy" com pesos aleatorios (nao treinados) e tenta gerar uma sequencia para o Encoder usando a frase:

- `Thinking Machines`

## Saída exemplo

Trecho de saída (como no seu terminal):

```text
======================================================================
Laboratorio Tecnico 04 - Transformer Completo (From Scratch)
======================================================================
Encoder (entrada simulada): Thinking Machines
Decoder (geracao auto-regressiva):
<START> <EOS>
```

## Observacoes importantes (por que pode parar rapido)

- Este Lab 4 **nao treina** o modelo; ele so executa o "forward" e a **inferencia auto-regressiva** com **pesos aleatorios**.
- Para facilitar a demonstracao do loop, existe um pequeno vies (`bias`) para favorecer o token `<EOS>` no vocabulario toy. Por isso, e normal o Decoder gerar uma frase curta (por exemplo, `<START> <EOS>`).

Se voce quiser que a geracao dure mais, o caminho tipico seria: reduzir esse vies, aumentar `max_steps` ou ajustar a inicializacao dos pesos.

