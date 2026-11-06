# Mamba–DeltaNet Hybrid: Design and Hypothesis

## Architecture

- I use 8 pre-norm residual blocks with `d_model = 256` and the layer pattern **`M D M D M D M D`**: interleaved, with Mamba first in every pair.
- `M` is a Mamba block exactly as in my pure Mamba model: selective SSM, `expand = 2`, `d_state = 16`, causal conv of width 4, no MLP.
- `D` is a DeltaNet block exactly as in my pure DeltaNet model: 8 heads, SiLU + L2-normalised q/k, sigmoid β, short convs, chunk size 64. It is followed by a SwiGLU MLP with hidden size 640.
- The embeddings, output head, training data, optimiser, schedule, token budget and greedy recurrent decoding are identical to my pure models.
- The hybrid has about 4.82M parameters, against 4.76M (Transformer), 4.85M (Mamba) and 4.79M (DeltaNet), so any difference comes from the design and not from model size.

## What each layer type contributes

**Mamba.** The state is diagonal, and its decay and input gate depend on the current token (Δ, B, C are computed from x). Each channel keeps an exponentially weighted summary of the recent past and can choose to hold it or reset it. That makes Mamba good at local, content-dependent context: the current partial word, character n-gram statistics, and position or phase within a word or segment. It is weak at exact key→value retrieval over long ranges. Its writes are additive superpositions, so it cannot address or overwrite a specific association, and recall degrades as more items are stored.

**DeltaNet.** The state is a `d_k × d_v` associative matrix updated by the delta rule `S ← S + β k (v − Sᵀk)ᵀ`. Writes correct the error in what is already stored, and reads are queries `Sᵀq`. That gives strong associative recall (retrieving a value stored under a matching key earlier in the sequence). There is no decay, so it cannot forget selectively by position, and local structure comes only from its width-4 convolutions. Recall is only as good as its keys, and keys computed from nearly token-local features are poor at telling contexts apart.

## Hypothesis and reasoning for the arrangement

Decrypting the stream needs two capabilities:
1. **Local modelling**: the cipher neighbourhood, plaintext n-grams, and the current position.
2. **Recall**: reusing material seen earlier in the paragraph, such as entity names and words that repeat in Wikipedia text, and any symbol mapping that stays consistent within a line.

Mamba is suited to (1) and DeltaNet to (2), so I expect combining them to beat either alone.

- **Mamba before DeltaNet in each pair.** I place a Mamba layer directly before every DeltaNet layer so that the DeltaNet keys and queries are computed from features Mamba has already enriched with selective local context, such as "the last few characters of the current word". Retrieval is then keyed on recent context, which is the induction-head mechanism (a previous-token feature, then a match, then a copy) that pure linear RNNs struggle to learn.
- **Repeated alternation.** I alternate the two layer types four times. Each later Mamba layer can fold the information retrieved by the DeltaNet layer before it back into local context, and each later DeltaNet layer can then do a second-hop retrieval on those refined features.

## Predictions (to be checked in the report)

- **P1.** At matched parameters and training tokens, the hybrid gets lower validation loss and higher character and word accuracy than both pure Mamba and pure DeltaNet.
- **P2.** The hybrid's advantage grows with position inside a line. Positions ≥ 256, where repeated words have appeared earlier, show a larger gap than the first 64 positions, and on short title lines all models perform about the same.
- **P3.** The hybrid closes most of the gap to the Transformer but does not beat it, because at window length 512 attention retrieves exactly and has no limit on state size.

I will check these using validation loss curves, character and word accuracy, precision, recall, F1 and Levenshtein distance on validation and test, character accuracy broken down by position bucket, parameter count and FLOPs per token.

## Note on the data

My analysis of the provided ciphertext found that, once the 18 inserted punctuation symbols are removed, it is length-aligned with the plaintext but statistically independent of it. Per-line IoC is 1/63, and the conditional mutual information with every local context I tested is at the shuffled baseline. If this holds, any model can only recover the length and must predict each character from the plaintext it has already produced. Decryption then reduces to a length-conditioned character language model, and the predictions above apply to that model. Recalling earlier words within a paragraph, which is the hybrid's intended advantage, would become the main thing separating the architectures.
