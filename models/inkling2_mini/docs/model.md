# Inkling 2 Mini, as the official code computes it

Sources: `config.json`, `hf_quant_config.json` and the safetensors headers of `thinkingmachines/Inkling-2-Mini` revision `fcd43a4241eb71e9f56f5f4d4bb125438cc613d9`, and Hugging Face Transformers'
`modeling_inkling2_loop.py` (copy in `ref/official`). `ref/model.py` is our version of it; `tests/check_official.py` shows that both compute the same (1e-11 in f64, small random model, 48 applications,
in chunks, with a step back).

## Shapes

Hidden size 2,304. 24 layers: 5, 11, 17 and 23 attend to everything, the other 20 to the last 1,024 positions. Layers 6 to 17 run three times with the same weights: **48 layer applications per position**
(0 - 5, three times 6 - 17, 18 - 23).
24 query heads, 8 key / value heads, 128 dims each. 128 experts of 1,152 channels, 8 chosen per position, no shared expert, no dense MLP. Vocabulary 201,024 rows, 200,058 of them tokens; embedding and
head are two tables.

**The loop keeps a cache per pass.** Every application has its own keys, values and convolution states; applications that share a layer's weights share nothing else (`cache_offset` in the official code).
So a position stores 8 full-attention key / value sets (layers 5, 11 x 3, 17 x 3, 23) of 8 x 128 x 2 numbers, 32.8 KB in 16 bits, and there are 40 windows of 1,024 positions.

## The residual stream is a set of states

Six layers form a *block*. A block's layers add to one sum h; when the next block starts, h is normalised (RMS, no weight) and joins the *finished states*, and the new sum starts from the first attention
output alone, not from h. The first finished state is the embedding.

Every attention block and every expert block starts with a **mixing**: with a learned query g of the block,

    s_j = rms(state_j) for the finished states and for h;   p = softmax over j of g . s_j / 48;   u = sum p_j s_j

and works on `w * rms(u)` (w: the layer norm's weight). Layer 0's attention takes the embedding itself. The full-attention layers have three queries, one input each for q, k and v. After the last layer one more
mixing over all five states, the last norm, the head, and a soft cap `30 tanh(x / 30)` (which does not change which logit is the largest).

## Passes 2 and 3 of the loop

A pass starts again from the states before the loop (embedding and block 0). What the pass before made, blocks 1 and 2, comes in as **messages**: for every layer and for each of q, k, v and the experts' input a learned query mixes
the two (softmax over two states, as above) to m, and a **gate** puts it into the input u:

    z = D [rms(u) | rms(m)]   (64 numbers)      input = (1 - tanh(F z)) * u + tanh(G z) * m

In these passes q, k and v have inputs of their own in every layer.

## Attention

    q = clip(scale * W_q x_q)         clip: a head's vector is shortened to length sqrt(512) if it is longer      (full layers: then times tau(position) = 1 + 0.1 ln(max((t + 1) / 8192, 1)))
    k = clip(conv(W_k x_k))           conv: 4 taps over the positions, depthwise, plus the input itself, / sqrt(5)
    v = rms(conv(W_v x_v))            full layers: the taps are a constant per dim plus 4 numbers per head from the same input, / 3
    score(u) = q . k_u / sqrt(128) + r . P[distance]      r = clip8(scale * W_r x_q) (16 numbers per head; full layers: times tau), P a 16 x 1,024 table of the layer; only for distances below 1,024
    p = softmax over the positions and one more logit, the sink W_s x_q, whose value is zero
    o = W_o (sigmoid(W_g x_q) * sum p v)

There is no rotary embedding. The output goes through one more convolution over the positions (4 taps per hidden dim) before it is added.
Because q, k and r are clipped, |q . k| / sqrt(128) <= 45.3 (times tau in full layers).

## Experts

    s_e = sigmoid(R x)_e;  the 8 largest s_e + bias_e;  p_e = 8 s_e / (sum of the 8 s)
    y = sum over the 8 of p_e W2_e [ 4 tanh(g / 4) sigmoid(g) * 25 tanh(u / 25) ],   g, u = W1_e x, W3_e x

and again a convolution of 4 taps before the sum.

## The checkpoint's formats

| | |
|---|---|
| experts, layers 0 - 19 | NVFP4: 4-bit E2M1 codes {0, .5, 1, 1.5, 2, 3, 4, 6}, an E4M3 scale per 16 inputs of a row, an f32 factor per expert (`amax / outer_scale_denominator`); `w13` holds gate and up in alternate rows |
| experts, layers 20 - 23 | MXFP8: E4M3 codes, a power of two per 32 inputs |
| mixing queries, router biases | f32 |
| everything else | BF16 |

The Hugging Face code multiplies the experts out to BF16 and keeps the activations as they are. The GPU servers quantise the activations too (NVFP4 / MXFP8, per position). Our yardstick is the Hugging Face computation in f32 with the
exact values of the codes; `experiments/E1-numerics` says how far the BF16 chain and the quantised activations are from it.

## The draft model (`mtp.safetensors`, 0.64 GB, BF16; not used by this release)

A block of 8 positions (the last token and 7 masks) goes through 3 dense layers (24 heads, MLP 9,216) that see the block itself and keys and values made from the target's hidden states after applications 5, 23, 41 and 48
(layers 0 and 2 the last 1,024 positions, layer 1 all). A recurrent head of rank 256 then turns the 7 hidden vectors into 7 tokens, one after the other, with the target's own output table. Reference: vLLM `models/inkling2/nvidia/dspark.py`.
