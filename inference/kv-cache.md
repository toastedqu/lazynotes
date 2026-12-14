# KV cache

:::{div}
:class: trailhead

Inside a decoder · 2 of 3
:::

The model reads **The cat sat** and predicts **on**. There are four words on screen. How many positions has the model stored?

```{figure} ../images/pilot/cache.svg
:alt: Prefill computes three pairs of keys and values and predicts on. The next pass keeps those three pairs, writes a fourth for on, then predicts the.
:width: 100%

The word on the right is the output of this pass. It becomes input to the next one.
```

**Three.** Sampling *on* gives us a token ID. The model hasn't processed that ID yet. Its key and value don't exist until the next forward pass.

## What survives a pass?

Imagine generating the sentence without a cache. First we run the model on *The cat sat*. Then we run it on *The cat sat on*. That's four positions of work on the second pass, even though three positions have exactly the same inputs as before.

The [causal mask](attention.md) is the reason we can skip that work. The old positions can't see *on*. With the same model, positions and prefix, the earlier states stay the same at every layer. So do their keys and values.

(cache-read)=
## Why keep K and V, but not Q?

During **prefill**, the model processes the prompt together. At each layer it saves one key and one value per position per KV head. These saved vectors are the **key–value cache**.

During **decode**, we feed in just *on*. At each layer, the model makes a new query, key and value. It adds the new key and value to that layer's cache. Then the new query reads all four positions, including itself. {cite:p}`kwon2023efficient`

```{figure} ../images/pilot/read.svg
:alt: The new query from on scores four keys. The resulting four weights mix the corresponding four values. There is no input for an old query.
:width: 100%

The old queries already did their job. Only the new query asks a question this time.
```

The first pass needed old queries to build the prompt's states. Future passes don't need those queries again. They need the keys to compute weights and the values to mix, just as in the [worked example](#one-row).

(cache-cost)=
## Why can a long conversation still feel slow?

The model **writes one position but reads the whole history** for full attention. Double the context and the new query has twice as many keys to score. The cache trades repeated computation for storage and memory traffic.

Count the bytes for one example model. One key and one value each have 128 numbers. At two bytes per number, that's $2 \times 128 \times 2 = 512$ bytes per KV head. With 8 KV heads and 32 layers, one token costs:

$$
512 \times 8 \times 32 = 131{,}072\ \text{bytes} = 128\ \text{KiB}.
$$

At 8,192 tokens that's **1 GiB for one sequence**, before allocation overhead. Count KV heads, not query heads: in grouped-query attention, several query heads share one KV head. {cite:p}`ainslie2023gqa`

## Now edit the prompt

Replace *cat* with *dog*, keeping the token boundaries fixed. Which stored positions can you safely reuse?

:::{dropdown} Check your prediction
Only *The* is guaranteed reusable. *Dog* has a new input. *Sat* is spelled the same, but it can read *dog* instead of *cat*. Its later-layer keys and values may change. Reuse depends on an unchanged prefix, not on matching words in isolation.
:::

**Next:** [How do you store a growing cache without knowing when the sentence will end?](paged-attention.md)
