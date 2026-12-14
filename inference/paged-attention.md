# PagedAttention

:::{div}
:class: trailhead

Inside a decoder · 3 of 3
:::

**PagedAttention** stores a sequence's [KV cache](kv-cache.md) in fixed-size blocks allocated on demand. A block table preserves token order even when the physical blocks are scattered. {cite:p}`kwon2023efficient`

```{figure} ../images/pilot/blocks.svg
:alt: The cat sat on occupies physical block 7. Block 8 is occupied, so the next two words, the mat, occupy block 2.
:width: 100%

The block table is $[7,2]$. Growth into block 2 leaves the first four positions in place.
```

(find-mat)=
## Address translation

For zero-based token position $i$, block size $B$ and block table $T$:

$$
\begin{aligned}
\text{physical block}&=T[\lfloor i/B\rfloor],\\
\text{slot within block}&=i\bmod B.
\end{aligned}
$$

```{figure} ../images/pilot/lookup.svg
:alt: Position 5 divided by 4 gives index 1 and offset 1. Table entry 1 selects block 2. Offset 1 selects mat.
:width: 100%

For *mat*, the quotient selects the second table entry. The remainder selects the second slot.
```

The attention kernel reads the blocks directly through the table. No contiguous copy is required. Paging changes where the vectors live, not which tokens participate in attention.

(block-waste)=
## Allocation overhead

A nonempty sequence of length $n$ needs $\lceil n/B\rceil$ private blocks. With only the last block partially filled:

$$
\text{unused slots}=B\lceil n/B\rceil-n < B.
$$

Six tokens in four-slot blocks leave **two** empty slots. Reserving 1,024 slots upfront would leave **1,018**. Smaller blocks reduce worst-case waste but increase the number of table entries.

:::{div}
:class: bridge

**Serving costs** · [KV head sharing](#cache-cost) reduces bytes per token. Paging reduces unused capacity. Neither removes the need to read the full history in dense attention.
:::
