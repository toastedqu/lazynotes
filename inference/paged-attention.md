# PagedAttention

:::{div}
:class: trailhead

Inside a decoder · 3 of 3
:::

We've processed **The cat sat on**. Our block of GPU memory is full. The next block belongs to another request. Where do we write **the mat**?

```{figure} ../images/pilot/blocks.svg
:alt: In sentence order The cat sat on occupy logical block zero and the mat occupy block one. In physical memory the first block is at 7, the second at 2, and block 8 is occupied by another request.
:width: 100%

Follow the numbered tags. The first four words stay where they are. The next two land *earlier* in memory.
```

Each slot in this picture stands for a token's cached keys and values, not the word itself. We'll use four slots per block so we can see every one.

## Why not reserve a long row?

Suppose a server promises room for 1,024 tokens and reserves the entire row up front. If the request stops at six, it tied up 1,018 slots it never used. Reserving less creates a different problem. When a request grows, the space next door might be taken.

PagedAttention lets a request grow one block at a time. A block can go anywhere in the pool. The request keeps a short list of block numbers, its **block table**, in sentence order. Here the list is **[7, 2]**. {cite:p}`kwon2023efficient`

In this example, each layer has its own storage but uses the same table. Block 7 at layer 1 holds different vectors from block 7 at layer 2. Both hold the first four positions.

(find-mat)=
## Find *mat* without moving anything

Count from zero. *Mat* is at position 5. Every four positions start a new block, so divide 5 by 4. The quotient tells us which entry to read. The remainder tells us how far to step inside the block.

```{figure} ../images/pilot/lookup.svg
:alt: Position 5 divided by 4 gives index 1 and offset 1. Looking up index 1 in the table [7, 2] selects block 2. Offset 1 selects mat.
:width: 100%

Two different numbers happen to be 1 here. One picks the block. The other picks the slot.
```

For any position `i` and block size `B`, the entire address calculation is:

```python
entry, offset = divmod(i, B)
physical_block = table[entry]
```

The attention kernel uses these addresses as it reads the keys and values. It doesn't have to copy the two blocks into one long row first. The query still attends to the same tokens. Only their storage changed.

## How much space did we save?

For six positions we now hold eight slots, not 1,024. Only two are empty. With four-slot blocks, a nonempty request can leave at most three unused slots in its last block. Smaller blocks reduce that worst case but require more table entries.

Now process three more words: **and then slept**. Which one forces a new allocation? Suppose the next free block is 4.

:::{dropdown} Trace the next three writes
*And* and *then* fill offsets 2 and 3 in block 2. *Slept* is at position 8. Dividing by 4 gives entry 2, offset 0. Append block 4 to the table, making **[7, 2, 4]**. The first eight positions stay put.
:::

:::{div}
:class: takeaway

**Three different savings.** A KV cache saves recomputation. Grouped-query attention reduces bytes per token. Paging reduces unused allocation. Paging alone doesn't reduce the data in a live token or make full attention read fewer tokens.
:::

**Try it cold:** [Can you solve a different allocation problem?](#paging-drill)
