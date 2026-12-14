# Interview practice

Answer aloud before opening the solution. If you get stuck, follow the link to the relevant picture. Try the same question tomorrow without looking.

## Can a future token leak through an earlier layer?

Position 2 can't read position 4 directly. Could it read position 1 in the next layer and pick up information about position 4 that way?

:::{dropdown} Check the reasoning
No. Every step backwards through the causal attention graph reaches only the same or an earlier position. Position 1 cannot carry information from position 4. This assumes the other operations, such as the feed-forward network, don't mix positions.

[Trace the mask](inference/attention.md)
:::

## Which change cuts the cache in half?

A model has 32 layers, 32 query heads and 8 KV heads. Each key and value has 128 elements at two bytes each. You serve four independent sequences of 4,096 tokens. What's the raw KV footprint? Would halving only the query head count halve it?

:::{dropdown} Check the estimate
Each token uses $2 \times 128 \times 2 \times 8 \times 32 = 131{,}072$ bytes. Across 16,384 tokens that's **2 GiB**. Query heads aren't stored. Halving KV heads to four would halve the raw footprint at fixed head width. Changing head sharing is an architectural change, not an allocator setting.

[Count the bytes per token](#cache-cost)
:::

(paging-drill)=
## Where does the next write go?

Block size is three. The table is `[9, 4, 6]`. Eight positions have been processed. Locate the latest cached position, then place the next two. Block 1 is free.

:::{dropdown} Check the addresses
The last cached position is 7, not 8. `divmod(7, 3)` gives `(2, 1)`, so read block 6, offset 1. Position 8 fills offset 2 in block 6. Position 9 needs a new block. Append 1 to the table and write at offset 0 there. No existing slot moves.

[Walk through the block table](#find-mat)
:::

[Return to the starting questions](intro.md)
