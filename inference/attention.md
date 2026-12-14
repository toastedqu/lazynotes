# Causal attention

:::{div}
:class: trailhead

Inside a decoder · 1 of 3
:::

Read **The cat sat**. Now add **on**. You might rethink where the cat was sitting. Can the model go back and update its representation of *sat*?

```{figure} ../images/pilot/mask.svg
:alt: Four query rows. The reads only itself. Cat reads The and cat. Sat reads The, cat and sat. Only the new row, on, can read all four.
:width: 100%

Read across a row. Adding *on* opens a new row, not a new view for *sat*.
```

In a standard causal decoder, **no**. A decoder predicts the next token from the tokens it has already read. Here, we'll treat each word as one token.

The decoder processes the sentence through a stack of layers. At each layer, attention lets a position read itself and earlier positions, never later ones. This restriction is the **causal mask**. Even a route through another word can't bring information back from the future.

Why impose that rule? During training we already have the whole sentence. We want the row for *sat* to help predict *on*. If that row could read *on*, we'd be showing it the answer. The mask lets us train all rows together without giving the game away. {cite:p}`vaswani2017attention`

(one-row)=
## Among the words it can read, which ones matter?

Zoom in on the *sat* row in one attention head. A head is one way to mix information from tokens. Several heads run in parallel, so the same row can pick up different patterns.

Each position produces three vectors from its current state. The **query** is used to search. A **key** is what the query matches against. A **value** is the information that gets mixed into the result.

For *sat*, we need one query, three keys and three values. Suppose the query matches the key for *cat* most strongly. What actually comes through?

```{figure} ../images/pilot/mix.svg
:alt: The query at sat gives The, cat and sat weights of one quarter, one half and one quarter. One coordinate of their values is 2, 8 and 2. The contributions sum to 5.
:width: 100%

Toy numbers for one coordinate. The tallest bar belongs to *cat*. It contributes 4 of the 5 output units.
```

Where did the fractions come from? The head takes a dot product between the query at *sat* and each allowed key. It divides each score by the square root of the key dimension to keep the scores from growing too large with width.

Suppose the scaled scores are $0,\ln 2,0$. **Softmax** first exponentiates them, giving $1,2,1$. Then it divides by their sum, 4. Now we have the fractions in the picture. A masked position gets no share.

The head multiplies each value by its share and adds the results:

$$
\tfrac14(2)+\tfrac12(8)+\tfrac14(2)=5.
$$

That's one coordinate of one head, not a probability of the next word. Other heads mix other signals. The decoder combines them, processes the result through more layers, and finally scores possible next tokens.

## Change one thing

Keep the query and keys fixed. Replace the value coordinate for *cat* with 0. Does the head pay less attention to *cat*?

:::{dropdown} Check your prediction
No. Its weight stays at one half. Its contribution falls to zero, so the result becomes 1. A high weight and a large contribution are different things.
:::

The next row will need the old keys and values. But look at the triangle again: none of the old rows can change.

**Next:** [Which computations can we skip when the model generates another token?](kv-cache.md)
