# Change blindness

:::{div}
:class: trailhead

Consciousness · A visual experiment
:::

Look at the harbor. Switch to **Blank**, then **B**. Go back through **Blank** to **A**. One detail changes. Can you find it without comparing the pictures side by side?

::::::{div}
:class: experiment

:::::{tab-set}
::::{tab} A
```{image} ../images/pilot/harbor-a.svg
:width: 100%
:alt: View A. Two boats on the water, hills in the distance and a lighthouse at right. A description of the change follows the experiment.
```
::::

::::{tab} Blank
```{image} ../images/pilot/blank.svg
:width: 100%
:alt: A plain gray interval between views.
```
::::

::::{tab} B
```{image} ../images/pilot/harbor-b.svg
:width: 100%
:alt: View B. Two boats on the water, hills in the distance and a lighthouse at right. A description of the change follows the experiment.
```
::::
:::::
::::::

Now switch directly between **A** and **B**. Did anything jump out this time?

:::{dropdown} Show the change
The small boat on the left loses its gold sail. Look just to the right of its mast. Switch once more. Even if you missed it at first, it may be hard to miss now.
:::

## Why does the blank make a difference?

When something disappears, a sudden change in brightness or color can draw attention to its location. A blank interrupts the entire scene. When everything reappears, the changed region no longer has that unique cue.

In the original *flicker* experiments, observers sometimes needed many alternations to find a large change. This failure to notice a visible difference is called **change blindness**. {cite:p}`rensink1997see`

Our manual version illustrates the idea. It doesn't measure your attention. You chose the timing, and on the second try you already knew the scene better.

(two-explanations)=
## What does a missed change tell us about experience?

Imagine you didn't report the change. What would have to happen between seeing the first picture and saying “a sail is missing”?

```{figure} ../images/pilot/compare.svg
:alt: Both paths begin with a sail in view A. In one path, the detail does not survive the blank. In the other, the detail survives but is not compared with B. Both end with no change reported.
:width: 100%

The same answer can come from different failures. Neither path tells us directly what the first view felt like.
```

Maybe the sail never entered a durable memory. Or maybe information about it survived, but you didn't compare the relevant parts of the two views. These are just two possibilities. Even a successful comparison might fail to produce a report. A single “no” cannot locate the failure.

## How could we tell the accounts apart?

On new scenes, first ask whether anything changed. Then offer two possible versions of an object. Ask which one was in the first picture.

For the harbor, offer a **gold sail** and a **red sail**. Why not offer the boat with no second sail? Someone who remembers only B could rule it out by elimination. With two colors absent from B, remembering B alone doesn't help. Vary which color was correct and include unchanged trials so a change isn't guaranteed.

**Predict:** If people reliably choose the original above chance on missed trials, which explanation gets weaker?

:::{dropdown} Check the inference
The claim that *no* distinguishing information survived gets weaker. A later choice could use information that never supported a change report. It doesn't prove the observer consciously saw the detail. Chance performance wouldn't prove absence either: the probe itself could be insensitive.
:::

## What would this mean for a machine?

Imagine a vision model that stores a feature for the sail. A separate classifier can decode it from the first frame's stored state. The model's normal output still says “nothing changed.”

Two theories motivate different questions. Recurrent processing theory asks about feedback within perceptual processing. Global workspace theory asks how selected information becomes available to other processes. Neither question is answered by finding a decodable feature. {cite:p}`lamme2006towards,baars1988cognitive,butlin2023consciousness`

Hold the stored features fixed and give the reporting module an explicit comparison of the two frames. If reports improve, you've learned something about the model's access to information. **You haven't established that it experienced the sail.**

**Next investigation:** What result would distinguish a system that uses global broadcast from one that solves this task with a dedicated comparator?

[Return to the starting questions](../intro.md)
