# Signal detection

:::{div}
:class: trailhead

Perception and measurement · 2 of 3
:::

**Signal detection theory** separates the ability to distinguish two conditions from the willingness to report a signal. A higher hit rate alone can mean either. {cite:p}`green1966signal`

(decision-threshold)=
## Decision threshold

For [scene changes](change-blindness.md), a detector reports “changed” when its evidence score $s \geq \tau$. Lowering the threshold $\tau$ admits weaker evidence.

```{figure} ../images/evaluation/threshold.svg
:alt: Eight example scores. Changes score 3, 5, 6 and 8. Unchanged scenes score 1, 2, 4 and 7. Lowering the threshold from 5 to 3 adds one hit and one false alarm.
:width: 100%

Eight illustrative scores. The lower threshold adds a hit at score 3 and a false alarm at score 4.
```

**Source of scores.** A model can expose $s$ directly. Human evidence is hidden. Confidence ratings give an ordering; binary reports give only one operating point across trials.

(hit-rates)=
## Hit rate and false-alarm rate

Hits count “yes” reports on changed scenes. False alarms count “yes” reports on unchanged scenes. Each rate uses its own group as the denominator. At $\tau=5$:

$$
\begin{aligned}
H &= P(\text{yes}\mid\text{changed}) = 3/4,\\
F &= P(\text{yes}\mid\text{unchanged}) = 1/4.
\end{aligned}
$$

At $\tau=3$, $H=1$ and $F=1/2$. The ranking hasn't improved. Only the cutoff moved.

(sensitivity-criterion)=
## Sensitivity and response bias

Under the **equal-variance Gaussian model**, sensitivity $d'$ measures the distance between the means. Criterion $c$ measures the cutoff relative to their midpoint. Both use the common standard deviation as one unit. {cite:p}`stanislaw1999calculation`

```{figure} ../images/evaluation/separation.svg
:alt: Two equal-width bell curves. The gap between peaks is sensitivity. A cutoff to the right of their midpoint gives a positive, conservative criterion.
:width: 100%

Moving the cutoff changes the response bias. Moving the peaks apart at fixed width increases sensitivity.
```

For $z(p)=\Phi^{-1}(p)$, the standard normal quantile:

$$
\begin{aligned}
d' &= z(H)-z(F),\\
c &= -\tfrac12\big[z(H)+z(F)\big].
\end{aligned}
$$

At $\tau=5$, $z(0.75)\approx0.674$ and $z(0.25)\approx-0.674$. The estimates are **$d'\approx1.35$ and $c=0$**. A positive $c$ favors “no”; a negative $c$ favors “yes.”

**Model vs. sample.** The model's $d'$ stays fixed as the cutoff moves. Estimates from eight trials need not. Rates of 0 or 1 require a finite-sample correction before applying $z$. {cite:p}`hautus1995corrections`

:::{div}
:class: bridge

**ML evaluation** · One cutoff gives one pair $(F,H)$. The [ROC curve](../evaluation/roc.md) uses all cutoffs without assuming Gaussian scores.
:::
