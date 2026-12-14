# ROC and AUC

:::{div}
:class: trailhead

Perception and measurement · 3 of 3
:::

The **receiver operating characteristic (ROC)** curve shows the trade-off between hits and false alarms across thresholds. **Area under the curve (AUC)** summarizes how well the scores rank positives above negatives.

(roc-curve)=
## ROC curve

Each threshold $\tau$ gives one point: false-positive rate on the horizontal axis, true-positive rate on the vertical axis. These are the [false-alarm and hit rates](#hit-rates) from signal detection.

```{figure} ../images/evaluation/roc.svg
:alt: For thresholds 5 and 3 the ROC passes through (0.25, 0.75) and (0.5, 1). Each changed scene adds a vertical step and each unchanged scene a horizontal step.
:width: 100%

Lowering the cutoff from 5 to 3 adds a false alarm at score 4, then a hit at score 3.
```

Four changed and four unchanged scenes, no ties. Each newly accepted change moves the curve up by 0.25. Each newly accepted unchanged scene moves it right by 0.25.

**Operating point.** If at most one in four unchanged scenes may trigger a false alarm, threshold 5 catches three of four changes. Threshold 3 catches all four but exceeds the budget.

(auc-ranking)=
## AUC as a ranking probability

For independent scores $S_+$ from a positive and $S_-$ from a negative, a correct ordering earns one point. A tie earns half. {cite:p}`hanley1982meaning`

$$
\mathrm{AUC}=P(S_+>S_-)+\tfrac12 P(S_+=S_-).
$$

```{figure} ../images/evaluation/pairs.svg
:alt: Positive scores 3, 5, 6 and 8 beat respectively 2, 3, 3 and 4 of the negative scores 1, 2, 4 and 7. Twelve of sixteen pairs are correctly ranked.
:width: 100%

Each cell compares one changed scene with one unchanged scene. Twelve wins in sixteen pairs give AUC = 0.75.
```

**Why the area matches.** Each column corresponds to one horizontal ROC step of width 0.25. Its winning fraction is the step height:

$$
\mathrm{AUC}=\tfrac14\left(\tfrac14+\tfrac34+1+1\right)=0.75.
$$

**Limit.** A strictly increasing transformation preserves the ranking and AUC. It can change the meaning of a numerical cutoff. AUC alone specifies neither a decision threshold nor calibrated probabilities.

:::{div}
:class: bridge

**Perception** · A score can distinguish scenes without producing a correct report. [Change blindness](#two-explanations) separates evidence about the scene from evidence about experience.
:::
