# 3. The backward algorithm and smoothing

## Intuition

The filter answers "given everything up to today, which regime is the market in today?". Looking back at history allows
better: whether 3 March 2020 was the start of a crisis is clearer once 16 March has been seen. The backward pass
collects the evidence that the *future* carries about each past day.

## Derivation

Define $\beta_t(i) = p(x_{t+1:T}\mid s_t=i)$, with $\beta_T(i)=1$. Conditioning on $s_{t+1}$:

$$\beta_t(i)=\sum_j \Pr(s_{t+1}=j\mid s_t=i)\,p(x_{t+1}\mid s_{t+1}=j)\,p(x_{t+2:T}\mid s_{t+1}=j)
=\sum_j A_{ij}\,b_j(x_{t+1})\,\beta_{t+1}(j).$$

Because $x_{1:t}$ and $x_{t+1:T}$ are independent given $s_t$,
$p(x_{1:T}, s_t=i)=\alpha_t(i)\beta_t(i)$, so the **smoothed** probability is

$$\gamma_t(i)=\Pr(s_t=i\mid x_{1:T})=\frac{\alpha_t(i)\beta_t(i)}{p(x_{1:T})}.$$

The same argument for a pair of consecutive states gives the quantity EM needs (chapter 5):

$$\xi_t(i,j)=\Pr(s_t=i,s_{t+1}=j\mid x_{1:T})=\frac{\alpha_t(i)\,A_{ij}\,b_j(x_{t+1})\,\beta_{t+1}(j)}{p(x_{1:T})}.$$

## Scaling

With the filter's normalisers $c_t$, define $\hat\beta_t = \beta_t/\prod_{s>t}c_s$. Then

$$\hat\beta_t(i)=\frac{1}{c_{t+1}}\sum_jA_{ij}\,b_j(x_{t+1})\,\hat\beta_{t+1}(j),\qquad
\gamma_t(i)=\hat\alpha_t(i)\hat\beta_t(i),\qquad
\xi_t(i,j)=\frac{\hat\alpha_t(i)A_{ij}b_j(x_{t+1})\hat\beta_{t+1}(j)}{c_{t+1}}.$$

The scale factors cancel exactly because $\prod_{s\le t}c_s\prod_{s>t}c_s = p(x_{1:T})$, so $\gamma_t$ sums to one
without further normalisation (the code renormalises anyway to absorb round-off). The row-maximum shift of chapter 2
is reused so that $b_j(x_{t+1})/c_{t+1}$ is computed as $\tilde b_j/\tilde c$.

## What the figure shows

In the forward-backward figure of chapter 2: the filtered probability (blue) reacts to each large observation and
flickers; the backward log-ratio $\log\hat\beta_t(1)/\hat\beta_t(0)$ (purple) is positive when the *next* days look
like the volatile state; their product, the smoothed probability (red), switches earlier and holds steadier.

## Implementation and checks

`posterior_reference` (NumPy) and `_backward_xi_nb` (compiled; accumulates $\sum_t\xi_t$ in the same loop) - both
checked against enumeration of every path for small $T$ (marginals and pair marginals to $10^{-12}$) and against
`hmmlearn`'s `score_samples` posteriors ($10^{-9}$).

## The trap

Smoothed probabilities use data after day $t$. A chart of smoothed probabilities that "turns red right at the start
of every crisis" is not evidence that the model could have warned anyone - that is chapter 10, and the reason every
real-time result in this project uses filtered probabilities from parameters estimated on past data only.
