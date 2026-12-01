# 1. Markov chains

## Intuition

A regime model starts from the assumption that the market is always in one of $K$ states and that *where it goes next
depends only on where it is now*. Tomorrow's regime is drawn from a row of a transition matrix: a calm market tends to
stay calm, a crisis tends to persist for a while and then fade. Everything about the dynamics - how long regimes
last, how often each occurs in the long run, how quickly the system forgets its starting point - follows from that
matrix.

## Definitions

A sequence $s_1, s_2, \dots$ is a (time-homogeneous, first-order) Markov chain if

$$\Pr(s_{t+1}=j \mid s_t=i, s_{t-1},\dots,s_1) = \Pr(s_{t+1}=j \mid s_t=i) = P_{ij}.$$

$P$ is *row-stochastic*: $P_{ij}\ge 0$ and $\sum_j P_{ij}=1$. Write the distribution at time $t$ as a row vector
$p_t$ with $p_t(i)=\Pr(s_t=i)$. Conditioning on the previous state (law of total probability),

$$p_{t+1}(j) = \sum_i \Pr(s_t=i)\Pr(s_{t+1}=j\mid s_t=i) = \sum_i p_t(i)P_{ij}, \qquad\text{i.e.}\qquad p_{t+1}=p_tP .$$

Iterating gives $p_{t+n}=p_tP^n$; the entries of $P^n$ are $n$-step transition probabilities and
$P^{m+n}=P^mP^n$ (Chapman-Kolmogorov).

## The stationary distribution

A distribution $\pi$ with $\pi = \pi P$ does not change from one step to the next. For a finite chain in which every
state can reach every other (irreducible) and that is not periodic, $\pi$ exists, is unique, has $\pi_i>0$, and
$p_t\to\pi$ from any start (Perron-Frobenius). Three ways to compute it, all in `markov.stationary_distribution`:

1. **Linear system.** $\pi(P-I)=0$ is $K$ equations of rank $K-1$; replace one by $\sum_i\pi_i=1$ and solve
   $(P^\top - I)\pi^\top = 0$ with that row swapped in (least squares for robustness).
2. **Eigenvector.** $\pi^\top$ is the eigenvector of $P^\top$ for eigenvalue 1, rescaled to sum to one.
3. **Power iteration.** Repeat $p\leftarrow pP$. The error shrinks like $|\lambda_2|^n$, where $\lambda_2$ is the second
   largest eigenvalue modulus - slow for persistent regime chains.

**Known answer (two states).** With $P=\begin{pmatrix}1-p & p\\ q & 1-q\end{pmatrix}$, balance of flows
$\pi_1 p = \pi_2 q$ and $\pi_1+\pi_2=1$ give

$$\pi = \left(\frac{q}{p+q},\ \frac{p}{p+q}\right),\qquad \lambda_2 = 1-p-q .$$

`tests/test_markov.py` checks all three methods against this and against each other on random chains.

## How long does a regime last?

Leaving state $i$ is a sequence of independent trials with "stay" probability $P_{ii}$, so the sojourn time $D$ is
geometric:

$$\Pr(D=d) = P_{ii}^{\,d-1}(1-P_{ii}),\qquad \mathbb E[D]=\sum_{d\ge1} d\,P_{ii}^{d-1}(1-P_{ii}) = \frac{1}{1-P_{ii}} .$$

A daily persistence of 0.98 means an expected stay of 50 trading days. The geometric law has a strong implication:
the chance of leaving tomorrow does not depend on how long the regime has lasted (no "the crisis is getting old").
Whether real regimes behave like that is tested in the report (experiment E1, sojourn analysis); departures point to
semi-Markov models.

## Mean first-passage times

How many steps does it take to reach state $j$ from state $i$? First-step analysis: either the first move goes to $j$
(one step) or to some $k\ne j$, after which $M_{kj}$ more steps are expected:

$$M_{ij} = 1 + \sum_{k\ne j} P_{ik} M_{kj}\quad (i\ne j),\qquad M_{jj} = \frac{1}{\pi_j}\ \text{(Kac's lemma).}$$

Solving this for all pairs at once uses the fundamental matrix $Z=(I-P+\mathbf 1\pi)^{-1}$ (Kemeny and Snell):
$M_{ij} = (Z_{jj}-Z_{ij})/\pi_j$. The test suite checks the formula against the first-step equations and against a
Monte Carlo estimate.

## Estimating $P$ from an observed path

If the states are observed, the likelihood factorises over rows:
$L(P)=\prod_i\prod_j P_{ij}^{n_{ij}}$ with $n_{ij}$ the number of $i\to j$ moves. Maximise
$\sum_j n_{ij}\log P_{ij}$ subject to $\sum_j P_{ij}=1$ with a Lagrange multiplier $\lambda_i$:
$n_{ij}/P_{ij}=\lambda_i \Rightarrow P_{ij}=n_{ij}/n_{i\cdot}$. Each row is a multinomial proportion, so
$\operatorname{se}(\hat P_{ij}) = \sqrt{\hat P_{ij}(1-\hat P_{ij})/n_{i\cdot}}$ (`markov.fit_mle`). In an HMM the states are
*not* observed; chapter 5 replaces the counts $n_{ij}$ by their expectations.

## Tests

* **Is the chain really first-order (vs independent draws)?** The G-test
  $G = 2\sum_{ij} n_{ij}\log\frac{n_{ij}\,n}{n_{i\cdot}n_{\cdot j}}\sim\chi^2_{(K-1)^2}$ (`markov_order_test`; equals
  scipy's `chi2_contingency(..., lambda_="log-likelihood")`).
* **Did the matrix change between two periods?** Anderson and Goodman (1957): row by row, the $G\times K$ table of
  counts from the $G$ periods is a contingency table; summing the row statistics gives a $\chi^2$ test with
  $\sum_i(G_i-1)(m_i-1)$ degrees of freedom (`anderson_goodman_test`; matches scipy row by row).

## Numerical notes

* Persistent chains have $\lambda_2$ close to 1: power iteration needs $\log(\varepsilon)/\log\lambda_2$ steps
  (about 1,600 for $\lambda_2 = 0.99$ and $\varepsilon=10^{-7}$). The linear solve does not care.
* `np.linalg.eig` may return eigenvectors with complex round-off; take the real part and renormalise.
* Rows of estimated matrices can contain exact zeros (never-observed moves); add pseudo-counts (a Dirichlet prior)
  when a zero would be implausible.

![Convergence to the stationary law and geometric sojourns](figures/01_markov.png)
