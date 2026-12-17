# Almost-sure convergence of Q-learning

A study of the convergence proof of **Q-learning** by Watkins & Dayan (1992), with a numerical illustration in Python.

Supervised research project, first year of the MSc in Mathematics and Applications (Université Paris-Saclay).

## Contents

| | |
|---|---|
| [`report/q_learning_convergence.pdf`](report/q_learning_convergence.pdf) | Written report (in French): detailed walkthrough of the proof |
| [`q_learning_convergence.ipynb`](q_learning_convergence.ipynb) | Notebook: stochastic grid world, exact $Q^*$ by value iteration, tabular Q-learning and experiments |

## The theorem

Q-learning updates one state-action pair at a time, from sampled transitions only (it never sees the transition probabilities or the mean rewards):

$$Q_n(x_n, a_n) = Q_{n-1}(x_n, a_n) + \alpha_n \Big[ r_n + \gamma \max_b Q_{n-1}(y_n, b) - Q_{n-1}(x_n, a_n) \Big].$$

**Theorem (Watkins & Dayan, 1992).** In a finite MDP with bounded rewards, if every pair $(x, a)$ is tried infinitely often and the learning rates satisfy the Robbins-Monro conditions

$$\sum_i \alpha_{n^i(x,a)} = \infty, \qquad \sum_i \alpha_{n^i(x,a)}^2 < \infty \qquad \text{for all } (x, a),$$

then $Q_n(x, a) \to Q^*(x, a)$ almost surely, for all $(x, a)$.

**Idea of the proof.** The authors build an auxiliary MDP, the *Action-Replay Process* (ARP), from the sequence of observed transitions, seen as a deck of cards that is replayed at random. By construction, $Q_n$ is exactly the optimal action-value function of the ARP at level $n$ (Lemma A). The ARP's rewards and transition probabilities converge almost surely to those of the real process (stochastic approximation, Lemma B.3), and close dynamics give close values over a finite horizon (Lemma B.4). Discounting controls what happens beyond that horizon (Lemma B.1). The report details each step.

## Numerical illustration

A 4×4 grid world with walls, two traps (reward −1) and a goal (+1). Each move fails with probability 0.2 (the agent slips sideways), rewards carry bounded random noise, and γ = 0.8. The exact $Q^*$ is computed by value iteration, then Q-learning is run for $10^6$ steps with ε-greedy exploration (ε = 0.3) and several learning rates $\alpha_k = 1/k^\omega$, where $k$ counts the visits to the pair being updated.

![Convergence of Q-learning](figures/convergence.png)

- With **Robbins-Monro step sizes** ($1/2 < \omega \le 1$), the error $\|Q_n - Q^*\|_\infty$ keeps decreasing, as the theorem predicts.
- With a **constant step size** α = 0.1, the second condition fails ($\sum \alpha^2 = \infty$): the error stops decreasing and $Q_n$ keeps fluctuating around $Q^*$, driven by the noise of the last samples.
- The choice of $\omega$ matters in practice: $\omega = 1$ is very cautious, so later samples weigh little and the error decreases slowly. The theorem guarantees convergence, but says nothing about its speed.

![Learned policy](figures/policy.png)

The greedy policy of the learned $Q_n$ ($\omega = 0.8$, one run) matches the optimal policy almost everywhere. The only mistake (in red) is in the top-right corner, a rarely visited cell where two actions have almost the same value ($Q^*$ differs by less than 0.02).

## Run it

```bash
pip install -r requirements.txt
jupyter notebook q_learning_convergence.ipynb
```

The notebook is already executed, so the results can be read directly on GitHub. Running it again takes about two minutes and saves the figures in `figures/`.

## Reference

C. J. C. H. Watkins and P. Dayan, *Technical Note: Q-Learning*, Machine Learning 8, 279–292 (1992).

---
Malek
