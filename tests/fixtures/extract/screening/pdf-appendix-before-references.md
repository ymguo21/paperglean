#### A NOTE ON STEP SIZES

#### FOR NOISY QUADRATICS

**Grace Hopper**<sup>1</sup> **Edsger Dijkstra**<sup>2</sup>

<sup>1</sup>First Institute <sup>2</sup>Second Institute

#### ABSTRACT

We show that the best constant step size for gradient descent on a noisy quadratic scales with the inverse of the noise level, and we confirm the scaling on small networks.

#### 1 INTRODUCTION

Choosing a step size is the first decision in training. We ask how noise changes the best choice.

#### 2 ANALYSIS

The expected loss after $T$ steps is a sum of a bias term and a variance term.

**Effective noise. Stochastic gradients add variance proportional to the step size.**

#### 3 EXPERIMENTS

We train small networks with five step sizes.

#### 4 DISCUSSION

The scaling holds for every architecture we tried.

#### APPENDIX CONTENTS

###### A Proofs

**14**

###### B Extra figures

**15**

#### A PROOFS

The bias term decays geometrically.

#### B EXTRA FIGURES

Loss curves for every run.

#### REFERENCES

Robert Gower and Guillaume Garrigos. Handbook of convergence theorems. 2023.
