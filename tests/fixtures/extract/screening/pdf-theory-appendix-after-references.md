<!-- page 1 -->

# LEARNING SPARSE LINEAR MAPS WITH SHALLOW ATTENTION: CRITICAL POINTS AND LIM-

ITS

**Ada Lovelace & Alan Turing** <sup>∗</sup> Department of Computing, Example University

ada@example.edu

## ABSTRACT

We study how a one-layer linear attention model learns a sparse linear map in context. We characterize the critical points of the training loss, show that the global minimizer averages the demonstrations, and prove that this average fails on bijective tasks. Experiments on synthetic data and small language models agree with the theory.

## 1 INTRODUCTION

In-context learning lets a model solve a new task from a few examples in its prompt. Why this works for attention models is not settled, and the shallow linear case is the simplest place to look.

We make three contributions. First, we characterize the critical points of a linear attention layer trained on sparse regression. Second, we show that its minimizer averages the demonstrations. Third, we prove that the average cannot represent bijections.

**Theory of in-context learning. Recent analyses have shown that attention layers can simulate gradient descent**

steps on the prompt, which links in-context learning to classical optimization.

## 2 SETTING: SPARSE LINEAR REGRESSION WITH LINEAR ATTENTION

**Notations: We write [n] = {1, · · · , n}. The Hadamard product is denoted by ◦.**

We draw $x_i \sim \mathcal{N}(0, I_d)$ and $w$ with $s$ nonzero entries, and set $y_i = w^\top x_i$.

$$Z_{l}=Z_{l-1}+\tfrac{1}{n}VZM(Z^{\top}QZ).$$

### Theorem 1 (Critical points).

Every critical point of the loss has the averaging form, up to a rescaling of the value matrix.

## 3 LIMITS ON BIJECTION TASKS

**Proposition 2. Assume the task is a bijection on a vocabulary of size k. Then the averaging model errs with**

probability at least $1 - 1/k$.

<!-- page 7 -->

12

## 4 EXPERIMENTS

We train the model on synthetic regression and evaluate two small language models.

| Method | Accuracy |
|---|---|
| Averaging | 0.41 |
| Ours | 0.77 |

Table 1: Accuracy on bijection tasks.

## 5 CONCLUSION, LIMITATIONS, AND FUTURE WORK

The averaging view explains when in-context learning succeeds and when it must fail. Our analysis covers only one layer.

## ACKNOWLEDGMENTS

We thank the reviewers.

## REFERENCES

Kwangjun Ahn, Xiang Cheng, Hadi Daneshmand, and Suvrit Sra. Transformers learn to implement preconditioned gradient descent for in-context learning. 2023.

Shivam Garg, Dimitris Tsipras, Percy Liang, and Gregory Valiant. What can transformers learn in-context? 2022.

### Notation

## A PROOF OF THEOREM 1

We expand the loss and set its gradient to zero.

## B ADDITIONAL EXPERIMENTS

More results on larger vocabularies.
