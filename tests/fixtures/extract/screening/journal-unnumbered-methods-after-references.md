Article https://doi.org/10.1000/example.2025.1

# Protein language models predict enzyme stability

Received: 1 January 2025

Accepted: 2 June 2025

Published online: 3 July 2025

Check for updates

Marie Curie & Rosalind Franklin

Enzymes used in industry must stay folded at high temperatures. Here we show that a protein language model fine-tuned on a small set of measurements predicts melting temperatures across families it has not seen, and that its errors concentrate on proteins with long disordered regions.

Stability limits most industrial uses of enzymes. Measuring melting temperatures is slow, so predicting them from sequence would let engineers screen many more variants than they can test in the laboratory today.

Earlier predictors relied on structure, which is often unavailable for new enzymes. We ask whether sequence alone is enough when a large pretrained model supplies the representation.

## Results

### Fine-tuning on few measurements

The model reaches a rank correlation of 0.7 with 500 training proteins.

### Errors concentrate on disordered regions

Proteins with long disordered regions have the largest errors.

## Discussion

Sequence models can screen enzyme variants before any experiment.

## References

1. Smith, J. Thermal stability of enzymes. J. Enzymes 1, 1–10 (2020).

2. Doe, A. Language models of proteins. Nat. Proteins 2, 11–20 (2021).

## Methods

### Data

We collected melting temperatures from public databases.

## Data availability

The data are available from the authors.

## Competing interests

The authors declare no competing interests.
