**A Short Workshop Paper on Sampling**

Ada Example

**Abstract.** We propose a sampler that halves the number of model calls on image benchmarks.

**1 Introduction.** Diffusion models need many sampling steps. We show how to skip half of them without visible loss.

The idea is to reuse the previous step's noise estimate when it changes slowly.

**2 Method**

We measure the change between consecutive noise estimates and skip a step when it is small.

**3 Results**

On two benchmarks the sampler matches the baseline quality with half the calls.

**4 Conclusion:** Reusing noise estimates is a free speed-up for diffusion sampling.

**References**

[1] J. Ho, A. Jain, and P. Abbeel. Denoising diffusion probabilistic models. 2020.
