# Gene Regulatory Network Inference in the Presence of Selection Bias and Latent Confounders
The dependencies among genes arise not only from regulatory relationships and latent confounders (such as non-coding RNAs), but also from overlooked biological constraints, such as survival mechanisms that act as selection. These constraints are supported by biological evidence showing differences in proliferation rates before and after perturbation. Without explicitly modeling such biological constraints, GRNI results can be biased, and the inferred networks may fail to predict whether a perturbation will produce a stable effect or lead to severe cell death due to selection.

This repository contains the code for the GISL (Gene regulatory network Inference in the presence of Selection bias and Latent confounders) algorithm. GISL identifies regulatory relationships, the existence of latent confounders, and the existence of selection bias.

---

## Run the following command for single-cell gene expression data

1. Get skeleton via FGES (https://www.cmu.edu/dietrich/philosophy/tetrad/use-tetrad/tetrad-python.html). Input: Observational gene expression data. Output: An adjacency matrix representing the skeleton.
```bash
python py-tetrad-main/pytetrad/run_continious.py
```

**Fast alternative (rough skeleton):** `run_markov_bes.py` is a rough but much faster version of step 1. Instead of running the full FGES forward (edge-adding) phase, which becomes very slow and memory-hungry for thousands of genes, it first estimates an undirected Markov network from the precision matrix (thresholded partial correlations), then prunes and orients it with BES (the backward phase of FGES). Use it when FGES is too slow or runs out of memory; the resulting skeleton is coarser than the FGES one.
```bash
python py-tetrad-main/pytetrad/run_markov_bes.py --data <expression.csv> --out <skeleton.csv> --penalty 20
```
2. Orient the direction among genes with interventional data. 

```bash
python GISL.py
```
## Run on your own dataset
+ Prepare gene expression data with `.h5ad` file. Then, collect observational data and interventional data into a dict, each in shape`(n_samples, n_vars)`.
+ Interventions can be both soft and hard for single variables.
+ `n_vars` should be the same across datasets, i.e., they measure the same set of variables.
+ `n_samples` can vary across datasets, and sample individuals do not need to be matched across datasets.

