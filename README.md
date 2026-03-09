# Kernel Methods Data Challenge (2025-2026)

This repository contains my code and report for the [data challenge](https://www.kaggle.com/competitions/data-challenge-kernel-methods-2025-2026) of the MVA course *Machine learning with kernel methods*.

### Summary

In this data challenge, we are dealing with a 10-class image classification problem involving 32x32 RGB images, using a training set of 5000 samples and a test set of 2000 samples.
The objective is to gain practical understanding of kernel methods rather than maximize predictive accuracy.

To this end, we construct a learning framework from scratch without external machine learning libraries. Our approach is based on the Kernel SVM algorithm, adapted to this multi-class problem
using a one-vs-all strategy. Because raw pixel values fail to capture the underlying structure in images, we investigate the impact of various feature representation methods, capturing shape, color and
texture informations. Finally, we use a weighted sum of kernels to fuse these complementary data
representations into a single robust classifier, achieving 68.5% accuracy on the test data.

### Running the code

The data files are too heavy, and thus not present in this repo. In order to make the code work, one needs to add a directory named `data`, containing the files `Xtr.csv`, `Xte.csv` and `Ytr.csv`. 
Only then, you can run the python script `start.py`, which will reproduce my submission and save it in a `Yte.csv` file. Bear in mind that this could take quite some time (approx. 30 minutes) because of the training set size and the QP implementation.
