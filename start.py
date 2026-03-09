import pandas as pd
import numpy as np

from kernel_methods import (
    rbf_kernel,
    chi_2_kernel,
    train_multiclass_svm
)

from vision_utils import (
    img_reshape,
    HOG,
    learn_bin_edges_color_hists,
    color_histogram,
    LBP
)

N_BINS_HOG = 18
CELL_SIZE_HOG = 8
BLOCK_SIZE_HOG = 3
GAMMA_RBF_HOG = 1.4
WEIGHT_K_HOG = 0.56

N_BINS_PER_CHANNEL_COLOR_HIST = 8
GAMMA_CHI2_COLOR_HIST = 1.2
WEIGHT_K_COLOR = 0.18

CELL_SIZE_LBP = 10
GAMMA_RBF_LBP = 6.0
WEIGHT_K_LBP = 0.28

LAMBDA = 1e-6


## IMPORT DATA FROM CSV
Xtr = np.array(pd.read_csv('data/Xtr.csv', header=None, sep=',', usecols=range(3072)))
Xte = np.array(pd.read_csv('data/Xte.csv', header=None, sep=',', usecols=range(3072)))
y_train = np.array(pd.read_csv('data/Ytr.csv', sep=',', usecols=[1])).squeeze()

## RESHAPE DATA TO (...,32,32,3)
X_train = img_reshape(Xtr)
X_test = img_reshape(Xte)

## COMPUTE FEATURE REPRESENTATIONS
# Hog
X_train_HOG = HOG(X_train, n_bins=N_BINS_HOG, cell_size=CELL_SIZE_HOG, block_size=BLOCK_SIZE_HOG)
X_test_HOG = HOG(X_test, n_bins=N_BINS_HOG, cell_size=CELL_SIZE_HOG, block_size=BLOCK_SIZE_HOG)
# Color Histogram
bin_edges_color_hist = learn_bin_edges_color_hists(X_train, n_bins_per_channel=N_BINS_PER_CHANNEL_COLOR_HIST)
X_train_COLOR = color_histogram(X_train, bin_edges_color_hist)
X_test_COLOR = color_histogram(X_test, bin_edges_color_hist)
# Lbp
X_train_LBP = LBP(X_train, cell_size=CELL_SIZE_LBP)
X_test_LBP = LBP(X_test, cell_size=CELL_SIZE_LBP)

## COMPUTE KERNEL MATRICES
# Hog
K_train_HOG = rbf_kernel(X_train_HOG, X_train_HOG, gamma=GAMMA_RBF_HOG)
K_test_HOG = rbf_kernel(X_test_HOG, X_train_HOG, gamma=GAMMA_RBF_HOG)
# Coolor Histogram
K_train_COLOR = chi_2_kernel(X_train_COLOR, X_train_COLOR, gamma=GAMMA_CHI2_COLOR_HIST)
K_test_COLOR = chi_2_kernel(X_test_COLOR, X_train_COLOR, gamma=GAMMA_CHI2_COLOR_HIST)
# Lbp
K_train_LBP = rbf_kernel(X_train_LBP, X_train_LBP, gamma=GAMMA_RBF_LBP)
K_test_LBP = rbf_kernel(X_test_LBP, X_train_LBP, gamma=GAMMA_RBF_LBP)
# Sum of kernels
K_train = WEIGHT_K_HOG * K_train_HOG + WEIGHT_K_COLOR * K_train_COLOR + WEIGHT_K_LBP * K_train_LBP
K_test = WEIGHT_K_HOG * K_test_HOG + WEIGHT_K_COLOR * K_test_COLOR + WEIGHT_K_LBP * K_test_LBP
 
## TRAIN SVM
alphas = train_multiclass_svm(K_train, y_train, lam=LAMBDA)

y_score = K_test @ alphas.T
y_pred = np.argmax(y_score, axis=1)


## EXPORT
Yte = {'Prediction' : y_pred}
dataframe = pd.DataFrame(Yte)
dataframe.index += 1
dataframe.to_csv('Yte.csv',index_label='Id')