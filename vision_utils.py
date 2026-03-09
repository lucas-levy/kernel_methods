"""
Utils for vision feature extractions. We implement several methods from the literature.
"""

import numpy as np
from scipy import ndimage



def img_reshape(X):
    """
    Reshape an array of shape (n, L*L*3), where each image of size LxL pixels is represented as a row.

    Parameters
    ----------
    X : np.ndarray, shape (n, L*L*3)

    Returns
    -------
    np.ndarray, shape (n, L, L, 3)
    """
    n = X.shape[0]
    L = int(np.sqrt(X.shape[1] / 3))

    return X.reshape(n, 3, L, L).transpose(0, 2, 3, 1)



def HOG(X, n_bins=18, cell_size=4, block_size=2, positive_orientation=False):
    """
    Compute the Histograms of Oriented Gradients for LxL images with 3 color channels.

    N. Dalal and B. Triggs (2005) "Histograms of Oriented Gradients for Human Detection", CVPR.

    Parameters
    ----------
    X : np.ndarray, shape (n, L, L, 3)
    n_bins : int
    cell_size : int
    block_size : int

    Returns
    -------
    np.ndarray, shape (n, m)
        where m is the size of the combined descriptor vector m = (( L / cell_size ) - block_size + 1)^2 * block_size^2 * n_bins.
    """

    n = X.shape[0]
    L = X.shape[1]
    

    ### 1. GRADIENT COMPUTATION

    dx_mask = np.array([-1, 0, 1]).reshape((1, 3, 1, 1))
    dy_mask = np.array([-1, 0, 1]).reshape((1, 1, 3, 1))

    # Calculate separate gradients for each colour channel, and take the one with the largest norm
    gx = ndimage.convolve(X, dx_mask, mode='nearest')
    gy = ndimage.convolve(X, dy_mask, mode='nearest')

    g_sq_magnitude_per_channel = gx**2 + gy**2
    best_channel = np.argmax(g_sq_magnitude_per_channel, axis=3)

    gx = np.take_along_axis(gx, best_channel[:,:,:,None], axis=3).squeeze(-1)
    gy = np.take_along_axis(gy, best_channel[:,:,:,None], axis=3).squeeze(-1)

    # Then, compute gradient magnitude and orientation
    magnitude = np.sqrt(gx **2 + gy ** 2)
    orientation = np.atan2(gy, gx) # values between -pi and pi
    if positive_orientation: orientation = np.mod(orientation, np.pi)

    ### 2. SPATIAL / ORIENTATION BINNING

    # First, compute binning for each pixel
    # We bin orientation on n_bins bins, and do interpolation instead of hard binning
    bin_width = 2 * np.pi / n_bins
    bin_indices_low = np.floor(orientation / bin_width).astype(int) # lower bin
    bin_indices_high = (bin_indices_low + 1) % n_bins  # upper bin
    weight_bin_high = (orientation / bin_width) - bin_indices_low   # weight for lower bin
    weight_bin_low = 1 - weight_bin_high

    # Then, compute pixels positions relative to cells
    # Similarly, we do bilinear interpolation instead of assigning each pixel to only one cell
    n_cells = L // cell_size
    x_coord, y_coord = np.meshgrid(np.arange(L), np.arange(L))
    x_cell = ((x_coord + 0.5) / cell_size) - 0.5
    y_cell = ((y_coord + 0.5) / cell_size) - 0.5
    cell_left_index = np.clip(np.floor(x_cell).astype(int), 0, n_cells-1)
    cell_right_index = np.clip(np.floor(x_cell).astype(int) + 1, 0, n_cells-1)
    cell_top_index = np.clip(np.floor(y_cell).astype(int), 0, n_cells-1)
    cell_bottom_index = np.clip(np.floor(y_cell).astype(int) + 1, 0, n_cells-1)
    weight_cell_right = np.clip(x_cell - cell_left_index, 0, 1)
    weight_cell_left = 1 - weight_cell_right
    weight_cell_bottom = np.clip(y_cell - cell_top_index, 0, 1)
    weight_cell_top = 1 - weight_cell_bottom

    # Finally, accumulate all the votes for each cells, scaled by the magnitude of the gradient
    # at each pixel as well as all the weights
    cell_hists = np.zeros((n, n_cells, n_cells, n_bins))

    for cell_index_x, weight_cell_x in [(cell_left_index, weight_cell_left), (cell_right_index, weight_cell_right)]:
        for cell_index_y, weight_cell_y in [(cell_top_index, weight_cell_top), (cell_bottom_index, weight_cell_bottom)]:
            for bin_index, weight_bin in [(bin_indices_low, weight_bin_low), (bin_indices_high, weight_bin_high)]:

                # Compute weight as product of magnitude, orientation interpolation weight and position interpolation weight
                weight = magnitude * weight_cell_x * weight_cell_y * weight_bin
                # Add to cell_hists
                n_idx = np.arange(n)[:, None, None] * np.ones((1, L, L), dtype=int)
                np.add.at(cell_hists, (n_idx, cell_index_y, cell_index_x, bin_index), weight)
    

    ### 3. NORMALIZATION AND DESCRIPTOR BLOCKS

    # First, group each cell into blocks. We set a stride equal to cell size
    n_blocks = n_cells - block_size + 1
    descriptor_vector_size = block_size ** 2 * n_bins

    block_indices = np.arange(n_blocks)[:,None] + np.arange(block_size)[None,:]
    row = block_indices[:,None,:,None]
    col = block_indices[None,:,None,:]

    block_hists = cell_hists[:, row, col, :].reshape(n, n_blocks, n_blocks, descriptor_vector_size)

    # Then, normalize each descriptor vector
    eps = 1e-5
    normalized_block_hists = block_hists / np.sqrt(np.sum(block_hists**2, axis=-1, keepdims=True) + eps**2)


    hog_features = normalized_block_hists.reshape(n, n_blocks**2 * descriptor_vector_size)
    
    return hog_features


def learn_bin_edges_color_hists(X, n_bins_per_channel=12):
    """
    Compute the bin edges for color histograms using quantiles.

    Parameters
    ----------
    X : np.ndarray, shape (n, L, L, 3)
    n_bins_per_channel : int

    Returns
    -------
    np.ndarray, shape (3, n_bins_per_channel + 1)
    """
    bin_edges = np.zeros((3, n_bins_per_channel + 1))
    q = np.linspace(start=0, stop=1, num=n_bins_per_channel+1)
    for c in range(3):
        bin_edges[c] = np.quantile(X[:,:,:,c].flatten(), q)
    return bin_edges


def color_histogram(X, bin_edges):
    """
    Compute a 3D histogram for each vector set in a batch.
    For each of the `n` samples, computes a joint 3D histogram over the 3
    channels of the corresponding `LxL` vectors, using the provided bin edges.

    Parameters
    ----------
    X : np.ndarray, shape (n, L, L, 3)
    bin_edges : np.ndarray, shape (3, m+1)
        Bin edges for each of the 3 channels. Each row defines the m+1 edges delimiting
        m bins for channel i.

    Returns
    -------
    np.ndarray, shape (n, m**3)
    """
    n = X.shape[0]
    X_flat = X.reshape(n, -1, 3)
    m = bin_edges.shape[1] - 1

    indices = np.zeros(X_flat.shape)
    for c in range(3):
        indices[:,:,c] = np.digitize(X_flat[:,:,c], bin_edges[c])
    
    indices = np.clip(indices, 0, m-1)
    flat_idx = indices[:,:,0] + m * indices[:,:,1] + m**2 * indices[:,:,2]

    counts = np.zeros((n, m**3))
    np.add.at(counts, (np.arange(n)[:,None], flat_idx.astype(int)), 1)

    return counts / (m**3)


def LBP(X, cell_size=10):
    """
    Compute the Local Binary Patterns over cells for LxL images.

    T. Ojala, M. Pietikäinen, D. Harwood (1996) "A Comparative Study of Texture Measures with Classification Based on Feature Distributions", Pattern Recognition.

    Parameters
    ----------
    X : np.ndarray, shape (n, L, L, 3)
    cell_size : int
        The cell size should be a divisor of L-2, as LBP can not be computed for edge pixels.

    Returns
    -------
    np.ndarray, shape (n, m)
        where m is the size of the combined descriptor vector m = 256 * n_cells^2.
    """
    n, L, _, _ = X.shape

    # First, make the image black and white
    X_bw = np.mean(X, axis=-1)

    # For each pixel not on the edge of the image, compute the local binary pattern, represented as
    # an integere between 0 and 255
    local_binary_pattern = np.zeros((n, L-2, L-2), dtype=int)
    for i, dx, dy in zip(
        range(8), [-1, -1, -1, 0, 0, 1, 1, 1], [-1, 0, 1, -1, 1, -1, 0, 1]
    ):
        binary_diff = (X_bw[:, 1+dx:L-1+dx, 1+dy:L-1+dy] >= X_bw[:, 1:-1, 1:-1]).astype(int)
        local_binary_pattern += 2**i * binary_diff

    # Hard binning local binary patterns into cells
    n_cells = (L - 2) // cell_size
    local_binary_pattern = local_binary_pattern.reshape(n, n_cells, cell_size, n_cells, cell_size, 1) 

    cell_histograms = (local_binary_pattern == np.arange(256))             # shape = (n, n_cells, cell_size, n_cells, cell_size, 256)
    cell_histograms = np.sum(cell_histograms, axis=(2,4)) / cell_size**2   # shape = (n, n_cells, n_cells, 256)

    # Finally, return the concatenated descriptor vector.
    return cell_histograms.reshape(n, -1)
