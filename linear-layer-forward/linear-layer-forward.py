def linear_layer_forward(X: list, W: list, b: list) -> list:
    """
    Returns the affine transformation for every input row.
    """
    # Write code here
    return (np.array(X)@np.array(W)+np.array(b)).tolist()
    pass