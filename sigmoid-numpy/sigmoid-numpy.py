import numpy as np

def sigmoid(x: list | float) -> np.ndarray | float:
    """
    Returns the sigmoid value for a scalar or each element of a list.
    """
    # Write code here
    if type(x)=='float':
        return 1/(1+np.exp(-x))
    else:
        return 1/(1+np.exp(-np.array(x)))
    
        
    
    pass