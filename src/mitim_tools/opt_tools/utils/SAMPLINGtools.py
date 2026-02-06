import torch
import pyDOE
import numpy as np
import pandas as pd
from IPython import embed


def LHS(samples, bounds, seed=0, bias = None):
    """
    bounds must be tensor (2,dimDVs)
    samples is the number of points created, so lhs will be (samples,dimDVs)
    """
    if bias is None:
        bias = np.zeros_like(bounds[-1])
    elif len(bias) != bounds.shape[-1]:
        raise Exception('Training initialization sample bias must be specified for each DV if used.')

    if seed is not None:
        np.random.seed(seed)

    lhs = torch.from_numpy(pyDOE.lhs(bounds.shape[-1], samples=samples))

    for iDV in range(bounds.shape[-1]):
        if bias[iDV] == 0:
            lhs[:, iDV] = lhs[:, iDV] * (bounds[1, iDV] - bounds[0, iDV]) + bounds[0, iDV]
            
        else:
            a = bounds[0, iDV]
            b = bounds[1, iDV]
            c = bias[iDV]
            lhs[:, iDV] = ((b - a)*np.exp(-c*lhs[:, iDV]) + a*(np.exp(-c) - 1) + a - b)/(np.exp(-c) - 1)
    return lhs


def readInitializationFile(file, initial_training, labs):

    data = pd.read_csv(file)

    return data[labs].to_numpy()[:initial_training]
