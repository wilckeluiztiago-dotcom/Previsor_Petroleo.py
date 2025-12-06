"""
Camadas de Normalização
"""

import numpy as np
from .camadas_base import Camada
from .tensores import Tensor
from . import backend as K

class LayerNorm(Camada):
    def __init__(self, features, eps=1e-6):
        super().__init__()
        self.gamma = Tensor(K.uns((1, features)), requer_grad=True)
        self.beta = Tensor(K.zeros((1, features)), requer_grad=True)
        self.eps = eps
        self.parametros = [self.gamma, self.beta]

    def forward(self, x):
        # x: (B, ..., D)
        # mean, var sobre a última dimensão
        
        mean = x.sum(axis=-1, keepdims=True) / x.shape[-1]
        
        # var = mean((x - mean)^2)
        diff = x - mean
        var = (diff ** 2).sum(axis=-1, keepdims=True) / x.shape[-1]
        
        # Usando power(0.5) para compatibilidade e robustez
        std = (var + self.eps).sqrt()
        
        x_norm = diff / std
        
        return self.gamma * x_norm + self.beta
