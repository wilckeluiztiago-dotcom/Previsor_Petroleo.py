"""
Classe Base para Camadas
"""

from .tensores import Tensor

class Camada:
    def __init__(self):
        self.parametros = []
        self.treinavel = True

    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)

    def forward(self, x):
        raise NotImplementedError

    def zero_grad(self):
        for p in self.parametros:
            if p.grad is not None:
                p.grad = None
