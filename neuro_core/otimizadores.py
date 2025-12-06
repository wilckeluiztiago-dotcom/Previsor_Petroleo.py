"""
Otimizadores
"""

import numpy as np
from . import backend as K

class Otimizador:
    def __init__(self, parametros, lr=0.01):
        self.parametros = [p for p in parametros if p.requer_grad]
        self.lr = lr
        self.t = 0 # Passo de tempo

    def zero_grad(self):
        for p in self.parametros:
            p.grad = None

    def step(self):
        raise NotImplementedError

class SGD(Otimizador):
    """Stochastic Gradient Descent com Momentum"""
    def __init__(self, parametros, lr=0.01, momentum=0.0):
        super().__init__(parametros, lr)
        self.momentum = momentum
        self.velocidades = [K.zeros(p.dados.shape) for p in self.parametros]

    def step(self):
        for i, p in enumerate(self.parametros):
            if p.grad is None:
                continue
            
            # v = momentum * v - lr * grad
            self.velocidades[i] = self.momentum * self.velocidades[i] - self.lr * p.grad
            
            # p = p + v
            p.dados += self.velocidades[i]

class Adam(Otimizador):
    """Adaptive Moment Estimation"""
    def __init__(self, parametros, lr=0.001, beta1=0.9, beta2=0.999, epsilon=1e-8):
        super().__init__(parametros, lr)
        self.beta1 = beta1
        self.beta2 = beta2
        self.epsilon = epsilon
        
        self.m = [K.zeros(p.dados.shape) for p in self.parametros]
        self.v = [K.zeros(p.dados.shape) for p in self.parametros]

    def step(self):
        self.t += 1
        for i, p in enumerate(self.parametros):
            if p.grad is None:
                continue
            
            # m = beta1 * m + (1 - beta1) * grad
            self.m[i] = self.beta1 * self.m[i] + (1 - self.beta1) * p.grad
            
            # v = beta2 * v + (1 - beta2) * grad^2
            self.v[i] = self.beta2 * self.v[i] + (1 - self.beta2) * (p.grad ** 2)
            
            # Correção de viés
            m_hat = self.m[i] / (1 - self.beta1 ** self.t)
            v_hat = self.v[i] / (1 - self.beta2 ** self.t)
            
            # Atualização
            p.dados -= self.lr * m_hat / (K.sqrt(v_hat) + self.epsilon)
