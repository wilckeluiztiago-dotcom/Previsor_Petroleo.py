"""
Camadas Densas (Fully Connected)
"""

import numpy as np
from .camadas_base import Camada
from .tensores import Tensor
from . import backend as K

class Densa(Camada):
    def __init__(self, entrada_dim, saida_dim, ativacao=None):
        super().__init__()
        # Inicialização Xavier/Glorot
        limite = np.sqrt(6 / (entrada_dim + saida_dim))
        self.pesos = Tensor(K.aleatorio_uniforme((entrada_dim, saida_dim), -limite, limite), requer_grad=True)
        self.bias = Tensor(K.zeros((1, saida_dim)), requer_grad=True)
        
        self.parametros = [self.pesos, self.bias]
        self.ativacao = ativacao

    def forward(self, x):
        # x: (batch_size, entrada_dim)
        # pesos: (entrada_dim, saida_dim)
        # out: (batch_size, saida_dim)
        linear = x.matmul(self.pesos) + self.bias
        
        if self.ativacao:
            return self.ativacao(linear)
        return linear

class Dropout(Camada):
    def __init__(self, taxa=0.5):
        super().__init__()
        self.taxa = taxa
        self.mascara = None
        self.modo_treino = True

    def forward(self, x):
        if not self.modo_treino:
            return x
        
        # Gera máscara binomial (Bernoulli)
        # Mantemos neurônios com probabilidade (1 - taxa)
        # Escalamos por 1/(1-taxa) para manter a magnitude esperada (Inverted Dropout)
        escala = 1.0 / (1.0 - self.taxa)
        probs = K.aleatorio_uniforme(x.shape)
        self.mascara = (probs > self.taxa) * escala
        
        # Como x é um Tensor, precisamos garantir que a máscara seja tratada corretamente no grafo
        # Mas Dropout geralmente não tem gradiente para a máscara em si, apenas passa o gradiente
        # Multiplicação elemento a elemento
        return x * Tensor(self.mascara)

    def treinar(self):
        self.modo_treino = True
    
    def avaliar(self):
        self.modo_treino = False
