"""
Funções de Ativação
"""

from .tensores import Tensor
from . import backend as K
import numpy as np

class Ativacao:
    def __call__(self, x):
        raise NotImplementedError

class ReLU(Ativacao):
    def __call__(self, x):
        return x.relu()

class Sigmoid(Ativacao):
    def __call__(self, x):
        # Sigmoid = 1 / (1 + exp(-x))
        # Estabilidade numérica:
        # Para x >= 0: 1 / (1 + exp(-x))
        # Para x < 0: exp(x) / (1 + exp(x))
        
        # Implementação simplificada com Tensor (autograd cuida do resto se usarmos ops básicas)
        # Mas para estabilidade, podemos implementar backward manual ou usar ops seguras
        
        # Vamos usar a implementação via ops do Tensor para aproveitar o autograd automático
        # x.exp() retorna um novo Tensor
        
        # 1 / (1 + (-x).exp())
        return Tensor(1.0) / (Tensor(1.0) + (-x).exp())

class Tanh(Ativacao):
    def __call__(self, x):
        return x.tanh()

class Softmax(Ativacao):
    def __call__(self, x, eixo=-1):
        # Estabilidade numérica: subtrair o máximo
        # x é Tensor
        # Precisamos acessar x.dados para calcular max (sem gradiente para o max em si geralmente, mas ok)
        
        # Melhor implementar usando ops do Tensor para manter o grafo
        # Mas Tensor.max() não está implementado com autograd completo no backend simples
        # Vamos fazer um workaround seguro:
        
        # x_shifted = x - max(x)
        # exp_x = exp(x_shifted)
        # sum_exp_x = sum(exp_x)
        # out = exp_x / sum_exp_x
        
        # Como nosso Tensor.max() retorna numpy array se usarmos np.max(x.dados), 
        # podemos injetar isso como constante no grafo
        
        dados_max = K.maximo(x.dados, eixo=eixo, manter_dims=True)
        # Subtração com broadcasting
        shifted = x - Tensor(dados_max) 
        exps = shifted.exp()
        soma_exps = exps.sum(axis=eixo, keepdims=True)
        return exps / soma_exps

# Funções funcionais
def relu(x): return ReLU()(x)
def sigmoid(x): return Sigmoid()(x)
def tanh(x): return Tanh()(x)
def softmax(x, eixo=-1): return Softmax()(x, eixo)
