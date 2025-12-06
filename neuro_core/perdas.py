"""
Funções de Perda (Loss Functions)
"""

from .tensores import Tensor
from . import backend as K

class Perda:
    def __call__(self, pred, alvo):
        raise NotImplementedError

class MSE(Perda):
    """Erro Quadrático Médio"""
    def __call__(self, pred, alvo):
        # (pred - alvo)^2
        # mean()
        
        diff = pred - alvo
        quadrado = diff ** 2
        return quadrado.sum() * (1.0 / pred.dados.size)

class MAE(Perda):
    """Erro Absoluto Médio"""
    def __call__(self, pred, alvo):
        # |pred - alvo|
        # mean()
        
        # Precisamos de abs() no Tensor
        # Como não implementamos abs() no Tensor, vamos fazer:
        # relu(x) + relu(-x) = |x|
        
        diff = pred - alvo
        absoluto = diff.relu() + (-diff).relu()
        return absoluto.sum() * (1.0 / pred.dados.size)

class HuberLoss(Perda):
    """Huber Loss para robustez a outliers"""
    def __init__(self, delta=1.0):
        self.delta = delta
        
    def __call__(self, pred, alvo):
        diff = pred - alvo
        absoluto = diff.relu() + (-diff).relu()
        
        # Mascara para condicional é difícil com autograd puro simples
        # Vamos usar uma aproximação suave ou implementar logica customizada
        # L = 0.5 * x^2                  if |x| <= delta
        # L = delta * (|x| - 0.5*delta)  if |x| > delta
        
        # Vamos usar numpy para criar máscaras constantes (sem gradiente na escolha do ramo)
        mask_pequeno = (K.array(absoluto.dados) <= self.delta).astype(K.DTYPE_PADRAO)
        mask_grande = 1.0 - mask_pequeno
        
        termo_pequeno = (diff ** 2) * 0.5
        termo_grande = (absoluto * self.delta) - (0.5 * self.delta**2)
        
        perda = (termo_pequeno * Tensor(mask_pequeno)) + (termo_grande * Tensor(mask_grande))
        return perda.sum() * (1.0 / pred.dados.size)
