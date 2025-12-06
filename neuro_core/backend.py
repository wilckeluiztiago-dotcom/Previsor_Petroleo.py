"""
Backend de Operações Matriciais de Baixo Nível
Focado em precisão de 64-bit (float64) e operações vetoriais otimizadas.
"""

import numpy as np

# Configuração Global de Precisão
DTYPE_PADRAO = np.float64

def array(dados, requer_grad=False):
    """Cria um array numpy com a precisão padrão."""
    return np.array(dados, dtype=DTYPE_PADRAO)

def zeros(shape):
    """Cria tensor de zeros."""
    return np.zeros(shape, dtype=DTYPE_PADRAO)

def uns(shape):
    """Cria tensor de uns."""
    return np.ones(shape, dtype=DTYPE_PADRAO)

def aleatorio_normal(shape, media=0.0, desvio=1.0):
    """Gera números aleatórios com distribuição normal."""
    return np.random.normal(loc=media, scale=desvio, size=shape).astype(DTYPE_PADRAO)

def aleatorio_uniforme(shape, baixo=0.0, alto=1.0):
    """Gera números aleatórios com distribuição uniforme."""
    return np.random.uniform(low=baixo, high=alto, size=shape).astype(DTYPE_PADRAO)

def dot(a, b):
    """Multiplicação de matrizes."""
    return np.dot(a, b)

def matmul(a, b):
    """Multiplicação de matrizes (alias)."""
    return np.matmul(a, b)

def exp(x):
    """Exponencial elemento a elemento."""
    return np.exp(x)

def log(x):
    """Logaritmo natural elemento a elemento."""
    return np.log(x)

def soma(x, eixo=None, manter_dims=False):
    """Soma elementos."""
    return np.sum(x, axis=eixo, keepdims=manter_dims)

def media(x, eixo=None, manter_dims=False):
    """Média de elementos."""
    return np.mean(x, axis=eixo, keepdims=manter_dims)

def maximo(x, eixo=None, manter_dims=False):
    """Valor máximo."""
    return np.max(x, axis=eixo, keepdims=manter_dims)

def transpor(x):
    """Transpõe a matriz."""
    return x.T

def clip(x, min_val, max_val):
    """Limita os valores do array."""
    return np.clip(x, min_val, max_val)

def argmax(x, eixo=None):
    """Retorna índices do valor máximo."""
    return np.argmax(x, axis=eixo)

def power(x, p):
    """Potência."""
    return np.power(x, p)

def sqrt(x):
    """Raiz quadrada."""
    return np.sqrt(x)

def tanh(x):
    """Tangente hiperbólica."""
    return np.tanh(x)
