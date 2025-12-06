"""
Módulo de Tensores
Implementa a classe Tensor que suporta diferenciação automática (Autograd).
"""

import numpy as np
from . import backend as K

class Tensor:
    def __init__(self, dados, requer_grad=False, _filhos=(), _op=''):
        """
        Inicializa um Tensor.
        
        Args:
            dados: Dados numéricos (array numpy ou lista).
            requer_grad: Se True, calcula gradientes para este tensor.
            _filhos: Tupla de tensores que geraram este tensor (para backprop).
            _op: Operação que gerou este tensor (para debug).
        """
        if isinstance(dados, Tensor):
            dados = dados.dados
        
        self.dados = K.array(dados)
        self.requer_grad = requer_grad
        self.grad = None
        self._anterior = set(_filhos)
        self._op = _op
        
        # Função para propagar o gradiente para trás
        self._backward = lambda: None

    def __repr__(self):
        return f"Tensor(dados={self.dados}, requer_grad={self.requer_grad})"

    def backward(self):
        """
        Executa o algoritmo de backpropagation para calcular os gradientes.
        """
        # Ordenação topológica do grafo de computação
        topo = []
        visitados = set()
        
        def construir_topo(v):
            if v not in visitados:
                visitados.add(v)
                for filho in v._anterior:
                    construir_topo(filho)
                topo.append(v)
        
        construir_topo(self)
        
        # Inicializa o gradiente do nó final como 1
        self.grad = K.uns(self.dados.shape)
        
        # Executa backprop na ordem inversa
        for v in reversed(topo):
            v._backward()

    # --- Operações Aritméticas Básicas ---

    def __add__(self, outro):
        outro = outro if isinstance(outro, Tensor) else Tensor(outro)
        
        saida = Tensor(self.dados + outro.dados, 
                       requer_grad=self.requer_grad or outro.requer_grad,
                       _filhos=(self, outro), _op='+')
        
        def _backward():
            if self.requer_grad:
                # Gradiente flui igualmente para adição
                grad_self = saida.grad
                # Lidar com broadcasting
                for _ in range(grad_self.ndim - self.dados.ndim):
                    grad_self = grad_self.sum(axis=0)
                for i, dim in enumerate(self.dados.shape):
                    if dim == 1:
                        grad_self = grad_self.sum(axis=i, keepdims=True)
                self.grad = (self.grad + grad_self) if self.grad is not None else grad_self
                
            if outro.requer_grad:
                grad_outro = saida.grad
                # Lidar com broadcasting
                for _ in range(grad_outro.ndim - outro.dados.ndim):
                    grad_outro = grad_outro.sum(axis=0)
                for i, dim in enumerate(outro.dados.shape):
                    if dim == 1:
                        grad_outro = grad_outro.sum(axis=i, keepdims=True)
                outro.grad = (outro.grad + grad_outro) if outro.grad is not None else grad_outro
                
        saida._backward = _backward
        return saida

    def __mul__(self, outro):
        outro = outro if isinstance(outro, Tensor) else Tensor(outro)
        
        saida = Tensor(self.dados * outro.dados, 
                       requer_grad=self.requer_grad or outro.requer_grad,
                       _filhos=(self, outro), _op='*')
        
        def _backward():
            if self.requer_grad:
                grad_self = outro.dados * saida.grad
                # Broadcasting handling
                for _ in range(grad_self.ndim - self.dados.ndim):
                    grad_self = grad_self.sum(axis=0)
                for i, dim in enumerate(self.dados.shape):
                    if dim == 1:
                        grad_self = grad_self.sum(axis=i, keepdims=True)
                self.grad = (self.grad + grad_self) if self.grad is not None else grad_self
                
            if outro.requer_grad:
                grad_outro = self.dados * saida.grad
                # Broadcasting handling
                for _ in range(grad_outro.ndim - outro.dados.ndim):
                    grad_outro = grad_outro.sum(axis=0)
                for i, dim in enumerate(outro.dados.shape):
                    if dim == 1:
                        grad_outro = grad_outro.sum(axis=i, keepdims=True)
                outro.grad = (outro.grad + grad_outro) if outro.grad is not None else grad_outro
                
        saida._backward = _backward
        return saida

    def __pow__(self, outro):
        assert isinstance(outro, (int, float)), "apenas suporta potências int/float por enquanto"
        saida = Tensor(self.dados ** outro, 
                       requer_grad=self.requer_grad,
                       _filhos=(self,), _op=f'**{outro}')

        def _backward():
            if self.requer_grad:
                grad = (outro * self.dados ** (outro - 1)) * saida.grad
                self.grad = (self.grad + grad) if self.grad is not None else grad
        
        saida._backward = _backward
        return saida

    def __neg__(self):
        return self * -1

    def __sub__(self, outro):
        return self + (-outro)

    def __truediv__(self, outro):
        return self * (outro ** -1)

    def matmul(self, outro):
        outro = outro if isinstance(outro, Tensor) else Tensor(outro)
        saida = Tensor(K.matmul(self.dados, outro.dados), 
                       requer_grad=self.requer_grad or outro.requer_grad,
                       _filhos=(self, outro), _op='matmul')

        def _backward():
            if self.requer_grad:
                # Gradiente em relação a A (self)
                # C = A @ B
                # dA = dC @ B.T
                # Se B é 2D e A é >2D, B.T é (M, K). dC é (..., N, M).
                # dC @ B.T -> (..., N, K) = dA. OK.
                # Gradiente em relação a A (self)
                # C = A @ B
                # dA = dC @ B.T
                # Se B é > 2D, B.T deve ser transposta apenas nas últimas 2 dims
                if outro.dados.ndim >= 2:
                    b_T = np.swapaxes(outro.dados, -1, -2)
                else:
                    b_T = outro.dados.T
                
                grad = K.matmul(saida.grad, b_T)
                
                # Lidar com broadcasting se A foi broadcasted (menos dims que C)
                # Mas matmul geralmente preserva dims de A exceto a última.
                self.grad = (self.grad + grad) if self.grad is not None else grad

            if outro.requer_grad:
                # Gradiente em relação a B (outro)
                # dB = A.T @ dC
                # Se A é (B, T, K) e dC é (B, T, M). dB deve ser (K, M).
                # Precisamos de (K, B, T) @ (B, T, M) -> Impossível direto.
                # Devemos fazer reshape: (B*T, K).T @ (B*T, M) -> (K, B*T) @ (B*T, M) -> (K, M).
                
                a_dados = self.dados
                grad_saida = saida.grad
                
                # Caso A seja > 2D e B seja 2D (caso comum de Camada Densa com input 3D)
                if a_dados.ndim > 2 and outro.dados.ndim == 2:
                    # Flatten das dimensões extras de A
                    # Ex: (B, T, K) -> (B*T, K)
                    K_dim = a_dados.shape[-1]
                    a_flat = a_dados.reshape(-1, K_dim)
                    grad_flat = grad_saida.reshape(-1, grad_saida.shape[-1])
                    
                    grad = K.matmul(a_flat.T, grad_flat)
                else:
                    # Caso padrão 2D ou compatível
                    # Nota: Se ambos forem 3D (batch matmul), A.T deve trocar apenas as ultimas 2 dims
                    if a_dados.ndim >= 2:
                        # Swap last two dims for transpose
                        axes = list(range(a_dados.ndim))
                        axes[-1], axes[-2] = axes[-2], axes[-1]
                        a_T = a_dados.transpose(axes)
                        grad = K.matmul(a_T, grad_saida)
                    else:
                        grad = K.matmul(a_dados.T, grad_saida)

                # Se houve broadcasting em B (ex: B era (1, K, M) e A era (B, N, K))
                # Precisamos somar gradiente nos eixos broadcasted
                if outro.grad is not None:
                    # Simplificação: assumindo shapes compatíveis ou B sendo pesos 2D fixos
                    pass
                    
                outro.grad = (outro.grad + grad) if outro.grad is not None else grad
                
        saida._backward = _backward
        return saida

    def sum(self, axis=None, keepdims=False):
        saida = Tensor(K.soma(self.dados, eixo=axis, manter_dims=keepdims),
                       requer_grad=self.requer_grad,
                       _filhos=(self,), _op='sum')
        
        def _backward():
            if self.requer_grad:
                # O gradiente da soma é 1 distribuído para todos os elementos
                # Precisamos lidar com as dimensões corretamente
                grad_output = saida.grad
                
                if axis is None:
                    grad = grad_output * K.uns(self.dados.shape)
                else:
                    # Expandir dimensões para broadcasting se necessário
                    if not keepdims:
                        if isinstance(axis, int):
                            grad_output = np.expand_dims(grad_output, axis=axis)
                        else:
                            for ax in sorted(axis):
                                grad_output = np.expand_dims(grad_output, axis=ax)
                    grad = grad_output * K.uns(self.dados.shape)
                    
                self.grad = (self.grad + grad) if self.grad is not None else grad
                
        saida._backward = _backward
        return saida

    def sqrt(self):
        saida = Tensor(K.sqrt(self.dados), 
                       requer_grad=self.requer_grad,
                       _filhos=(self,), _op='sqrt')
        
        def _backward():
            if self.requer_grad:
                grad = (0.5 * self.dados ** -0.5) * saida.grad
                self.grad = (self.grad + grad) if self.grad is not None else grad
                
        saida._backward = _backward
        return saida

    def exp(self):
        saida = Tensor(K.exp(self.dados), 
                       requer_grad=self.requer_grad,
                       _filhos=(self,), _op='exp')
        
        def _backward():
            if self.requer_grad:
                grad = saida.dados * saida.grad
                self.grad = (self.grad + grad) if self.grad is not None else grad
                
        saida._backward = _backward
        return saida

    def log(self):
        saida = Tensor(K.log(self.dados), 
                       requer_grad=self.requer_grad,
                       _filhos=(self,), _op='log')
        
        def _backward():
            if self.requer_grad:
                grad = (1 / self.dados) * saida.grad
                self.grad = (self.grad + grad) if self.grad is not None else grad
                
        saida._backward = _backward
        return saida

    def tanh(self):
        saida = Tensor(K.tanh(self.dados), 
                       requer_grad=self.requer_grad,
                       _filhos=(self,), _op='tanh')
        
        def _backward():
            if self.requer_grad:
                grad = (1 - saida.dados**2) * saida.grad
                self.grad = (self.grad + grad) if self.grad is not None else grad
                
        saida._backward = _backward
        return saida
    
    def relu(self):
        saida = Tensor(np.maximum(0, self.dados), 
                       requer_grad=self.requer_grad,
                       _filhos=(self,), _op='relu')
        
        def _backward():
            if self.requer_grad:
                grad = (self.dados > 0) * saida.grad
                self.grad = (self.grad + grad) if self.grad is not None else grad
                
        saida._backward = _backward
        return saida

    @property
    def shape(self):
        return self.dados.shape
    
    @property
    def T(self):
        saida = Tensor(self.dados.T, 
                       requer_grad=self.requer_grad,
                       _filhos=(self,), _op='T')
        
        def _backward():
            if self.requer_grad:
                grad = saida.grad.T
                self.grad = (self.grad + grad) if self.grad is not None else grad
        
        saida._backward = _backward
        return saida
