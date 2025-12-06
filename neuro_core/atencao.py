"""
Mecanismos de Atenção (Attention Mechanisms)
"""

import numpy as np
from .camadas_base import Camada
from .camadas_densas import Densa
from .tensores import Tensor
from .ativacoes import softmax
from . import backend as K

class MultiHeadAttention(Camada):
    def __init__(self, d_model, num_heads):
        super().__init__()
        assert d_model % num_heads == 0, "d_model deve ser divisível por num_heads"
        
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        
        # Projeções lineares
        self.W_q = Densa(d_model, d_model)
        self.W_k = Densa(d_model, d_model)
        self.W_v = Densa(d_model, d_model)
        self.W_o = Densa(d_model, d_model)
        
        self.parametros = self.W_q.parametros + self.W_k.parametros + self.W_v.parametros + self.W_o.parametros

    def split_heads(self, x, batch_size):
        # x: (batch_size, seq_len, d_model)
        # return: (batch_size, num_heads, seq_len, d_k)
        
        # Como não temos reshape/transpose complexo no Tensor, vamos fazer via dados e reempacotar
        # Isso é um ponto crítico para o autograd.
        # Vamos assumir que o reshape é uma operação suportada ou fazer o hack do slice/reconstruct
        
        # Hack seguro: usar numpy para reshape e definir backward
        dados = x.dados.reshape(batch_size, -1, self.num_heads, self.d_k)
        dados = dados.transpose(0, 2, 1, 3) # (B, H, T, Dk)
        
        out = Tensor(dados, requer_grad=x.requer_grad, _filhos=(x,), _op='split_heads')
        
        def _backward():
            if x.requer_grad:
                # Inverso: transpose(0, 2, 1, 3) -> reshape
                grad = out.grad.transpose(0, 2, 1, 3)
                grad = grad.reshape(batch_size, -1, self.d_model)
                x.grad = (x.grad + grad) if x.grad is not None else grad
        
        out._backward = _backward
        return out

    def forward(self, q, k, v, mask=None):
        batch_size = q.shape[0]
        
        # Projeções lineares
        Q = self.W_q(q)
        K_proj = self.W_k(k)
        V = self.W_v(v)
        
        # Split heads
        Q = self.split_heads(Q, batch_size)
        K_proj = self.split_heads(K_proj, batch_size)
        V = self.split_heads(V, batch_size)
        
        # Scaled Dot-Product Attention
        # scores = Q @ K.T / sqrt(d_k)
        # K_proj: (B, H, T, Dk) -> K.T deve ser (B, H, Dk, T)
        
        # Transposta nas últimas duas dimensões
        # K.T no Tensor transpõe tudo. Precisamos de transpose específico.
        # Vamos implementar transpose manual para (0, 1, 3, 2)
        
        k_dados_T = K_proj.dados.transpose(0, 1, 3, 2)
        K_T = Tensor(k_dados_T, requer_grad=K_proj.requer_grad, _filhos=(K_proj,), _op='transpose_last')
        
        def _bw_T():
            if K_proj.requer_grad:
                grad = K_T.grad.transpose(0, 1, 3, 2)
                K_proj.grad = (K_proj.grad + grad) if K_proj.grad is not None else grad
        K_T._backward = _bw_T
        
        scores = Q.matmul(K_T) / np.sqrt(self.d_k)
        
        if mask is not None:
            # mask: (B, 1, 1, T) ou similar
            # scores += (mask * -1e9)
            pass # Simplificação: sem máscara por enquanto
            
        attn = softmax(scores, eixo=-1)
        
        context = attn.matmul(V) # (B, H, T, Dk)
        
        # Concat heads
        # (B, H, T, Dk) -> (B, T, H, Dk) -> (B, T, D_model)
        context_dados = context.dados.transpose(0, 2, 1, 3).reshape(batch_size, -1, self.d_model)
        context_out = Tensor(context_dados, requer_grad=context.requer_grad, _filhos=(context,), _op='concat_heads')
        
        def _bw_concat():
            if context.requer_grad:
                grad = context_out.grad.reshape(batch_size, -1, self.num_heads, self.d_k)
                grad = grad.transpose(0, 2, 1, 3)
                context.grad = (context.grad + grad) if context.grad is not None else grad
        context_out._backward = _bw_concat
        
        output = self.W_o(context_out)
        return output
