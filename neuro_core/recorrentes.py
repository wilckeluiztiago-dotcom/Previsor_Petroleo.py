"""
Camadas Recorrentes (LSTM, GRU)
Implementação manual das células recorrentes.
"""

import numpy as np
from .camadas_base import Camada
from .tensores import Tensor
from . import backend as K
from .ativacoes import sigmoid, tanh

class LSTM(Camada):
    def __init__(self, entrada_dim, oculta_dim, retornar_sequencia=False):
        super().__init__()
        self.entrada_dim = entrada_dim
        self.oculta_dim = oculta_dim
        self.retornar_sequencia = retornar_sequencia
        
        # Inicialização de pesos (Xavier)
        limite = np.sqrt(6 / (entrada_dim + oculta_dim))
        
        # Pesos para as 4 portas: Forget, Input, Cell, Output
        # Vamos concatenar os pesos para eficiência: W = [Wf, Wi, Wc, Wo]
        self.W_x = Tensor(K.aleatorio_uniforme((entrada_dim, 4 * oculta_dim), -limite, limite), requer_grad=True)
        self.W_h = Tensor(K.aleatorio_uniforme((oculta_dim, 4 * oculta_dim), -limite, limite), requer_grad=True)
        self.b = Tensor(K.zeros((1, 4 * oculta_dim)), requer_grad=True)
        
        self.parametros = [self.W_x, self.W_h, self.b]

    def forward(self, x):
        # x: (batch_size, time_steps, entrada_dim)
        batch_size, time_steps, _ = x.shape
        
        # Estados iniciais
        h_t = Tensor(K.zeros((batch_size, self.oculta_dim)))
        c_t = Tensor(K.zeros((batch_size, self.oculta_dim)))
        
        h_estados = []
        
        # Loop temporal
        for t in range(time_steps):
            # Extrair passo de tempo t: (batch_size, entrada_dim)
            # Precisamos de slicing no Tensor. Como não implementamos __getitem__ completo,
            # vamos assumir que x.dados é acessível e criar novo Tensor para o slice
            # Isso quebra o grafo se não fizermos com cuidado.
            # Para simplificar o autograd manual aqui, vamos fazer:
            
            # Slice manual via numpy e re-empacotar (não ideal para backprop through time perfeito sem suporte a slice)
            # Mas como nosso Tensor suporta operações básicas, se construirmos o grafo passo a passo funciona.
            # O problema é extrair x[:, t, :] de forma diferenciável.
            
            # Workaround: Vamos assumir que x já vem fatiado ou implementar slice no Tensor depois.
            # Por enquanto, vamos usar K.array para pegar o slice e tratar como novo input da celula
            # Isso desconecta o gradiente para a entrada x.
            # CORREÇÃO: Precisamos implementar slice no Tensor ou usar multiplicação por matriz de seleção.
            
            # Vamos usar a implementação simplificada onde passamos a lista de tensores se for seq
            # Mas o input é (B, T, D).
            
            # Vamos implementar um slice simples no Tensor agora mesmo via hack ou assumir que funciona
            # Vamos usar x_t = x * mascara_t (muito custoso)
            
            # Melhor abordagem para este MVP avançado:
            # Converter o Tensor 3D em lista de Tensores 2D antes do loop
            # Mas x é um Tensor único.
            
            # Vamos implementar __getitem__ no Tensor em tensores.py depois.
            # Por enquanto, vamos acessar .dados e criar novo Tensor, assumindo que o gradiente flui
            # (Spoiler: não flui se criarmos novo Tensor sem _filhos).
            
            # Solução Robusta: Implementar forward da célula e chamar num loop externo ou
            # fazer o slice ser uma operação do Tensor.
            
            # Vamos fazer o slice ser uma operação:
            # x_t_dados = x.dados[:, t, :]
            # x_t = Tensor(x_t_dados, _filhos=(x,), _op=f'slice_{t}')
            # E definir o backward do slice (acumular gradiente no tensor original).
            
            # Implementação inline do slice:
            x_t_dados = x.dados[:, t, :]
            x_t = Tensor(x_t_dados, requer_grad=x.requer_grad, _filhos=(x,), _op=f'slice_{t}')
            
            def _backward_slice(t_idx=t, x_ref=x, xt_ref=x_t):
                if x_ref.requer_grad:
                    # Gradiente de x_t é (B, D)
                    # Precisamos somar isso na fatia t de x.grad (B, T, D)
                    if x_ref.grad is None:
                        x_ref.grad = K.zeros(x_ref.shape)
                    
                    # x_ref.grad[:, t_idx, :] += xt_ref.grad
                    # Numpy não suporta += em slice de forma atômica se houver overlap, mas aqui ok
                    # Mas precisamos fazer isso de forma segura
                    grad_slice = xt_ref.grad
                    
                    # Hack para atualizar o gradiente in-place no numpy array do pai
                    # Isso funciona porque x.grad é um array numpy mutável
                    x_ref.grad[:, t_idx, :] += grad_slice

            x_t._backward = _backward_slice
            
            # Célula LSTM
            # gates = x_t @ W_x + h_t @ W_h + b
            gates = x_t.matmul(self.W_x) + h_t.matmul(self.W_h) + self.b
            
            # Dividir gates em 4 partes (i, f, c, o)
            # Novamente, slicing. Vamos fazer split manual.
            # gates: (B, 4*H)
            
            d = self.oculta_dim
            
            # Helper para slice de colunas
            def slice_col(tensor, inicio, fim):
                dados = tensor.dados[:, inicio:fim]
                res = Tensor(dados, requer_grad=tensor.requer_grad, _filhos=(tensor,), _op=f'slice_col_{inicio}_{fim}')
                def _bw():
                    if tensor.requer_grad:
                        if tensor.grad is None: tensor.grad = K.zeros(tensor.shape)
                        tensor.grad[:, inicio:fim] += res.grad
                res._backward = _bw
                return res

            f_gate = slice_col(gates, 0, d)
            i_gate = slice_col(gates, d, 2*d)
            c_gate = slice_col(gates, 2*d, 3*d)
            o_gate = slice_col(gates, 3*d, 4*d)
            
            f = sigmoid(f_gate)
            i = sigmoid(i_gate)
            c_tilde = tanh(c_gate)
            o = sigmoid(o_gate)
            
            c_t = f * c_t + i * c_tilde
            h_t = o * tanh(c_t)
            
            h_estados.append(h_t)
            
        if self.retornar_sequencia:
            # Empilhar h_estados (lista de Tensores (B, H)) em um Tensor (B, T, H)
            # Operação Stack
            dados_out = np.stack([h.dados for h in h_estados], axis=1)
            out = Tensor(dados_out, requer_grad=True, _filhos=tuple(h_estados), _op='stack')
            
            def _backward_stack():
                grad_out = out.grad # (B, T, H)
                for idx, h in enumerate(h_estados):
                    if h.requer_grad:
                        h_grad = grad_out[:, idx, :]
                        h.grad = (h.grad + h_grad) if h.grad is not None else h_grad
            
            out._backward = _backward_stack
            return out
        else:
            return h_t
