"""
Modelo Híbrido Transformer-LSTM
Combina a capacidade de capturar dependências de longo prazo do Transformer
com a modelagem sequencial recorrente da LSTM.
"""

from neuro_core.camadas_base import Camada
from neuro_core.camadas_densas import Densa, Dropout
from neuro_core.recorrentes import LSTM
from neuro_core.atencao import MultiHeadAttention
from neuro_core.normalizacao import LayerNorm
from neuro_core.ativacoes import relu
from neuro_core.tensores import Tensor
from neuro_core import backend as K

class TransformerLSTM(Camada):
    def __init__(self, entrada_dim, d_model=64, num_heads=4, lstm_units=64, dropout=0.1):
        super().__init__()
        
        # Encoder: Projeção de entrada
        self.projecao_entrada = Densa(entrada_dim, d_model)
        
        # Bloco Transformer (Simplificado: 1 camada)
        self.atencao = MultiHeadAttention(d_model, num_heads)
        self.norm1 = LayerNorm(d_model)
        self.dropout1 = Dropout(dropout)
        
        # Feed Forward do Transformer
        self.ff_1 = Densa(d_model, d_model * 2) # Expansão
        self.ff_2 = Densa(d_model * 2, d_model) # Contração
        self.norm2 = LayerNorm(d_model)
        self.dropout2 = Dropout(dropout)
        
        # Camada Recorrente (LSTM)
        # LSTM processa a sequência de features extraídas pelo Transformer
        self.lstm = LSTM(d_model, lstm_units, retornar_sequencia=False)
        self.dropout_lstm = Dropout(dropout)
        
        # Head de Regressão
        self.head = Densa(lstm_units, 1) # Previsão de 1 valor (preço)
        
        # Coletar parâmetros de todas as subcamadas
        self.parametros = (
            self.projecao_entrada.parametros + 
            self.atencao.parametros + 
            self.norm1.parametros + 
            self.ff_1.parametros + self.ff_2.parametros + 
            self.norm2.parametros + 
            self.lstm.parametros + 
            self.head.parametros
        )

    def forward(self, x):
        # x: (Batch, Time, Features)
        
        # 1. Projeção Linear para d_model
        # Precisamos aplicar Densa em cada passo de tempo.
        # Como nossa Densa é 2D (B, In) -> (B, Out), precisamos de reshape ou loop.
        # Vamos assumir que Densa suporta 3D ou fazer reshape manual.
        # Nossa Densa atual é simples (matmul). Se x for 3D, matmul geralmente funciona nas ultimas dims.
        # x (B, T, F) @ W (F, D) -> (B, T, D)
        
        x_proj = self.projecao_entrada(x)
        
        # 2. Transformer Block
        # Atenção: Q=K=V=x_proj (Self-Attention)
        attn_out = self.atencao(x_proj, x_proj, x_proj)
        attn_out = self.dropout1(attn_out)
        x_norm1 = self.norm1(x_proj + attn_out) # Residual
        
        # Feed Forward
        ff_out = self.ff_1(x_norm1)
        ff_out = ff_out.relu() # Ativação explícita pois Densa(ativacao=None)
        ff_out = self.ff_2(ff_out)
        ff_out = self.dropout2(ff_out)
        x_trans = self.norm2(x_norm1 + ff_out) # Residual
        
        # 3. LSTM
        # Processa a sequência transformada
        lstm_out = self.lstm(x_trans) # Retorna (B, Units) pois retornar_sequencia=False
        lstm_out = self.dropout_lstm(lstm_out)
        
        # 4. Regressão Final
        out = self.head(lstm_out)
        
        return out
