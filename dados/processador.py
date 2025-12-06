"""
Processador de Dados (Normalização e Sequenciamento)
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, StandardScaler

class ProcessadorDados:
    def __init__(self, janela_seq=30, horizonte_prev=1):
        self.janela_seq = janela_seq
        self.horizonte_prev = horizonte_prev
        self.scaler_X = MinMaxScaler(feature_range=(0, 1))
        self.scaler_y = MinMaxScaler(feature_range=(0, 1))
        self.colunas_features = None
        self.coluna_alvo = None

    def preparar_dados(self, df, coluna_alvo='petroleo_brent'):
        """
        Prepara os dados para treinamento:
        1. Separa features e alvo
        2. Normaliza
        3. Cria sequências (janelas deslizantes)
        """
        self.coluna_alvo = coluna_alvo
        self.colunas_features = [c for c in df.columns if c != 'Data'] # Assume index é data
        
        # Separar X e y
        # y deve ser deslocado para o futuro se quisermos prever t+1
        # Mas aqui vamos criar sequencias (t-N...t) para prever (t+H)
        
        dados_X = df[self.colunas_features].values
        dados_y = df[[coluna_alvo]].values
        
        # Normalização
        dados_X_norm = self.scaler_X.fit_transform(dados_X)
        dados_y_norm = self.scaler_y.fit_transform(dados_y)
        
        X, y = [], []
        
        # Criação de sequências
        # Precisamos de 'janela_seq' dias passados para prever 'horizonte_prev' dias à frente
        for i in range(self.janela_seq, len(df) - self.horizonte_prev + 1):
            X.append(dados_X_norm[i-self.janela_seq:i])
            y.append(dados_y_norm[i + self.horizonte_prev - 1])
            
        return np.array(X), np.array(y)

    def desnormalizar_previsao(self, y_pred):
        """Reverte a normalização da previsão."""
        return self.scaler_y.inverse_transform(y_pred)

    def dividir_treino_teste(self, X, y, proporcao_teste=0.2):
        """Divisão temporal (não aleatória) para séries temporais."""
        n = len(X)
        split = int(n * (1 - proporcao_teste))
        
        X_treino, X_teste = X[:split], X[split:]
        y_treino, y_teste = y[:split], y[split:]
        
        return X_treino, X_teste, y_treino, y_teste
