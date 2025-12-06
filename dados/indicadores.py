"""
Indicadores Técnicos Avançados
"""

import pandas as pd
import numpy as np

class IndicadoresTecnicos:
    @staticmethod
    def adicionar_todos(df, coluna_alvo='petroleo_brent'):
        """Adiciona todos os indicadores técnicos ao DataFrame."""
        df = df.copy()
        preco = df[coluna_alvo]
        
        # Médias Móveis
        df['SMA_20'] = preco.rolling(window=20).mean()
        df['SMA_50'] = preco.rolling(window=50).mean()
        df['EMA_12'] = preco.ewm(span=12, adjust=False).mean()
        df['EMA_26'] = preco.ewm(span=26, adjust=False).mean()
        
        # MACD
        df['MACD'] = df['EMA_12'] - df['EMA_26']
        df['MACD_Signal'] = df['MACD'].ewm(span=9, adjust=False).mean()
        
        # RSI (Relative Strength Index)
        delta = preco.diff()
        ganho = (delta.where(delta > 0, 0)).rolling(window=14).mean()
        perda = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        rs = ganho / perda
        df['RSI'] = 100 - (100 / (1 + rs))
        
        # Bollinger Bands
        sma = preco.rolling(window=20).mean()
        std = preco.rolling(window=20).std()
        df['Bollinger_Upper'] = sma + (std * 2)
        df['Bollinger_Lower'] = sma - (std * 2)
        
        # Volatilidade (Desvio Padrão Móvel)
        df['Volatilidade_30'] = preco.rolling(window=30).std()
        
        # Momentum
        df['Momentum_10'] = preco.diff(10)
        
        # Taxa de Variação (ROC)
        df['ROC'] = ((preco - preco.shift(12)) / preco.shift(12)) * 100
        
        # Limpeza de NaNs gerados pelos indicadores
        df = df.dropna()
        
        return df
