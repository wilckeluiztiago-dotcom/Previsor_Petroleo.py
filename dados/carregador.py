"""
Carregador de Dados Financeiros
"""

import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

class CarregadorDados:
    def __init__(self, cache_dir="dados/cache"):
        self.cache_dir = cache_dir
        self.tickers = {
            'petroleo_brent': 'BZ=F',
            'petroleo_wti': 'CL=F',
            'dolar_brl': 'BRL=X',
            'ouro': 'GC=F',
            'sp500': '^GSPC',
            'petrobras': 'PBR'
        }

    def carregar_dados_reais(self, inicio="2010-01-01", fim=None):
        """
        Carrega dados de múltiplas fontes financeiras.
        """
        print(f"Iniciando download de dados de {inicio} até {fim or 'hoje'}...")
        
        dados_combinados = pd.DataFrame()
        
        for nome, ticker in self.tickers.items():
            print(f"Baixando {nome} ({ticker})...")
            try:
                df = yf.download(ticker, start=inicio, end=fim, progress=False)
                if df.empty:
                    print(f"Aviso: Dados vazios para {nome}")
                    continue
                
                # Tentar pegar Adj Close, senão Close
                if 'Adj Close' in df.columns:
                    serie = df['Adj Close']
                elif 'Close' in df.columns:
                    serie = df['Close']
                else:
                    # Se for MultiIndex (novo yfinance), tenta acessar nivel superior
                    try:
                        serie = df.xs('Adj Close', level=0, axis=1)[ticker]
                    except:
                        try:
                            serie = df.xs('Close', level=0, axis=1)[ticker]
                        except:
                            # Fallback final: pegar primeira coluna
                            serie = df.iloc[:, 0]
                
                # Garantir que é uma Series e tem o nome correto
                if isinstance(serie, pd.DataFrame):
                    serie = serie.iloc[:, 0]
                
                serie.name = nome
                
                if dados_combinados.empty:
                    dados_combinados = pd.DataFrame(serie)
                else:
                    # Join usando o nome da série como chave
                    dados_combinados = dados_combinados.join(serie, how='outer')
                    
            except Exception as e:
                print(f"Erro ao baixar {nome}: {e}")
        
        # Preencher falhas (forward fill depois backward fill)
        dados_combinados = dados_combinados.ffill().bfill()
        
        print(f"Dados carregados: {dados_combinados.shape[0]} linhas, {dados_combinados.shape[1]} colunas.")
        return dados_combinados

    def gerar_dados_sinteticos(self, n_dias=1000):
        """Gera dados sintéticos para teste offline."""
        datas = pd.date_range(end=datetime.now(), periods=n_dias)
        df = pd.DataFrame(index=datas)
        
        # Random Walk com drift para simular preços
        for nome in self.tickers.keys():
            preco_inicial = 100 if 'petroleo' in nome else (5 if 'dolar' in nome else 2000)
            retornos = np.random.normal(0.0005, 0.02, n_dias)
            precos = preco_inicial * np.exp(np.cumsum(retornos))
            df[nome] = precos
            
        return df
