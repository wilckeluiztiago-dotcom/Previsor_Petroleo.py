"""
Módulo de Coleta de Dados
Autor: Luiz Tiago Wilcke

Coleta dados históricos de preços do petróleo de fontes públicas
"""

import yfinance as yf
import pandas as pd
from datetime import datetime, timedelta
from pathlib import Path
import pickle

class ColetorDados:
    """Coleta e armazena dados históricos de preços do petróleo"""
    
    def __init__(self, diretorio_cache=None):
        self.diretorio_cache = diretorio_cache or Path("dados/cache")
        self.diretorio_cache.mkdir(parents=True, exist_ok=True)
        
    def obter_dados_petroleo(self, simbolo="BZ=F", inicio="2015-01-01", fim=None):
        """
        Obtém dados históricos do petróleo
        
        Args:
            simbolo: Ticker do Yahoo Finance (BZ=F=Brent, CL=F=WTI)
            inicio: Data inicial (YYYY-MM-DD)
            fim: Data final (YYYY-MM-DD), None=hoje
        
        Returns:
            DataFrame com colunas: Data, Abertura, Maxima, Minima, Fechamento, Volume
        """
        if fim is None:
            fim = datetime.now().strftime("%Y-%m-%d")
            
        # Verificar cache
        arquivo_cache = self.diretorio_cache / f"{simbolo}_{inicio}_{fim}.pkl"
        if arquivo_cache.exists():
            print(f"📦 Carregando dados do cache: {arquivo_cache}")
            with open(arquivo_cache, 'rb') as f:
                return pickle.load(f)
        
        # Baixar dados
        print(f"🌐 Baixando dados de {simbolo} de {inicio} até {fim}...")
        try:
            dados = yf.download(simbolo, start=inicio, end=fim, progress=False)
            
            if dados.empty:
                print(f"⚠ Nenhum dado encontrado para {simbolo}")
                return None
            
            # Verificar se é MultiIndex (comum em novas versões do yfinance)
            if isinstance(dados.columns, pd.MultiIndex):
                dados.columns = dados.columns.get_level_values(0)
            
            # Garantir que os dados são 1D
            def get_values(col):
                val = dados[col].values
                if val.ndim > 1:
                    return val.flatten()
                return val

            # Renomear colunas para português
            dados_limpos = pd.DataFrame({
                'Data': dados.index,
                'Abertura': get_values('Open'),
                'Maxima': get_values('High'),
                'Minima': get_values('Low'),
                'Fechamento': get_values('Close'),
                'Volume': get_values('Volume')
            })
            
            dados_limpos.set_index('Data', inplace=True)
            
            # Salvar no cache
            with open(arquivo_cache, 'wb') as f:
                pickle.dump(dados_limpos, f)
            
            print(f"✓ {len(dados_limpos)} registros obtidos")
            return dados_limpos
            
        except Exception as e:
            print(f"❌ Erro ao baixar dados: {e}")
            return None
    
    def obter_dados_multiplos(self, simbolos=["BZ=F", "CL=F"], inicio="2015-01-01"):
        """Obtém dados de múltiplos ativos"""
        dados_dict = {}
        for simbolo in simbolos:
            dados = self.obter_dados_petroleo(simbolo, inicio)
            if dados is not None:
                dados_dict[simbolo] = dados
        return dados_dict
    
    def gerar_dados_exemplo(self, n_pontos=1000):
        """Gera dados sintéticos para testes"""
        import numpy as np
        
        datas = pd.date_range(end=datetime.now(), periods=n_pontos, freq='D')
        preco_inicial = 70.0
        volatilidade = 0.02
        tendencia = 0.0001
        
        precos = [preco_inicial]
        for i in range(1, n_pontos):
            mudanca = np.random.normal(tendencia, volatilidade)
            novo_preco = precos[-1] * (1 + mudanca)
            precos.append(novo_preco)
        
        df = pd.DataFrame({
            'Data': datas,
            'Fechamento': precos
        })
        df.set_index('Data', inplace=True)
        
        print(f"✓ {n_pontos} dados sintéticos gerados")
        return df


# Teste do módulo
if __name__ == "__main__":
    coletor = ColetorDados()
    dados = coletor.obter_dados_petroleo("BZ=F", "2020-01-01")
    if dados is not None:
        print(f"\n📊 Resumo dos dados:")
        print(dados.describe())
        print(f"\nÚltimos 5 registros:")
        print(dados.tail())
