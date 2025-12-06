"""
Processamento de Dados Macroeconômicos
"""

import pandas as pd
import numpy as np

class DadosMacro:
    def __init__(self):
        pass

    def simular_macro(self, datas):
        """
        Simula dados macroeconômicos se não houver fonte real disponível.
        Para um sistema real, conectaríamos com APIs de bancos centrais (BCB, FED).
        """
        n = len(datas)
        df = pd.DataFrame(index=datas)
        
        # Taxa de Juros (Selic / Fed Funds) - Tendência de longo prazo com ciclos
        t = np.arange(n)
        ciclo_juros = 5 + 2 * np.sin(t / 365 * 2 * np.pi) + np.random.normal(0, 0.1, n)
        df['Juros_Ref'] = np.clip(ciclo_juros, 0, 20)
        
        # Inflação (IPCA / CPI)
        inflacao_base = 3 + 1 * np.cos(t / 365 * 2 * np.pi) + np.random.normal(0, 0.2, n)
        df['Inflacao'] = np.clip(inflacao_base, -1, 15)
        
        # Produção Industrial (Proxy para demanda de petróleo)
        demanda = 100 + 0.05 * t + 5 * np.sin(t / 365 * 4 * np.pi) + np.random.normal(0, 1, n)
        df['Demanda_Global'] = demanda
        
        return df

    def integrar_macro(self, df_mercado):
        """Integra dados macro ao dataframe de mercado."""
        df_macro = self.simular_macro(df_mercado.index)
        return df_mercado.join(df_macro)
