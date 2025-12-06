"""
Gerador de Gráficos Avançados
"""

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from pathlib import Path

class Visualizador:
    def __init__(self, diretorio_saida="resultados"):
        self.diretorio_saida = Path(diretorio_saida)
        self.diretorio_saida.mkdir(exist_ok=True)
        
        # Configuração de Estilo
        sns.set_theme(style="darkgrid")
        plt.rcParams['figure.figsize'] = (12, 6)
        plt.rcParams['font.size'] = 10

    def plotar_previsao(self, datas, y_real, y_pred, nome_arquivo="previsao_petroleo.png"):
        """Plota a previsão vs dados reais."""
        plt.figure(figsize=(14, 7))
        
        plt.plot(datas, y_real, label='Preço Real (Brent)', color='#2E86AB', linewidth=2)
        plt.plot(datas, y_pred, label='Previsão Deep Oil', color='#A23B72', linestyle='--', linewidth=2)
        
        plt.title('Previsão de Preço do Petróleo - Modelo Híbrido Transformer-LSTM', fontsize=16)
        plt.xlabel('Data')
        plt.ylabel('Preço (USD)')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        caminho = self.diretorio_saida / nome_arquivo
        plt.savefig(caminho, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Gráfico salvo em: {caminho}")

    def plotar_perda(self, historico, nome_arquivo="curva_aprendizado.png"):
        """Plota a curva de aprendizado (Loss)."""
        plt.figure()
        
        plt.plot(historico['loss_treino'], label='Treino', color='#F18F01')
        plt.plot(historico['loss_val'], label='Validação', color='#6A994E')
        
        plt.title('Curva de Aprendizado (Loss)', fontsize=14)
        plt.xlabel('Época')
        plt.ylabel('Loss (MSE)')
        plt.legend()
        plt.yscale('log')
        
        caminho = self.diretorio_saida / nome_arquivo
        plt.savefig(caminho, dpi=300)
        plt.close()

    def plotar_residuos(self, y_real, y_pred, nome_arquivo="residuos.png"):
        """Plota a distribuição dos resíduos (erros)."""
        residuos = y_real - y_pred
        
        plt.figure()
        sns.histplot(residuos, kde=True, color='#C73E1D')
        plt.title('Distribuição dos Resíduos de Previsão')
        plt.xlabel('Erro (Real - Previsto)')
        
        caminho = self.diretorio_saida / nome_arquivo
        plt.savefig(caminho, dpi=300)
        plt.close()
