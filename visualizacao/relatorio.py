"""
Gerador de Relatórios Detalhados
"""

from pathlib import Path
from datetime import datetime

class Relatorio:
    def __init__(self, diretorio_saida="resultados"):
        self.diretorio_saida = Path(diretorio_saida)
        self.diretorio_saida.mkdir(exist_ok=True)

    def gerar_txt(self, metricas, config_modelo, nome_arquivo="relatorio_final.txt"):
        """Gera um arquivo de texto com todos os detalhes e precisão de 10 dígitos."""
        
        conteudo = []
        conteudo.append("="*60)
        conteudo.append(f"RELATÓRIO DE PREVISÃO DE PETRÓLEO (DEEP OIL)")
        conteudo.append(f"Data de Geração: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        conteudo.append("="*60)
        conteudo.append("\n")
        
        conteudo.append("1. CONFIGURAÇÃO DO MODELO")
        conteudo.append("-" * 30)
        for k, v in config_modelo.items():
            conteudo.append(f"{k:<20}: {v}")
        conteudo.append("\n")
        
        conteudo.append("2. MÉTRICAS DE DESEMPENHO (Alta Precisão)")
        conteudo.append("-" * 30)
        for k, v in metricas.items():
            conteudo.append(f"{k:<10}: {v:.10f}")
            
        conteudo.append("\n")
        conteudo.append("="*60)
        conteudo.append("Sistema desenvolvido por Luiz Tiago Wilcke")
        conteudo.append("="*60)
        
        texto_final = "\n".join(conteudo)
        
        caminho = self.diretorio_saida / nome_arquivo
        with open(caminho, 'w', encoding='utf-8') as f:
            f.write(texto_final)
            
        print(f"Relatório salvo em: {caminho}")
