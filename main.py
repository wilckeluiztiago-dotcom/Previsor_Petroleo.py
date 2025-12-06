"""
Deep Oil - Sistema Avançado de Previsão de Preços de Petróleo
Autor: Luiz Tiago Wilcke
Versão: 1.0.0
"""

import sys
import os
import numpy as np
import pandas as pd
from datetime import datetime

# Adicionar diretório atual ao path para imports
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from dados.carregador import CarregadorDados
from dados.indicadores import IndicadoresTecnicos
from dados.macro import DadosMacro
from dados.processador import ProcessadorDados
from neuro_core.otimizadores import Adam
from neuro_core.perdas import MSE
from modelos.transformer_lstm import TransformerLSTM
from treino.treinador import Treinador
from visualizacao.graficos import Visualizador
from visualizacao.relatorio import Relatorio

def main():
    print("="*60)
    print("INICIANDO DEEP OIL PREDICTION SYSTEM")
    print("Autor: Luiz Tiago Wilcke")
    print("="*60)
    
    # 1. Carregamento e Processamento de Dados
    print("\n[1/6] Carregando dados...")
    carregador = CarregadorDados()
    # Tenta carregar dados reais, se falhar ou vazio, gera sintéticos
    try:
        df = carregador.carregar_dados_reais(inicio="2010-01-01")
        if df.empty:
            raise Exception("Dados vazios")
    except Exception as e:
        print(f"Erro ao carregar dados reais ({e}). Usando dados sintéticos.")
        df = carregador.gerar_dados_sinteticos()
        
    print("\n[2/6] Engenharia de Features...")
    df = IndicadoresTecnicos.adicionar_todos(df)
    macro = DadosMacro()
    df = macro.integrar_macro(df)
    print(f"Features totais: {df.shape[1]}")
    
    print("\n[3/6] Preparação de Sequências...")
    processador = ProcessadorDados(janela_seq=60, horizonte_prev=1)
    X, y = processador.preparar_dados(df)
    
    X_treino, X_teste, y_treino, y_teste = processador.dividir_treino_teste(X, y)
    print(f"Treino: {X_treino.shape}, Teste: {X_teste.shape}")
    
    # 2. Configuração do Modelo
    print("\n[4/6] Inicializando Modelo Híbrido (Transformer-LSTM)...")
    modelo = TransformerLSTM(
        entrada_dim=X_treino.shape[2],
        d_model=64,
        num_heads=4,
        lstm_units=128,
        dropout=0.1
    )
    
    otimizador = Adam(modelo.parametros, lr=0.001)
    criterio = MSE()
    
    # 3. Treinamento
    print("\n[5/6] Treinando Rede Neural...")
    treinador = Treinador(modelo, otimizador, criterio)
    historico = treinador.treinar(X_treino, y_treino, X_teste, y_teste, epocas=15, batch_size=32)
    
    # 4. Avaliação e Resultados
    print("\n[6/6] Gerando Resultados e Visualizações...")
    visualizador = Visualizador()
    relatorio = Relatorio()
    
    # Previsão no conjunto de teste
    from neuro_core.tensores import Tensor
    pred_tensor = modelo(Tensor(X_teste))
    y_pred_norm = pred_tensor.dados
    
    # Desnormalizar
    y_real = processador.desnormalizar_previsao(y_teste)
    y_pred = processador.desnormalizar_previsao(y_pred_norm)
    
    # Métricas Finais
    from treino.metricas import Metricas
    metricas = Metricas.calcular(y_real, y_pred)
    
    # Salvar Gráficos
    datas_teste = df.index[-len(y_teste):]
    visualizador.plotar_previsao(datas_teste, y_real, y_pred)
    visualizador.plotar_perda(historico)
    visualizador.plotar_residuos(y_real, y_pred)
    
    # Gerar Relatório
    config = {
        'Modelo': 'Transformer-LSTM Híbrido',
        'Janela Sequência': 60,
        'Features': X_treino.shape[2],
        'Otimizador': 'Adam',
        'Epochs': 15
    }
    relatorio.gerar_txt(metricas, config)
    
    print("\n" + "="*60)
    print("PROCESSO CONCLUÍDO COM SUCESSO!")
    print("Verifique a pasta 'resultados' para os arquivos gerados.")
    print("="*60)

if __name__ == "__main__":
    main()
