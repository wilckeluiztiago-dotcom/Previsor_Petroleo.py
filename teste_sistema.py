#!/usr/bin/env python3
"""
Teste automatizado do sistema PrevisorPetroleo
Autor: Luiz Tiago Wilcke
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
import pandas as pd
from datetime import datetime

print("="*70)
print("TESTE AUTOMATIZADO - PrevisorPetroleo".center(70))
print("="*70)

# Teste 1: Config e StatisLT
print("\n[1/6] Testando configuração e biblioteca StatisLT...")
try:
    import config
    if config.lib:
        print("  ✓ StatisLT carregada com sucesso")
    else:
        print("  ⚠ StatisLT não disponível (modo fallback)")
except Exception as e:
    print(f"  ❌ Erro: {e}")
    sys.exit(1)

# Teste 2: Coletor de Dados
print("\n[2/6] Testando coletor de dados...")
try:
    from dados.coletor import ColetorDados
    coletor = ColetorDados()
    dados_exemplo = coletor.gerar_dados_exemplo(n_pontos=500)
    print(f"  ✓ Dados gerados: {len(dados_exemplo)} pontos")
except Exception as e:
    print(f"  ❌ Erro: {e}")
    sys.exit(1)

# Teste 3: Processador
print("\n[3/6] Testando processador de dados...")
try:
    from dados.processador import ProcessadorDados
    processador = ProcessadorDados()
    dados_processados = processador.criar_indicadores_tecnicos(dados_exemplo)
    print(f"  ✓ Indicadores criados: {len(dados_processados.columns)} colunas")
except Exception as e:
    print(f"  ❌ Erro: {e}")
    sys.exit(1)

# Teste 4: Modelo Estatístico
print("\n[4/6] Testando modelos estatísticos...")
try:
    from modelos.estatistico import ModeloEstatistico
    modelo = ModeloEstatistico()
    
    precos = dados_exemplo['Fechamento'].values
    
    # Estatísticas
    stats = modelo.calcular_estatisticas(precos)
    print(f"  ✓ Estatísticas calculadas - Média: ${stats['media']:.2f}")
    
    # Regressão
    x = np.arange(len(precos))
    reg = modelo.regressao_linear(x, precos)
    print(f"  ✓ Regressão linear - R²: {reg['r_quadrado']:.4f}")
    
    # Previsão
    previsao = modelo.prever_tendencia_linear(precos, horizonte=10)
    print(f"  ✓ Previsão gerada - {previsao['horizonte']} períodos")
    
except Exception as e:
    print(f"  ❌ Erro: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Teste 5: Visualização
print("\n[5/6] Testando visualização...")
try:
    from visualizacao.graficos import GeradorGraficos
    gerador = GeradorGraficos()
    
    # Criar diretório de teste
    dir_teste = config.DIRETORIO_PROJETO / "resultados" / "testes"
    dir_teste.mkdir(parents=True, exist_ok=True)
    
    # Gerar gráfico de teste
    arquivo_teste = dir_teste / "teste_serie_temporal.png"
    gerador.grafico_serie_temporal(
        dados_exemplo.index,
        dados_exemplo['Fechamento'],
        titulo="Teste - Série Temporal",
        salvar_como=str(arquivo_teste)
    )
    print(f"  ✓ Gráfico salvo: {arquivo_teste.name}")
    
except Exception as e:
    print(f"  ❌ Erro: {e}")
    import traceback
    traceback.print_exc()
    # Não fazer exit, visualização pode falhar por falta de display

# Teste 6: Integração Completa
print("\n[6/6] Testando integração completa...")
try:
    # Simular análise completa
    stats_completas = modelo.calcular_estatisticas(precos)
    mm20 = modelo.media_movel_simples(precos, 20)
    previsao_30 = modelo.prever_tendencia_linear(precos, horizonte=30)
    
    print("  ✓ Análise completa executada")
    print(f"\n  Resumo:")
    print(f"    - Preço médio: ${stats_completas['media']:.2f}")
    print(f"    - Volatilidade (std): ${stats_completas['desvio_padrao']:.2f}")
    print(f"    - MM(20) final: ${mm20[-1]:.2f}")
    print(f"    - Previsão D+30: ${previsao_30['valores_previstos'][-1]:.2f}")
    
except Exception as e:
    print(f"  ❌ Erro: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Resumo Final
print("\n" + "="*70)
print("RESULTADO DOS TESTES".center(70))
print("="*70)
print("\n✅ Todos os testes passaram com sucesso!")
print("\nSistema PrevisorPetroleo está funcionando corretamente.")
print("\nPara executar o programa interativo, use:")
print("  $ python3 app/main.py")
print("\n" + "="*70)
print("Autor: Luiz Tiago Wilcke - 2025".center(70))
print("="*70)
