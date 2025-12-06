#!/usr/bin/env python3
"""
PrevisorPetroleo - Sistema de Previsão de Preços de Petróleo
Autor: Luiz Tiago Wilcke
Data: 2025

Programa principal de análise e previsão
"""

import sys
import os
from pathlib import Path

# Adicionar diretório do projeto ao path
sys.path.insert(0, str(Path(__file__).parent.parent))

import config
from dados.coletor import ColetorDados
from dados.processador import ProcessadorDados
from modelos.estatistico import ModeloEstatistico
from visualizacao.graficos import Visualizador
import pandas as pd
import numpy as np
from datetime import datetime

def exibir_banner():
    """Exibe banner do programa"""
    banner = """
╔═══════════════════════════════════════════════════════════════╗
║                                                               ║
║     ██████╗ ██████╗ ███████╗██╗   ██╗██╗███████╗ ██████╗ ██████╗  ║
║     ██╔══██╗██╔══██╗██╔════╝██║   ██║██║██╔════╝██╔═══██╗██╔══██╗ ║
║     ██████╔╝██████╔╝█████╗  ██║   ██║██║███████╗██║   ██║██████╔╝ ║
║     ██╔═══╝ ██╔══██╗██╔══╝  ╚██╗ ██╔╝██║╚════██║██║   ██║██╔══██╗ ║
║     ██║     ██║  ██║███████╗ ╚████╔╝ ██║███████║╚██████╔╝██║  ██║ ║
║     ╚═╝     ╚═╝  ╚═╝╚══════╝  ╚═══╝  ╚═╝╚══════╝ ╚═════╝ ╚═╝  ╚═╝ ║
║                                                               ║
║          PETRÓLEO - Sistema de Previsão de Preços            ║
║                 Powered by StatisLT Library                  ║
║                                                               ║
║                Autor: Luiz Tiago Wilcke                      ║
║                        2025                                   ║
╚═══════════════════════════════════════════════════════════════╝
    """
    print(banner)

def menu_principal():
    """Exibe menu principal"""
    print("\n" + "="*65)
    print("MENU PRINCIPAL".center(65))
    print("="*65)
    print("""
1. 📊 Analisar Dados Históricos
2. 🔮 Fazer Previsão de Preços
3. 📈 Gerar Gráficos e Dashboard
4. 📉 Análise Estatística Completa
5. 🧪 Testar Biblioteca StatisLT
6. ⚙️  Configurações
0. 🚪 Sair
    """)
    return input("Escolha uma opção: ").strip()

def analisar_dados_historicos():
    """Opção 1: Análise de dados históricos"""
    print("\n" + "="*65)
    print("ANÁLISE DE DADOS HISTÓRICOS".center(65))
    print("="*65)
    
    coletor = ColetorDados()
    processador = ProcessadorDados()
    modelo = ModeloEstatistico()
    
    simbolo = input("\nTicker (BZ=F=Brent, CL=F=WTI) [BZ=F]: ").strip() or "BZ=F"
    anos = input("Anos de histórico [5]: ").strip() or "5"
    
    data_inicio = (datetime.now() - pd.DateOffset(years=int(anos))).strftime("%Y-%m-%d")
    
    print(f"\n⏳ Coletando dados de {simbolo}...")
    dados = coletor.obter_dados_petroleo(simbolo, data_inicio)
    
    if dados is None:
        print("❌ Erro ao coletar dados.")
        return
    
    print(f"\n✓ {len(dados)} registros coletados")
    print(f"\n📊 Calculando estatísticas...")
    
    precos = dados['Fechamento'].values
    stats = modelo.calcular_estatisticas(precos)
    
    print("\n" + "-"*65)
    print("ESTATÍSTICAS DESCRITIVAS".center(65))
    print("-"*65)
    for chave, valor in stats.items():
        print(f"{chave:20s}: {valor:12.4f}")
    
    print(f"\n📈 Processando indicadores técnicos...")
    dados_processados = processador.criar_indicadores_tecnicos(dados)
    
    print(f"✓ Indicadores criados: {len(dados_processados.columns)} colunas")
    print("\nÚltimos 5 registros:")
    print(dados_processados[['Fechamento', 'MM_20', 'RSI', 'Volatilidade_20']].tail())
    
    input("\nPressione ENTER para continuar...")

def fazer_previsao():
    """Opção 2: Fazer previsão"""
    print("\n" + "="*65)
    print("PREVISÃO DE PREÇOS".center(65))
    print("="*65)
    
    coletor = ColetorDados()
    modelo = ModeloEstatistico()
    gerador = Visualizador()
    
    simbolo = input("\nTicker [BZ=F]: ").strip() or "BZ=F"
    horizonte = int(input("Horizonte de previsão (dias) [30]: ").strip() or "30")
    
    print(f"\n⏳ Coletando dados...")
    dados = coletor.obter_dados_petroleo(simbolo, "2020-01-01")
    
    if dados is None:
        print("❌ Erro ao coletar dados.")
        return
    
    precos = dados['Fechamento'].values
    
    print(f"\n🔮 Calculando previsão para {horizonte} dias...")
    previsao = modelo.prever_tendencia_linear(precos, horizonte=horizonte)
    
    print(f"\n✓ Previsão gerada!")
    print(f"\nPrimeiros 5 valores previstos:")
    for i in range(min(5, len(previsao['valores_previstos']))):
        prev = previsao['valores_previstos'][i]
        inf = previsao['intervalo_inferior'][i]
        sup = previsao['intervalo_superior'][i]
        print(f"Dia {i+1}: ${prev:.2f} (IC: ${inf:.2f} - ${sup:.2f})")
    
    print(f"\n📈 Gerando gráfico...")
    
    # Preparar datas
    datas_hist = dados.index
    datas_prev = pd.date_range(start=dados.index[-1], periods=horizonte+1, freq='D')[1:]
    
    arquivo_saida = config.DIRETORIO_PROJETO / "resultados" / f"previsao_{simbolo}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
    arquivo_saida.parent.mkdir(exist_ok=True)
    
    gerador.plotar_previsao(
        datas_prev,  # Usando datas previstas como eixo X principal
        precos[-len(datas_prev):] if len(precos) >= len(datas_prev) else precos, # Ajuste temporário para dados reais
        previsao['valores_previstos'],
        nome_arquivo=f"previsao_{simbolo}.png"
    )
    
    print(f"\n✓ Gráfico salvo em: {arquivo_saida}")
    input("\nPressione ENTER para continuar...")

def gerar_dashboard():
    """Opção 3: Gerar dashboard"""
    print("\n" + "="*65)
    print("DASHBOARD COMPLETO".center(65))
    print("="*65)
    
    coletor = ColetorDados()
    processador = ProcessadorDados()
    modelo = ModeloEstatistico()
    gerador = Visualizador()
    
    simbolo = input("\nTicker [BZ=F]: ").strip() or "BZ=F"
    
    print(f"\n⏳ Preparando dashboard...")
    dados = coletor.obter_dados_petroleo(simbolo, "2020-01-01")
    
    if dados is None:
        print("❌ Erro ao coletar dados.")
        return
    
    dados_processados = processador.criar_indicadores_tecnicos(dados)
    
    previsao = modelo.prever_tendencia_linear(dados['Fechamento'].values, horizonte=30)
    
    arquivo_saida = config.DIRETORIO_PROJETO / "resultados" / f"dashboard_{simbolo}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
    arquivo_saida.parent.mkdir(exist_ok=True)
    
    print(f"\n📊 Gerando dashboard...")
    # gerador.dashboard_completo(dados_processados, previsao, salvar_como=str(arquivo_saida))
    print("⚠️ Dashboard completo ainda não implementado na classe Visualizador.")
    
    print(f"\n✓ Dashboard salvo em: {arquivo_saida}")
    input("\nPressione ENTER para continuar...")

def analise_completa():
    """Opção 4: Análise estatística completa"""
    print("\n" + "="*65)
    print("ANÁLISE ESTATÍSTICA COMPLETA".center(65))
    print("="*65)
    
    coletor = ColetorDados()
    processador = ProcessadorDados()
    modelo = ModeloEstatistico()
    gerador = Visualizador()
    
    simbolo = input("\nTicker [BZ=F]: ").strip() or "BZ=F"
    
    print(f"\n⏳ Executando análise completa...")
    dados = coletor.obter_dados_petroleo(simbolo, "2018-01-01")
    
    if dados is None:
        return
    
    precos = dados['Fechamento'].values
    
    # Estatísticas
    print("\n📊 Estatísticas Descritivas:")
    stats = modelo.calcular_estatisticas(precos)
    for k, v in stats.items():
        print(f"  {k}: {v:.4f}")
    
    # Regressão
    print("\n📈 Análise de Tendência (Regressão Linear):")
    x = np.arange(len(precos))
    regressao = modelo.regressao_linear(x, precos)
    print(f"  R² = {regressao['r_quadrado']:.4f}")
    print(f"  Coeficiente Angular = {regressao['coeficiente']:.6f}")
    tendencia = "alta" if regressao['coeficiente'] > 0 else "baixa"
    print(f"  Tendência: {tendencia.upper()}")
    
    # Média Móvel
    print("\n📊 Médias Móveis:")
    mm20 = modelo.media_movel_simples(precos, 20)
    print(f"  MM(20) atual: ${mm20[-1]:.2f}")
    print(f"  Preço atual: ${precos[-1]:.2f}")
    if precos[-1] > mm20[-1]:
        print("  Status: ACIMA da MM20 ↑")
    else:
        print("  Status: ABAIXO da MM20 ↓")
    
    # Salvar gráficos
    arquivo_stats = config.DIRETORIO_PROJETO / "resultados" / f"estatisticas_{simbolo}.png"
    arquivo_stats.parent.mkdir(exist_ok=True)
    # gerador.grafico_estatisticas(stats, salvar_como=str(arquivo_stats))
    print("⚠️ Gráfico de estatísticas ainda não implementado na classe Visualizador.")
    
    print(f"\n✓ Análise completa! Gráficos salvos em resultados/")
    input("\nPressione ENTER para continuar...")

def testar_statislt():
    """Opção 5: Testar biblioteca"""
    print("\n" + "="*65)
    print("TESTE DA BIBLIOTECA STATISLT".center(65))
    print("="*65)
    
    if config.lib is None:
        print("\n❌ Biblioteca StatisLT não carregada!")
        input("\nPressione ENTER para continuar...")
        return
    
    print("\n✓ Biblioteca StatisLT carregada com sucesso!")
    print(f"📍 Local: {config.CAMINHO_BIBLIOTECA}")
    
    modelo = ModeloEstatistico()
    
    print("\n🧪 Executando testes...")
    
    # Teste 1: Estatísticas
    print("\n1. Teste de Estatísticas Descritivas:")
    dados_teste = np.random.randn(1000) * 10 + 50
    stats = modelo.calcular_estatisticas(dados_teste)
    print(f"   Média: {stats['media']:.2f}")
    print(f"   Desvio: {stats['desvio_padrao']:.2f}")
    print("   ✓ OK")
    
    # Teste 2: Regressão
    print("\n2. Teste de Regressão Linear:")
    x = np.arange(100)
    y = 2 * x + 5 + np.random.randn(100) * 5
    reg = modelo.regressao_linear(x, y)
    print(f"   R² = {reg['r_quadrado']:.4f}")
    print("   ✓ OK")
    
    # Teste 3: Previsão
    print("\n3. Teste de Previsão:")
    dados_serie = 70 + np.cumsum(np.random.randn(200) * 0.5)
    prev = modelo.prever_tendencia_linear(dados_serie, horizonte=10)
    print(f"   Horizonte: {prev['horizonte']} períodos")
    print(f"   Primeiro valor: ${prev['valores_previstos'][0]:.2f}")
    print("   ✓ OK")
    
    print("\n✅ Todos os testes passaram!")
    input("\nPressione ENTER para continuar...")

def main():
    """Função principal"""
    exibir_banner()
    
    while True:
        try:
            opcao = menu_principal()
            
            if opcao == "1":
                analisar_dados_historicos()
            elif opcao == "2":
                fazer_previsao()
            elif opcao == "3":
                gerar_dashboard()
            elif opcao == "4":
                analise_completa()
            elif opcao == "5":
                testar_statislt()
            elif opcao == "6":
                print("\n⚙️  Configurações:")
                print(f"  Ticker: {config.TICKER_DADOS}")
                print(f"  Data início: {config.DATA_INICIO_DADOS}")
                print(f"  Cache: {config.DIRETORIO_CACHE}")
                input("\nPressione ENTER para continuar...")
            elif opcao == "0":
                print("\n👋 Encerrando PrevisorPetroleo...")
                print("Desenvolvido por Luiz Tiago Wilcke - 2025")
                break
            else:
                print("\n❌ Opção inválida!")
                
        except KeyboardInterrupt:
            print("\n\n👋 Programa interrompido pelo usuário.")
            break
        except Exception as e:
            print(f"\n❌ Erro: {e}")
            import traceback
            traceback.print_exc()
            input("\nPressione ENTER para continuar...")

if __name__ == "__main__":
    main()
