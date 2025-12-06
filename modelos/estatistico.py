"""
Módulo de Modelos Estatísticos
Autor: Luiz Tiago Wilcke

Modelos de previsão usando biblioteca StatisLT
"""

import numpy as np
import ctypes
from config import lib, SLT_Previsao, SLT_ModeloARIMA, SLT_EstatisticasDescritivas

class ModeloEstatistico:
    """Interface Python para modelos estatísticos da biblioteca StatisLT"""
    
    def __init__(self):
        self.lib_disponivel = lib is not None
        if not self.lib_disponivel:
            print("⚠ StatisLT não disponível. Usando fallback Python.")
    
    def calcular_estatisticas(self, dados):
        """Calcula estatísticas descritivas"""
        dados_array = np.array(dados, dtype=np.float64)
        n = len(dados_array)
        
        if self.lib_disponivel:
            # Usar biblioteca C
            dados_c = dados_array.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
            stats = lib.SLT_CalcularEstatisticas(dados_c, n)
            
            return {
                'media': stats.media,
                'mediana': stats.mediana,
                'desvio_padrao': stats.desvio_padrao,
                'variancia': stats.variancia,
                'assimetria': stats.assimetria,
                'curtose': stats.curtose,
                'minimo': stats.minimo,
                'maximo': stats.maximo,
                'quartil_1': stats.quartil_1,
                'quartil_3': stats.quartil_3
            }
        else:
            # Fallback Python
            return {
                'media': np.mean(dados_array),
                'mediana': np.median(dados_array),
                'desvio_padrao': np.std(dados_array, ddof=1),
                'variancia': np.var(dados_array, ddof=1),
                'assimetria': 0.0,
                'curtose': 0.0,
                'minimo': np.min(dados_array),
                'maximo': np.max(dados_array),
                'quartil_1': np.percentile(dados_array, 25),
                'quartil_3': np.percentile(dados_array, 75)
            }
    
    def regressao_linear(self, x, y):
        """Regressão linear usando StatisLT"""
        x_array = np.array(x, dtype=np.float64)
        y_array = np.array(y, dtype=np.float64)
        n = len(x_array)
        
        if self.lib_disponivel:
            x_c = x_array.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
            y_c = y_array.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
            
            a = ctypes.c_double()
            b = ctypes.c_double()
            
            r2 = lib.SLT_RegressaoLinear(x_c, y_c, n, ctypes.byref(a), ctypes.byref(b))
            
            return {
                'intercepto': a.value,
                'coeficiente': b.value,
                'r_quadrado': r2
            }
        else:
            # Fallback NumPy
            coef, intercepto = np.polyfit(x_array, y_array, 1)
            y_pred = intercepto + coef * x_array
            ss_res = np.sum((y_array - y_pred) ** 2)
            ss_tot = np.sum((y_array - np.mean(y_array)) ** 2)
            r2 = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0
            
            return {
                'intercepto': intercepto,
                'coeficiente': coef,
                'r_quadrado': r2
            }
    
    def prever_tendencia_linear(self, dados, horizonte=30, confianca=0.95):
        """Previsão usando tendência linear"""
        dados_array = np.array(dados, dtype=np.float64)
        n = len(dados_array)
        
        if self.lib_disponivel:
            dados_c = dados_array.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
            
            previsao_c = lib.SLT_PreverTendenciaLinear(dados_c, n, horizonte, confianca)
            
            # Converter para arrays Python
            previstos = np.array([previsao_c.valores_previstos[i] for i in range(horizonte)])
            inf = np.array([previsao_c.intervalo_inferior[i] for i in range(horizonte)])
            sup = np.array([previsao_c.intervalo_superior[i] for i in range(horizonte)])
            
            # Liberar memória C
            lib.SLT_LiberarPrevisao(ctypes.byref(previsao_c))
            
            return {
                'valores_previstos': previstos,
                'intervalo_inferior': inf,
                'intervalo_superior': sup,
                'horizonte': horizonte
            }
        else:
            # Fallback: regressão linear simples
            x = np.arange(n)
            resultado_reg = self.regressao_linear(x, dados_array)
            
            x_futuro = np.arange(n, n + horizonte)
            previstos = resultado_reg['intercepto'] + resultado_reg['coeficiente'] * x_futuro
            
            # Intervalo de confiança aproximado
            erro_std = np.std(dados_array) * np.sqrt(1 + 1/n)
            z = 1.96  # 95%
            margem = z * erro_std
            
            return {
                'valores_previstos': previstos,
                'intervalo_inferior': previstos - margem,
                'intervalo_superior': previstos + margem,
                'horizonte': horizonte
            }
    
    def media_movel_simples(self, dados, janela=20):
        """Média móvel simples"""
        dados_array = np.array(dados, dtype=np.float64)
        n = len(dados_array)
        resultado = np.zeros(n, dtype=np.float64)
        
        if self.lib_disponivel:
            dados_c = dados_array.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
            resultado_c = resultado.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
            
            lib.SLT_MediaMovelSimples(dados_c, n, janela, resultado_c)
            
            return resultado
        else:
            # Fallback pandas-style
            for i in range(n):
                if i < janela - 1:
                    resultado[i] = dados_array[i]
                else:
                    resultado[i] = np.mean(dados_array[i-janela+1:i+1])
            return resultado
    
    def calcular_metricas_erro(self, valores_reais, valores_previstos):
        """Calcula RMSE, MAE e MAPE"""
        reais = np.array(valores_reais, dtype=np.float64)
        previstos = np.array(valores_previstos, dtype=np.float64)
        n = len(reais)
        
        if self.lib_disponivel:
            reais_c = reais.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
            prev_c = previstos.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
            
            rmse = ctypes.c_double()
            mae = ctypes.c_double()
            mape = ctypes.c_double()
            
            lib.SLT_CalcularErros(reais_c, prev_c, n, 
                                 ctypes.byref(rmse), ctypes.byref(mae), ctypes.byref(mape))
            
            return {
                'RMSE': rmse.value,
                'MAE': mae.value,
                'MAPE': mape.value
            }
        else:
            erro = reais - previstos
            rmse = np.sqrt(np.mean(erro ** 2))
            mae = np.mean(np.abs(erro))
            mape = np.mean(np.abs(erro / (reais + 1e-8))) * 100
            
            return {'RMSE': rmse, 'MAE': mae, 'MAPE': mape}


# Teste do módulo
if __name__ == "__main__":
    print("🧪 Testando ModeloEstatistico...\n")
    
    modelo = ModeloEstatistico()
    
    # Dados de teste
    np.random.seed(42)
    dados_teste = 70 + np.cumsum(np.random.randn(100) * 0.5)
    
    # Estatísticas
    stats = modelo.calcular_estatisticas(dados_teste)
    print("📊 Estatísticas Descritivas:")
    for chave, valor in stats.items():
        print(f"  {chave}: {valor:.4f}")
    
    # Regressão
    x = np.arange(len(dados_teste))
    regressao = modelo.regressao_linear(x, dados_teste)
    print(f"\n📈 Regressão Linear:")
    print(f"  R²: {regressao['r_quadrado']:.4f}")
    print(f"  Coeficiente: {regressao['coeficiente']:.6f}")
    
    # Previsão
    previsao = modelo.prever_tendencia_linear(dados_teste, horizonte=10)
    print(f"\n🔮 Previsão (10 períodos):")
    print(f"  {previsao['valores_previstos'][:5]}")
    
    print("\n✓ Testes concluídos!")
