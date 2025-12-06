"""
PrevisorPetroleo - Sistema de Previsão de Preços de Petróleo
Autor: Luiz Tiago Wilcke
Data: 2025

Configurações globais e interface com biblioteca StatisLT
"""

import ctypes
import os
from pathlib import Path

# ============================================================================
# CARREGAR BIBLIOTECA STATISLT
# ============================================================================

DIRETORIO_PROJETO = Path(__file__).parent.absolute()
CAMINHO_BIBLIOTECA = DIRETORIO_PROJETO / "libStatisLT.so"

try:
    lib = ctypes.CDLL(str(CAMINHO_BIBLIOTECA))
    print(f"✓ Biblioteca StatisLT carregada: {CAMINHO_BIBLIOTECA}")
except OSError as e:
    print(f"⚠ Aviso: Biblioteca StatisLT não encontrada. Funções estatísticas limitadas.")
    lib = None

# ============================================================================
# ESTRUTURAS C PARA CTYPES
# ============================================================================

class SLT_EstatisticasDescritivas(ctypes.Structure):
    _fields_ = [
        ("media", ctypes.c_double),
        ("mediana", ctypes.c_double),
        ("desvio_padrao", ctypes.c_double),
        ("variancia", ctypes.c_double),
        ("assimetria", ctypes.c_double),
        ("curtose", ctypes.c_double),
        ("minimo", ctypes.c_double),
        ("maximo", ctypes.c_double),
        ("quartil_1", ctypes.c_double),
        ("quartil_3", ctypes.c_double),
    ]

class SLT_Previsao(ctypes.Structure):
    _fields_ = [
        ("valores_previstos", ctypes.POINTER(ctypes.c_double)),
        ("intervalo_inferior", ctypes.POINTER(ctypes.c_double)),
        ("intervalo_superior", ctypes.POINTER(ctypes.c_double)),
        ("tamanho", ctypes.c_int),
        ("confianca", ctypes.c_double),
    ]

class SLT_ModeloARIMA(ctypes.Structure):
    _fields_ = [
        ("p", ctypes.c_int),
        ("d", ctypes.c_int),
        ("q", ctypes.c_int),
        ("coeficientes_ar", ctypes.POINTER(ctypes.c_double)),
        ("coeficientes_ma", ctypes.POINTER(ctypes.c_double)),
        ("aic", ctypes.c_double),
        ("bic", ctypes.c_double),
    ]

# Configurar funções se biblioteca estiver disponível
if lib:
    lib.SLT_CalcularEstatisticas.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.c_int]
    lib.SLT_CalcularEstatisticas.restype = SLT_EstatisticasDescritivas
    
    lib.SLT_RegressaoLinear.argtypes = [
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)
    ]
    lib.SLT_RegressaoLinear.restype = ctypes.c_double
    
    lib.SLT_PreverTendenciaLinear.argtypes = [
        ctypes.POINTER(ctypes.c_double), ctypes.c_int, ctypes.c_int, ctypes.c_double
    ]
    lib.SLT_PreverTendenciaLinear.restype = SLT_Previsao
    
    lib.SLT_LiberarPrevisao.argtypes = [ctypes.POINTER(SLT_Previsao)]
    lib.SLT_LiberarPrevisao.restype = None

# ============================================================================
# CONFIGURAÇÕES DO SISTEMA
# ============================================================================

# Dados
TICKER_DADOS = "BZ=F"  # Brent Crude Oil Futures
DATA_INICIO_DADOS = "2010-01-01"
DIRETORIO_CACHE = DIRETORIO_PROJETO / "dados" / "cache"
DIRETORIO_CACHE.mkdir(parents=True, exist_ok=True)

# Previsão
HORIZONTE_PREVISAO_PADRAO = 30  # 30 dias
CONFIANCA_PADRAO = 0.95  # 95%

# Interface
TITULO_APP = "PrevisorPetroleo AI - Powered by StatisLT"
TEMA_APP = "dark"

# Cores para gráficos
CORES_GRAFICOS = {
    'preco_real': '#2E86AB',
    'previsao': '#A23B72',
    'intervalo': '#F18F01',
    'tendencia': '#C73E1D',
    'media_movel': '#6A994E'
}

print(f"✓ Configuração inicializada - Autor: Luiz Tiago Wilcke")
