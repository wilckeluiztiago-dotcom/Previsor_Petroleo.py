/*
 * StatisLT - Biblioteca de Estatística de Alta Performance
 * Autor: Luiz Tiago Wilcke
 * Data: 2025
 * 
 * Biblioteca avançada para análise estatística e séries temporais
 * otimizada para previsão de preços de commodities
 */

#ifndef STATISLT_H
#define STATISLT_H

#include <stddef.h>
#include <stdbool.h>

// ============================================================================
// ESTRUTURAS DE DADOS
// ============================================================================

typedef struct {
    double media;
    double mediana;
    double desvio_padrao;
    double variancia;
    double assimetria;
    double curtose;
    double minimo;
    double maximo;
    double quartil_1;
    double quartil_3;
} SLT_EstatisticasDescritivas;

typedef struct {
    double* coeficientes;
    int grau;
    double r_quadrado;
    double erro_padrao;
} SLT_ModeloRegressao;

typedef struct {
    double* valores_previstos;
    double* intervalo_inferior;
    double* intervalo_superior;
    int tamanho;
    double confianca;
} SLT_Previsao;

typedef struct {
    double* autocorrelacao;
    double* autocorrelacao_parcial;
    int lags;
} SLT_Autocorrelacao;

typedef struct {
    int p; // ordem autorregressiva
    int d; // ordem de diferenciação
    int q; // ordem de média móvel
    double* coeficientes_ar;
    double* coeficientes_ma;
    double aic;
    double bic;
} SLT_ModeloARIMA;

// ============================================================================
// FUNÇÕES DE ESTATÍSTICA DESCRITIVA
// ============================================================================

/**
 * Calcula estatísticas descritivas completas de um vetor
 * @param dados: vetor de dados
 * @param tamanho: tamanho do vetor
 * @return estrutura com estatísticas descritivas
 */
SLT_EstatisticasDescritivas SLT_CalcularEstatisticas(const double* dados, int tamanho);

/**
 * Calcula a média de um vetor
 */
double SLT_Media(const double* dados, int tamanho);

/**
 * Calcula a mediana de um vetor
 */
double SLT_Mediana(double* dados, int tamanho);

/**
 * Calcula o desvio padrão
 */
double SLT_DesvioPadrao(const double* dados, int tamanho);

/**
 * Calcula a variância
 */
double SLT_Variancia(const double* dados, int tamanho);

/**
 * Calcula a assimetria (skewness)
 */
double SLT_Assimetria(const double* dados, int tamanho);

/**
 * Calcula a curtose (kurtosis)
 */
double SLT_Curtose(const double* dados, int tamanho);

// ============================================================================
// FUNÇÕES DE REGRESSÃO
// ============================================================================

/**
 * Regressão linear simples: y = a + bx
 * @param x: vetor de variável independente
 * @param y: vetor de variável dependente
 * @param tamanho: tamanho dos vetores
 * @param a: coeficiente linear (saída)
 * @param b: coeficiente angular (saída)
 * @return R²
 */
double SLT_RegressaoLinear(const double* x, const double* y, int tamanho, 
                           double* a, double* b);

/**
 * Regressão polinomial de grau n
 * @param x: vetor de variável independente
 * @param y: vetor de variável dependente
 * @param tamanho: tamanho dos vetores
 * @param grau: grau do polinômio
 * @return modelo de regressão
 */
SLT_ModeloRegressao SLT_RegressaoPolinomial(const double* x, const double* y, 
                                             int tamanho, int grau);

/**
 * Libera memória de modelo de regressão
 */
void SLT_LiberarModeloRegressao(SLT_ModeloRegressao* modelo);

// ============================================================================
// MÉDIAS MÓVEIS E SUAVIZAÇÃO
// ============================================================================

/**
 * Média móvel simples
 * @param dados: série temporal
 * @param tamanho: tamanho da série
 * @param janela: tamanho da janela móvel
 * @param resultado: vetor de saída (deve ter tamanho >= tamanho)
 */
void SLT_MediaMovelSimples(const double* dados, int tamanho, int janela, 
                           double* resultado);

/**
 * Média móvel ponderada exponencialmente (EMA)
 * @param dados: série temporal
 * @param tamanho: tamanho da série
 * @param alfa: fator de suavização (0 < alfa < 1)
 * @param resultado: vetor de saída
 */
void SLT_MediaMovelExponencial(const double* dados, int tamanho, double alfa, 
                               double* resultado);

/**
 * Suavização exponencial dupla (Holt)
 * @param dados: série temporal
 * @param tamanho: tamanho da série
 * @param alfa: parâmetro de nível
 * @param beta: parâmetro de tendência
 * @param resultado: vetor de saída
 */
void SLT_SuavizacaoDupla(const double* dados, int tamanho, 
                         double alfa, double beta, double* resultado);

/**
 * Suavização exponencial tripla (Holt-Winters)
 * @param dados: série temporal
 * @param tamanho: tamanho da série
 * @param alfa: parâmetro de nível
 * @param beta: parâmetro de tendência
 * @param gama: parâmetro de sazonalidade
 * @param sazonalidade: período sazonal
 * @param resultado: vetor de saída
 */
void SLT_SuavizacaoTripla(const double* dados, int tamanho, 
                          double alfa, double beta, double gama, 
                          int sazonalidade, double* resultado);

// ============================================================================
// ANÁLISE DE SÉRIES TEMPORAIS
// ============================================================================

/**
 * Calcula a autocorrelação (ACF) e autocorrelação parcial (PACF)
 * @param dados: série temporal
 * @param tamanho: tamanho da série
 * @param max_lags: número máximo de lags
 * @return estrutura com ACF e PACF
 */
SLT_Autocorrelacao SLT_CalcularAutocorrelacao(const double* dados, int tamanho, 
                                               int max_lags);

/**
 * Libera memória de autocorrelação
 */
void SLT_LiberarAutocorrelacao(SLT_Autocorrelacao* acf);

/**
 * Teste de estacionariedade Augmented Dickey-Fuller
 * @param dados: série temporal
 * @param tamanho: tamanho da série
 * @return estatística do teste (valores < -2.86 indicam estacionariedade)
 */
double SLT_TesteADF(const double* dados, int tamanho);

/**
 * Diferenciação de série temporal
 * @param dados: série temporal
 * @param tamanho: tamanho da série
 * @param ordem: ordem de diferenciação
 * @param resultado: série diferenciada (tamanho - ordem)
 */
void SLT_Diferenciar(const double* dados, int tamanho, int ordem, 
                     double* resultado);

// ============================================================================
// MODELO ARIMA
// ============================================================================

/**
 * Ajusta modelo ARIMA(p,d,q)
 * @param dados: série temporal
 * @param tamanho: tamanho da série
 * @param p: ordem autorregressiva
 * @param d: ordem de diferenciação
 * @param q: ordem de média móvel
 * @return modelo ARIMA ajustado
 */
SLT_ModeloARIMA SLT_AjustarARIMA(const double* dados, int tamanho, 
                                  int p, int d, int q);

/**
 * Previsão usando modelo ARIMA
 * @param modelo: modelo ARIMA ajustado
 * @param dados: série temporal original
 * @param tamanho: tamanho da série
 * @param horizonte: número de períodos a prever
 * @param confianca: nível de confiança (ex: 0.95)
 * @return previsões com intervalos de confiança
 */
SLT_Previsao SLT_PreverARIMA(const SLT_ModeloARIMA* modelo, 
                             const double* dados, int tamanho, 
                             int horizonte, double confianca);

/**
 * Libera memória de modelo ARIMA
 */
void SLT_LiberarModeloARIMA(SLT_ModeloARIMA* modelo);

/**
 * Libera memória de previsão
 */
void SLT_LiberarPrevisao(SLT_Previsao* previsao);

// ============================================================================
// CORRELAÇÃO E COVARIÂNCIA
// ============================================================================

/**
 * Calcula correlação de Pearson entre duas séries
 */
double SLT_Correlacao(const double* x, const double* y, int tamanho);

/**
 * Calcula matriz de correlação
 * @param dados: matriz de dados (n_series x tamanho)
 * @param n_series: número de séries
 * @param tamanho: tamanho de cada série
 * @param matriz: matriz de saída (n_series x n_series)
 */
void SLT_MatrizCorrelacao(const double** dados, int n_series, int tamanho, 
                          double** matriz);

/**
 * Calcula covariância entre duas séries
 */
double SLT_Covariancia(const double* x, const double* y, int tamanho);

// ============================================================================
// TESTES DE HIPÓTESE
// ============================================================================

/**
 * Teste t de Student para uma amostra
 * @param dados: amostra
 * @param tamanho: tamanho da amostra
 * @param media_hipotese: média sob H0
 * @param estatistica_t: estatística t (saída)
 * @param p_valor: p-valor (saída)
 */
void SLT_TesteT_UmaAmostra(const double* dados, int tamanho, 
                           double media_hipotese, 
                           double* estatistica_t, double* p_valor);

/**
 * Teste t para duas amostras independentes
 */
void SLT_TesteT_DuasAmostras(const double* amostra1, int n1, 
                             const double* amostra2, int n2,
                             double* estatistica_t, double* p_valor);

/**
 * Teste qui-quadrado de aderência
 * @param observados: frequências observadas
 * @param esperados: frequências esperadas
 * @param categorias: número de categorias
 * @return estatística qui-quadrado
 */
double SLT_TesteQuiQuadrado(const double* observados, const double* esperados, 
                            int categorias);

// ============================================================================
// FUNÇÕES DE PREVISÃO
// ============================================================================

/**
 * Previsão usando regressão linear com tendência
 * @param dados: série temporal
 * @param tamanho: tamanho da série
 * @param horizonte: número de períodos a prever
 * @return previsões
 */
SLT_Previsao SLT_PreverTendenciaLinear(const double* dados, int tamanho, 
                                        int horizonte, double confianca);

/**
 * Calcula métricas de erro de previsão
 * @param valores_reais: valores reais
 * @param valores_previstos: valores previstos
 * @param tamanho: tamanho dos vetores
 * @param rmse: raiz do erro quadrático médio (saída)
 * @param mae: erro absoluto médio (saída)
 * @param mape: erro percentual absoluto médio (saída)
 */
void SLT_CalcularErros(const double* valores_reais, 
                       const double* valores_previstos, int tamanho,
                       double* rmse, double* mae, double* mape);

// ============================================================================
// FUNÇÕES UTILITÁRIAS
// ============================================================================

/**
 * Normaliza dados (z-score)
 */
void SLT_Normalizar(const double* dados, int tamanho, double* resultado);

/**
 * Ordena vetor (quicksort)
 */
void SLT_Ordenar(double* dados, int tamanho);

/**
 * Calcula percentil
 */
double SLT_Percentil(const double* dados, int tamanho, double percentil);

#endif // STATISLT_H
