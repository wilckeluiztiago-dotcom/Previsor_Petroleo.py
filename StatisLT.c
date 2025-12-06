/*
 * StatisLT - Biblioteca de Estatística de Alta Performance
 * Autor: Luiz Tiago Wilcke
 * Data: 2025
 * 
 * Implementação de funções estatísticas avançadas
 */

#include "StatisLT.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>

#define PI 3.14159265358979323846
#define EPSILON 1e-10

// ============================================================================
// FUNÇÕES AUXILIARES INTERNAS
// ============================================================================

static int comparar_doubles(const void* a, const void* b) {
    double diff = (*(double*)a - *(double*)b);
    return (diff > 0) - (diff < 0);
}

static double calcular_soma(const double* dados, int tamanho) {
    double soma = 0.0;
    for (int i = 0; i < tamanho; i++) {
        soma += dados[i];
    }
    return soma;
}

static double calcular_soma_quadrados(const double* dados, int tamanho, double media) {
    double soma = 0.0;
    for (int i = 0; i < tamanho; i++) {
        double diff = dados[i] - media;
        soma += diff * diff;
    }
    return soma;
}

// Distribuição t de Student (aproximação)
static double t_distribution_cdf(double t, int df) {
    double x = df / (df + t * t);
    double a = 0.5 * df;
    double b = 0.5;
    // Aproximação simples da distribuição beta incompleta
    return 1.0 - 0.5 * pow(x, a);
}

// ============================================================================
// ESTATÍSTICA DESCRITIVA
// ============================================================================

double SLT_Media(const double* dados, int tamanho) {
    if (tamanho <= 0) return 0.0;
    return calcular_soma(dados, tamanho) / tamanho;
}

double SLT_Mediana(double* dados, int tamanho) {
    if (tamanho <= 0) return 0.0;
    
    double* copia = (double*)malloc(tamanho * sizeof(double));
    memcpy(copia, dados, tamanho * sizeof(double));
    qsort(copia, tamanho, sizeof(double), comparar_doubles);
    
    double mediana;
    if (tamanho % 2 == 0) {
        mediana = (copia[tamanho/2 - 1] + copia[tamanho/2]) / 2.0;
    } else {
        mediana = copia[tamanho/2];
    }
    
    free(copia);
    return mediana;
}

double SLT_Variancia(const double* dados, int tamanho) {
    if (tamanho <= 1) return 0.0;
    
    double media = SLT_Media(dados, tamanho);
    double soma_quad = calcular_soma_quadrados(dados, tamanho, media);
    return soma_quad / (tamanho - 1);
}

double SLT_DesvioPadrao(const double* dados, int tamanho) {
    return sqrt(SLT_Variancia(dados, tamanho));
}

double SLT_Assimetria(const double* dados, int tamanho) {
    if (tamanho <= 2) return 0.0;
    
    double media = SLT_Media(dados, tamanho);
    double desvio = SLT_DesvioPadrao(dados, tamanho);
    
    if (desvio < EPSILON) return 0.0;
    
    double soma = 0.0;
    for (int i = 0; i < tamanho; i++) {
        double z = (dados[i] - media) / desvio;
        soma += z * z * z;
    }
    
    return (soma / tamanho);
}

double SLT_Curtose(const double* dados, int tamanho) {
    if (tamanho <= 3) return 0.0;
    
    double media = SLT_Media(dados, tamanho);
    double desvio = SLT_DesvioPadrao(dados, tamanho);
    
    if (desvio < EPSILON) return 0.0;
    
    double soma = 0.0;
    for (int i = 0; i < tamanho; i++) {
        double z = (dados[i] - media) / desvio;
        soma += z * z * z * z;
    }
    
    return (soma / tamanho) - 3.0; // Excesso de curtose
}

double SLT_Percentil(const double* dados, int tamanho, double percentil) {
    if (tamanho <= 0 || percentil < 0 || percentil > 100) return 0.0;
    
    double* copia = (double*)malloc(tamanho * sizeof(double));
    memcpy(copia, dados, tamanho * sizeof(double));
    qsort(copia, tamanho, sizeof(double), comparar_doubles);
    
    double posicao = (percentil / 100.0) * (tamanho - 1);
    int indice = (int)posicao;
    double fracao = posicao - indice;
    
    double resultado;
    if (indice >= tamanho - 1) {
        resultado = copia[tamanho - 1];
    } else {
        resultado = copia[indice] + fracao * (copia[indice + 1] - copia[indice]);
    }
    
    free(copia);
    return resultado;
}

SLT_EstatisticasDescritivas SLT_CalcularEstatisticas(const double* dados, int tamanho) {
    SLT_EstatisticasDescritivas stats;
    
    if (tamanho <= 0) {
        memset(&stats, 0, sizeof(SLT_EstatisticasDescritivas));
        return stats;
    }
    
    stats.media = SLT_Media(dados, tamanho);
    
    double* copia = (double*)malloc(tamanho * sizeof(double));
    memcpy(copia, dados, tamanho * sizeof(double));
    stats.mediana = SLT_Mediana(copia, tamanho);
    free(copia);
    
    stats.variancia = SLT_Variancia(dados, tamanho);
    stats.desvio_padrao = sqrt(stats.variancia);
    stats.assimetria = SLT_Assimetria(dados, tamanho);
    stats.curtose = SLT_Curtose(dados, tamanho);
    
    stats.minimo = dados[0];
    stats.maximo = dados[0];
    for (int i = 1; i < tamanho; i++) {
        if (dados[i] < stats.minimo) stats.minimo = dados[i];
        if (dados[i] > stats.maximo) stats.maximo = dados[i];
    }
    
    stats.quartil_1 = SLT_Percentil(dados, tamanho, 25.0);
    stats.quartil_3 = SLT_Percentil(dados, tamanho, 75.0);
    
    return stats;
}

// ============================================================================
// REGRESSÃO
// ============================================================================

double SLT_RegressaoLinear(const double* x, const double* y, int tamanho, 
                           double* a, double* b) {
    if (tamanho <= 1) {
        *a = *b = 0.0;
        return 0.0;
    }
    
    double soma_x = 0.0, soma_y = 0.0, soma_xy = 0.0, soma_xx = 0.0;
    
    for (int i = 0; i < tamanho; i++) {
        soma_x += x[i];
        soma_y += y[i];
        soma_xy += x[i] * y[i];
        soma_xx += x[i] * x[i];
    }
    
    double media_x = soma_x / tamanho;
    double media_y = soma_y / tamanho;
    
    double numerador = soma_xy - tamanho * media_x * media_y;
    double denominador = soma_xx - tamanho * media_x * media_x;
    
    if (fabs(denominador) < EPSILON) {
        *a = media_y;
        *b = 0.0;
        return 0.0;
    }
    
    *b = numerador / denominador;
    *a = media_y - (*b) * media_x;
    
    // Calcular R²
    double ss_tot = 0.0, ss_res = 0.0;
    for (int i = 0; i < tamanho; i++) {
        double y_pred = (*a) + (*b) * x[i];
        ss_res += (y[i] - y_pred) * (y[i] - y_pred);
        ss_tot += (y[i] - media_y) * (y[i] - media_y);
    }
    
    double r_quadrado = (ss_tot > EPSILON) ? (1.0 - ss_res / ss_tot) : 0.0;
    return r_quadrado;
}

SLT_ModeloRegressao SLT_RegressaoPolinomial(const double* x, const double* y, 
                                             int tamanho, int grau) {
    SLT_ModeloRegressao modelo;
    modelo.grau = grau;
    modelo.coeficientes = (double*)calloc(grau + 1, sizeof(double));
    
    if (tamanho <= grau) {
        modelo.r_quadrado = 0.0;
        modelo.erro_padrao = 0.0;
        return modelo;
    }
    
    // Matriz de Vandermonde e resolução via mínimos quadrados (simplificado)
    // Para grau <= 3, usar fórmulas diretas
    
    if (grau == 1) {
        double a, b;
        modelo.r_quadrado = SLT_RegressaoLinear(x, y, tamanho, &a, &b);
        modelo.coeficientes[0] = a;
        modelo.coeficientes[1] = b;
    } else if (grau == 2) {
        // Regressão quadrática usando sistema normal
        double s[6] = {0}; // somas para x^0 a x^4
        double sy[3] = {0}; // somas para y, xy, x²y
        
        for (int i = 0; i < tamanho; i++) {
            double xi = 1.0;
            for (int j = 0; j < 5; j++) {
                s[j] += xi;
                xi *= x[i];
            }
            sy[0] += y[i];
            sy[1] += x[i] * y[i];
            sy[2] += x[i] * x[i] * y[i];
        }
        
        // Resolver sistema 3x3 (Cramer simplificado)
        double det = s[0] * (s[2] * s[4] - s[3] * s[3]) -
                     s[1] * (s[1] * s[4] - s[3] * s[2]) +
                     s[2] * (s[1] * s[3] - s[2] * s[2]);
        
        if (fabs(det) > EPSILON) {
            modelo.coeficientes[0] = (sy[0] * (s[2] * s[4] - s[3] * s[3]) -
                                      s[1] * (sy[1] * s[4] - sy[2] * s[3]) +
                                      s[2] * (sy[1] * s[3] - sy[2] * s[2])) / det;
            modelo.coeficientes[1] = (s[0] * (sy[1] * s[4] - sy[2] * s[3]) -
                                      sy[0] * (s[1] * s[4] - s[3] * s[2]) +
                                      s[2] * (s[1] * sy[2] - s[2] * sy[1])) / det;
            modelo.coeficientes[2] = (s[0] * (s[2] * sy[2] - s[3] * sy[1]) -
                                      s[1] * (s[1] * sy[2] - s[3] * sy[0]) +
                                      sy[0] * (s[1] * s[3] - s[2] * s[2])) / det;
        }
        
        // Calcular R²
        double media_y = SLT_Media(y, tamanho);
        double ss_tot = 0.0, ss_res = 0.0;
        for (int i = 0; i < tamanho; i++) {
            double y_pred = modelo.coeficientes[0] + 
                           modelo.coeficientes[1] * x[i] + 
                           modelo.coeficientes[2] * x[i] * x[i];
            ss_res += (y[i] - y_pred) * (y[i] - y_pred);
            ss_tot += (y[i] - media_y) * (y[i] - media_y);
        }
        modelo.r_quadrado = (ss_tot > EPSILON) ? (1.0 - ss_res / ss_tot) : 0.0;
        modelo.erro_padrao = sqrt(ss_res / (tamanho - grau - 1));
    }
    
    return modelo;
}

void SLT_LiberarModeloRegressao(SLT_ModeloRegressao* modelo) {
    if (modelo->coeficientes) {
        free(modelo->coeficientes);
        modelo->coeficientes = NULL;
    }
}

// ============================================================================
// MÉDIAS MÓVEIS E SUAVIZAÇÃO
// ============================================================================

void SLT_MediaMovelSimples(const double* dados, int tamanho, int janela, 
                           double* resultado) {
    if (janela <= 0 || janela > tamanho) return;
    
    for (int i = 0; i < tamanho; i++) {
        if (i < janela - 1) {
            resultado[i] = dados[i]; // Valores iniciais
        } else {
            double soma = 0.0;
            for (int j = 0; j < janela; j++) {
                soma += dados[i - j];
            }
            resultado[i] = soma / janela;
        }
    }
}

void SLT_MediaMovelExponencial(const double* dados, int tamanho, double alfa, 
                               double* resultado) {
    if (tamanho <= 0 || alfa <= 0 || alfa > 1) return;
    
    resultado[0] = dados[0];
    for (int i = 1; i < tamanho; i++) {
        resultado[i] = alfa * dados[i] + (1 - alfa) * resultado[i-1];
    }
}

void SLT_SuavizacaoDupla(const double* dados, int tamanho, 
                         double alfa, double beta, double* resultado) {
    if (tamanho <= 1) return;
    
    double nivel = dados[0];
    double tendencia = dados[1] - dados[0];
    
    resultado[0] = dados[0];
    
    for (int i = 1; i < tamanho; i++) {
        double nivel_anterior = nivel;
        nivel = alfa * dados[i] + (1 - alfa) * (nivel + tendencia);
        tendencia = beta * (nivel - nivel_anterior) + (1 - beta) * tendencia;
        resultado[i] = nivel + tendencia;
    }
}

void SLT_SuavizacaoTripla(const double* dados, int tamanho, 
                          double alfa, double beta, double gama, 
                          int sazonalidade, double* resultado) {
    if (tamanho <= sazonalidade) {
        memcpy(resultado, dados, tamanho * sizeof(double));
        return;
    }
    
    // Holt-Winters multiplicativo simplificado
    double* sazonais = (double*)calloc(sazonalidade, sizeof(double));
    
    // Inicializar componentes sazonais
    for (int i = 0; i < sazonalidade; i++) {
        sazonais[i] = dados[i] / SLT_Media(dados, sazonalidade);
    }
    
    double nivel = SLT_Media(dados, sazonalidade);
    double tendencia = 0.0;
    
    for (int i = 0; i < tamanho; i++) {
        int s_idx = i % sazonalidade;
        
        if (i == 0) {
            resultado[i] = dados[i];
        } else {
            double nivel_anterior = nivel;
            double valor_dessaz = dados[i] / sazonais[s_idx];
            
            nivel = alfa * valor_dessaz + (1 - alfa) * (nivel + tendencia);
            tendencia = beta * (nivel - nivel_anterior) + (1 - beta) * tendencia;
            sazonais[s_idx] = gama * (dados[i] / nivel) + (1 - gama) * sazonais[s_idx];
            
            resultado[i] = (nivel + tendencia) * sazonais[s_idx];
        }
    }
    
    free(sazonais);
}

// ============================================================================
// ANÁLISE DE SÉRIES TEMPORAIS
// ============================================================================

SLT_Autocorrelacao SLT_CalcularAutocorrelacao(const double* dados, int tamanho, 
                                               int max_lags) {
    SLT_Autocorrelacao acf;
    acf.lags = max_lags;
    acf.autocorrelacao = (double*)malloc(max_lags * sizeof(double));
    acf.autocorrelacao_parcial = (double*)malloc(max_lags * sizeof(double));
    
    double media = SLT_Media(dados, tamanho);
    double variancia = SLT_Variancia(dados, tamanho);
    
    // ACF
    for (int lag = 0; lag < max_lags; lag++) {
        double soma = 0.0;
        int n = tamanho - lag;
        
        for (int i = 0; i < n; i++) {
            soma += (dados[i] - media) * (dados[i + lag] - media);
        }
        
        acf.autocorrelacao[lag] = soma / (tamanho * variancia);
    }
    
    // PACF usando algoritmo de Durbin-Levinson
    double* phi = (double*)calloc(max_lags * max_lags, sizeof(double));
    
    acf.autocorrelacao_parcial[0] = acf.autocorrelacao[0];
    
    for (int k = 1; k < max_lags; k++) {
        double numerador = acf.autocorrelacao[k];
        double denominador = 1.0;
        
        for (int j = 0; j < k; j++) {
            numerador -= phi[(k-1) * max_lags + j] * acf.autocorrelacao[k - j - 1];
            denominador -= phi[(k-1) * max_lags + j] * acf.autocorrelacao[j];
        }
        
        acf.autocorrelacao_parcial[k] = numerador / denominador;
        phi[k * max_lags + k] = acf.autocorrelacao_parcial[k];
        
        for (int j = 0; j < k; j++) {
            phi[k * max_lags + j] = phi[(k-1) * max_lags + j] - 
                                    acf.autocorrelacao_parcial[k] * phi[(k-1) * max_lags + (k - j - 1)];
        }
    }
    
    free(phi);
    return acf;
}

void SLT_LiberarAutocorrelacao(SLT_Autocorrelacao* acf) {
    if (acf->autocorrelacao) free(acf->autocorrelacao);
    if (acf->autocorrelacao_parcial) free(acf->autocorrelacao_parcial);
    acf->autocorrelacao = NULL;
    acf->autocorrelacao_parcial = NULL;
}

double SLT_TesteADF(const double* dados, int tamanho) {
    if (tamanho < 10) return 0.0;
    
    // Teste ADF simplificado: regressão de diff(y) em y_lag1
    double* y_diff = (double*)malloc((tamanho - 1) * sizeof(double));
    double* y_lag = (double*)malloc((tamanho - 1) * sizeof(double));
    
    for (int i = 0; i < tamanho - 1; i++) {
        y_diff[i] = dados[i+1] - dados[i];
        y_lag[i] = dados[i];
    }
    
    double a, b;
    SLT_RegressaoLinear(y_lag, y_diff, tamanho - 1, &a, &b);
    
    // Estatística t para beta
    double se_beta = 0.0;
    double media_y_lag = SLT_Media(y_lag, tamanho - 1);
    
    double ss_x = 0.0, ss_res = 0.0;
    for (int i = 0; i < tamanho - 1; i++) {
        double residuo = y_diff[i] - (a + b * y_lag[i]);
        ss_res += residuo * residuo;
        ss_x += (y_lag[i] - media_y_lag) * (y_lag[i] - media_y_lag);
    }
    
    double mse = ss_res / (tamanho - 3);
    se_beta = sqrt(mse / ss_x);
    
    double t_stat = b / (se_beta + EPSILON);
    
    free(y_diff);
    free(y_lag);
    
    return t_stat; // Valores < -2.86 indicam estacionariedade a 5%
}

void SLT_Diferenciar(const double* dados, int tamanho, int ordem, 
                     double* resultado) {
    if (ordem == 0) {
        memcpy(resultado, dados, tamanho * sizeof(double));
        return;
    }
    
    double* temp1 = (double*)malloc(tamanho * sizeof(double));
    double* temp2 = (double*)malloc(tamanho * sizeof(double));
    
    memcpy(temp1, dados, tamanho * sizeof(double));
    int tam_atual = tamanho;
    
    for (int d = 0; d < ordem; d++) {
        for (int i = 0; i < tam_atual - 1; i++) {
            temp2[i] = temp1[i+1] - temp1[i];
        }
        tam_atual--;
        memcpy(temp1, temp2, tam_atual * sizeof(double));
    }
    
    memcpy(resultado, temp1, tam_atual * sizeof(double));
    
    free(temp1);
    free(temp2);
}

// ============================================================================
// MODELO ARIMA
// ============================================================================

SLT_ModeloARIMA SLT_AjustarARIMA(const double* dados, int tamanho, 
                                  int p, int d, int q) {
    SLT_ModeloARIMA modelo;
    modelo.p = p;
    modelo.d = d;
    modelo.q = q;
    modelo.coeficientes_ar = (double*)calloc(p, sizeof(double));
    modelo.coeficientes_ma = (double*)calloc(q, sizeof(double));
    
    // Diferenciar dados
    int tam_diff = tamanho - d;
    double* dados_diff = (double*)malloc(tam_diff * sizeof(double));
    SLT_Diferenciar(dados, tamanho, d, dados_diff);
    
    // Ajustar AR(p) usando regressão
    if (p > 0 && tam_diff > p) {
        for (int lag = 1; lag <= p; lag++) {
            double soma_xy = 0.0, soma_xx = 0.0;
            for (int i = lag; i < tam_diff; i++) {
                soma_xy += dados_diff[i] * dados_diff[i - lag];
                soma_xx += dados_diff[i - lag] * dados_diff[i - lag];
            }
            modelo.coeficientes_ar[lag-1] = (soma_xx > EPSILON) ? (soma_xy / soma_xx) : 0.0;
        }
    }
    
    // Calcular AIC e BIC (simplificado)
    double log_likelihood = -tam_diff * log(SLT_Variancia(dados_diff, tam_diff));
    int k = p + q;
    modelo.aic = 2.0 * k - 2.0 * log_likelihood;
    modelo.bic = k * log(tam_diff) - 2.0 * log_likelihood;
    
    free(dados_diff);
    return modelo;
}

SLT_Previsao SLT_PreverARIMA(const SLT_ModeloARIMA* modelo, 
                             const double* dados, int tamanho, 
                             int horizonte, double confianca) {
    SLT_Previsao previsao;
    previsao.tamanho = horizonte;
    previsao.confianca = confianca;
    previsao.valores_previstos = (double*)malloc(horizonte * sizeof(double));
    previsao.intervalo_inferior = (double*)malloc(horizonte * sizeof(double));
    previsao.intervalo_superior = (double*)malloc(horizonte * sizeof(double));
    
    double variancia = SLT_Variancia(dados, tamanho);
    double z = 1.96; // Aproximação para 95% de confiança
    
    // Previsão simplificada usando últimos valores
    for (int h = 0; h < horizonte; h++) {
        double prev = 0.0;
        
        // Componente AR
        for (int i = 0; i < modelo->p && i <= h; i++) {
            int idx = tamanho - 1 - i + h;
            if (idx >= 0 && idx < tamanho) {
                prev += modelo->coeficientes_ar[i] * dados[idx];
            }
        }
        
        if (prev == 0.0) {
            prev = dados[tamanho - 1]; // Fallback para último valor
        }
        
        previsao.valores_previstos[h] = prev;
        
        double erro_padrao = sqrt(variancia * (1 + h * 0.1));
        previsao.intervalo_inferior[h] = prev - z * erro_padrao;
        previsao.intervalo_superior[h] = prev + z * erro_padrao;
    }
    
    return previsao;
}

void SLT_LiberarModeloARIMA(SLT_ModeloARIMA* modelo) {
    if (modelo->coeficientes_ar) free(modelo->coeficientes_ar);
    if (modelo->coeficientes_ma) free(modelo->coeficientes_ma);
    modelo->coeficientes_ar = NULL;
    modelo->coeficientes_ma = NULL;
}

void SLT_LiberarPrevisao(SLT_Previsao* previsao) {
    if (previsao->valores_previstos) free(previsao->valores_previstos);
    if (previsao->intervalo_inferior) free(previsao->intervalo_inferior);
    if (previsao->intervalo_superior) free(previsao->intervalo_superior);
    previsao->valores_previstos = NULL;
    previsao->intervalo_inferior = NULL;
    previsao->intervalo_superior = NULL;
}

// ============================================================================
// CORRELAÇÃO E COVARIÂNCIA
// ============================================================================

double SLT_Correlacao(const double* x, const double* y, int tamanho) {
    if (tamanho <= 1) return 0.0;
    
    double media_x = SLT_Media(x, tamanho);
    double media_y = SLT_Media(y, tamanho);
    
    double soma_xy = 0.0, soma_xx = 0.0, soma_yy = 0.0;
    
    for (int i = 0; i < tamanho; i++) {
        double dx = x[i] - media_x;
        double dy = y[i] - media_y;
        soma_xy += dx * dy;
        soma_xx += dx * dx;
        soma_yy += dy * dy;
    }
    
    double denominador = sqrt(soma_xx * soma_yy);
    return (denominador > EPSILON) ? (soma_xy / denominador) : 0.0;
}

double SLT_Covariancia(const double* x, const double* y, int tamanho) {
    if (tamanho <= 1) return 0.0;
    
    double media_x = SLT_Media(x, tamanho);
    double media_y = SLT_Media(y, tamanho);
    
    double soma = 0.0;
    for (int i = 0; i < tamanho; i++) {
        soma += (x[i] - media_x) * (y[i] - media_y);
    }
    
    return soma / (tamanho - 1);
}

void SLT_MatrizCorrelacao(const double** dados, int n_series, int tamanho, 
                          double** matriz) {
    for (int i = 0; i < n_series; i++) {
        for (int j = 0; j < n_series; j++) {
            if (i == j) {
                matriz[i][j] = 1.0;
            } else {
                matriz[i][j] = SLT_Correlacao(dados[i], dados[j], tamanho);
            }
        }
    }
}

// ============================================================================
// TESTES DE HIPÓTESE
// ============================================================================

void SLT_TesteT_UmaAmostra(const double* dados, int tamanho, 
                           double media_hipotese, 
                           double* estatistica_t, double* p_valor) {
    double media = SLT_Media(dados, tamanho);
    double desvio = SLT_DesvioPadrao(dados, tamanho);
    double erro_padrao = desvio / sqrt(tamanho);
    
    *estatistica_t = (media - media_hipotese) / (erro_padrao + EPSILON);
    
    // p-valor aproximado (bilateral)
    double t_abs = fabs(*estatistica_t);
    *p_valor = 2.0 * (1.0 - t_distribution_cdf(t_abs, tamanho - 1));
}

void SLT_TesteT_DuasAmostras(const double* amostra1, int n1, 
                             const double* amostra2, int n2,
                             double* estatistica_t, double* p_valor) {
    double media1 = SLT_Media(amostra1, n1);
    double media2 = SLT_Media(amostra2, n2);
    double var1 = SLT_Variancia(amostra1, n1);
    double var2 = SLT_Variancia(amostra2, n2);
    
    double sp = sqrt(((n1 - 1) * var1 + (n2 - 1) * var2) / (n1 + n2 - 2));
    double erro_padrao = sp * sqrt(1.0/n1 + 1.0/n2);
    
    *estatistica_t = (media1 - media2) / (erro_padrao + EPSILON);
    
    int df = n1 + n2 - 2;
    double t_abs = fabs(*estatistica_t);
    *p_valor = 2.0 * (1.0 - t_distribution_cdf(t_abs, df));
}

double SLT_TesteQuiQuadrado(const double* observados, const double* esperados, 
                            int categorias) {
    double qui_quadrado = 0.0;
    
    for (int i = 0; i < categorias; i++) {
        if (esperados[i] > EPSILON) {
            double diff = observados[i] - esperados[i];
            qui_quadrado += (diff * diff) / esperados[i];
        }
    }
    
    return qui_quadrado;
}

// ============================================================================
// FUNÇÕES DE PREVISÃO
// ============================================================================

SLT_Previsao SLT_PreverTendenciaLinear(const double* dados, int tamanho, 
                                        int horizonte, double confianca) {
    SLT_Previsao previsao;
    previsao.tamanho = horizonte;
    previsao.confianca = confianca;
    previsao.valores_previstos = (double*)malloc(horizonte * sizeof(double));
    previsao.intervalo_inferior = (double*)malloc(horizonte * sizeof(double));
    previsao.intervalo_superior = (double*)malloc(horizonte * sizeof(double));
    
    // Criar índices temporais
    double* x = (double*)malloc(tamanho * sizeof(double));
    for (int i = 0; i < tamanho; i++) {
        x[i] = (double)i;
    }
    
    double a, b;
    double r2 = SLT_RegressaoLinear(x, dados, tamanho, &a, &b);
    
    // Calcular erro padrão dos resíduos
    double soma_res2 = 0.0;
    for (int i = 0; i < tamanho; i++) {
        double pred = a + b * x[i];
        double res = dados[i] - pred;
        soma_res2 += res * res;
    }
    double erro_padrao = sqrt(soma_res2 / (tamanho - 2));
    
    double z = 1.96; // 95% confiança
    
    // Gerar previsões
    for (int h = 0; h < horizonte; h++) {
        double x_futuro = tamanho + h;
        previsao.valores_previstos[h] = a + b * x_futuro;
        
        // Intervalo de confiança aumenta com horizonte
        double erro = erro_padrao * sqrt(1.0 + 1.0/tamanho + 
                     (x_futuro - tamanho/2.0) * (x_futuro - tamanho/2.0) / 
                     (tamanho * SLT_Variancia(x, tamanho)));
        
        previsao.intervalo_inferior[h] = previsao.valores_previstos[h] - z * erro;
        previsao.intervalo_superior[h] = previsao.valores_previstos[h] + z * erro;
    }
    
    free(x);
    return previsao;
}

void SLT_CalcularErros(const double* valores_reais, 
                       const double* valores_previstos, int tamanho,
                       double* rmse, double* mae, double* mape) {
    double soma_quadrados = 0.0, soma_absolutos = 0.0, soma_percentuais = 0.0;
    
    for (int i = 0; i < tamanho; i++) {
        double erro = valores_reais[i] - valores_previstos[i];
        soma_quadrados += erro * erro;
        soma_absolutos += fabs(erro);
        
        if (fabs(valores_reais[i]) > EPSILON) {
            soma_percentuais += fabs(erro / valores_reais[i]) * 100.0;
        }
    }
    
    *rmse = sqrt(soma_quadrados / tamanho);
    *mae = soma_absolutos / tamanho;
    *mape = soma_percentuais / tamanho;
}

// ============================================================================
// FUNÇÕES UTILITÁRIAS
// ============================================================================

void SLT_Normalizar(const double* dados, int tamanho, double* resultado) {
    double media = SLT_Media(dados, tamanho);
    double desvio = SLT_DesvioPadrao(dados, tamanho);
    
    if (desvio < EPSILON) {
        memcpy(resultado, dados, tamanho * sizeof(double));
        return;
    }
    
    for (int i = 0; i < tamanho; i++) {
        resultado[i] = (dados[i] - media) / desvio;
    }
}

void SLT_Ordenar(double* dados, int tamanho) {
    qsort(dados, tamanho, sizeof(double), comparar_doubles);
}
