"""
Métricas de Alta Precisão (10 dígitos)
"""

import numpy as np

class Metricas:
    @staticmethod
    def calcular(y_true, y_pred):
        """Calcula métricas com alta precisão."""
        # Converter para float64 explicitamente (já deve ser, mas garantindo)
        y_t = np.array(y_true, dtype=np.float64)
        y_p = np.array(y_pred, dtype=np.float64)
        
        mse = np.mean((y_t - y_p) ** 2)
        rmse = np.sqrt(mse)
        mae = np.mean(np.abs(y_t - y_p))
        
        # MAPE (Mean Absolute Percentage Error)
        # Evitar divisão por zero
        mask = y_t != 0
        mape = np.mean(np.abs((y_t[mask] - y_p[mask]) / y_t[mask])) * 100
        
        # R2 Score
        ss_res = np.sum((y_t - y_p) ** 2)
        ss_tot = np.sum((y_t - np.mean(y_t)) ** 2)
        r2 = 1 - (ss_res / ss_tot)
        
        return {
            'MSE': mse,
            'RMSE': rmse,
            'MAE': mae,
            'MAPE': mape,
            'R2': r2
        }

    @staticmethod
    def formatar(valor):
        """Formata valor com 10 dígitos de precisão."""
        return f"{valor:.10f}"

    @staticmethod
    def relatorio(metricas):
        """Gera string de relatório."""
        s = "=== Relatório de Métricas (Precisão 10 Dígitos) ===\n"
        for k, v in metricas.items():
            s += f"{k:<10}: {Metricas.formatar(v)}\n"
        return s
