"""
Modelo Ensemble Estocástico
Combina previsões de múltiplos modelos com pesos aprendidos ou heurísticos.
"""

import numpy as np
from neuro_core.tensores import Tensor
from neuro_core import backend as K

class EnsembleEstocastico:
    def __init__(self, modelos, pesos=None):
        self.modelos = modelos
        self.n_modelos = len(modelos)
        
        if pesos is None:
            self.pesos = np.ones(self.n_modelos) / self.n_modelos
        else:
            self.pesos = np.array(pesos) / np.sum(pesos)

    def forward(self, x):
        previsoes = []
        
        for modelo in self.modelos:
            # Assumindo que modelo(x) retorna um Tensor
            pred = modelo(x)
            previsoes.append(pred.dados)
            
        # Stack previsões: (N_modelos, Batch, 1)
        stack = np.stack(previsoes, axis=0)
        
        # Média ponderada
        # (N, B, 1) * (N, 1, 1) -> sum axis 0 -> (B, 1)
        pesos_reshaped = self.pesos.reshape(-1, 1, 1)
        media_ponderada = np.sum(stack * pesos_reshaped, axis=0)
        
        # Incerteza (Desvio Padrão entre modelos)
        incerteza = np.std(stack, axis=0)
        
        return Tensor(media_ponderada), Tensor(incerteza)

    def ajustar_pesos(self, X_val, y_val):
        """Ajusta pesos baseado na performance no conjunto de validação."""
        erros = []
        for modelo in self.modelos:
            pred = modelo(Tensor(X_val)).dados
            mse = np.mean((pred - y_val)**2)
            erros.append(mse)
            
        erros = np.array(erros)
        # Softmax inverso dos erros (menor erro = maior peso)
        exp_inv_erros = np.exp(-erros) # Pode precisar de escala se erros forem grandes
        self.pesos = exp_inv_erros / np.sum(exp_inv_erros)
        
        print(f"Novos pesos do ensemble: {self.pesos}")
