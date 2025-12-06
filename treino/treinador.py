"""
Treinador Customizado
Gerencia o loop de treinamento, validação e logs.
"""

import numpy as np
import time
from neuro_core.tensores import Tensor
from .metricas import Metricas

class Treinador:
    def __init__(self, modelo, otimizador, criterio, metricas_cls=Metricas):
        self.modelo = modelo
        self.otimizador = otimizador
        self.criterio = criterio
        self.metricas_cls = metricas_cls
        self.historico = {'loss_treino': [], 'loss_val': []}

    def treinar(self, X_treino, y_treino, X_val, y_val, epocas=10, batch_size=32, verbose=True):
        """
        Executa o loop de treinamento.
        """
        n_amostras = len(X_treino)
        n_batches = n_amostras // batch_size
        
        print(f"Iniciando treinamento: {epocas} épocas, {n_amostras} amostras.")
        
        for epoca in range(epocas):
            inicio = time.time()
            perda_acumulada = 0
            
            # Embaralhar dados
            indices = np.random.permutation(n_amostras)
            X_shuffled = X_treino[indices]
            y_shuffled = y_treino[indices]
            
            # Modo Treino (Dropout ativo)
            # Precisamos percorrer o modelo e setar modo_treino=True se houver dropout
            # Simplificação: assumindo que modelo tem método ou acessamos camadas
            
            for i in range(n_batches):
                inicio_b = i * batch_size
                fim_b = inicio_b + batch_size
                
                X_batch = Tensor(X_shuffled[inicio_b:fim_b])
                y_batch = Tensor(y_shuffled[inicio_b:fim_b])
                
                # 1. Forward
                pred = self.modelo(X_batch)
                
                # 2. Loss
                loss = self.criterio(pred, y_batch)
                
                # 3. Zero Grad
                self.otimizador.zero_grad()
                
                # 4. Backward
                loss.backward()
                
                # 5. Step
                self.otimizador.step()
                
                perda_acumulada += loss.dados
                
                if verbose and i % 10 == 0:
                    print(f"\rÉpoca {epoca+1}/{epocas} [{i}/{n_batches}] Loss: {loss.dados:.6f}", end="")
            
            loss_media = perda_acumulada / n_batches
            self.historico['loss_treino'].append(loss_media)
            
            # Validação
            loss_val, metricas_val = self.avaliar(X_val, y_val)
            self.historico['loss_val'].append(loss_val)
            
            tempo = time.time() - inicio
            
            if verbose:
                print(f"\rÉpoca {epoca+1}/{epocas} - {tempo:.2f}s - "
                      f"Loss Treino: {loss_media:.6f} - "
                      f"Loss Val: {loss_val:.6f} - "
                      f"RMSE Val: {metricas_val['RMSE']:.6f}")

        return self.historico

    def avaliar(self, X, y):
        """Avalia o modelo sem calcular gradientes."""
        # Modo Avaliação (Desativar Dropout se possível)
        # Simplificação: rodar forward normal
        
        X_tensor = Tensor(X)
        y_tensor = Tensor(y)
        
        pred = self.modelo(X_tensor)
        loss = self.criterio(pred, y_tensor)
        
        metricas = self.metricas_cls.calcular(y, pred.dados)
        
        return loss.dados, metricas
