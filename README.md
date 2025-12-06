# Deep Oil - Previsor de Preço do Petróleo Avançado

**Autor:** Luiz Tiago Wilcke
**Versão:** 1.0.0

## Descrição
Este sistema é uma implementação avançada de Deep Learning para previsão de preços de petróleo (Brent), utilizando uma arquitetura híbrida de **Transformers** e **LSTMs**. O projeto foi construído do zero, incluindo uma biblioteca de redes neurais customizada (`neuro_core`) que implementa diferenciação automática (Autograd) e operações matriciais de alta precisão (64-bit).

## Características Principais
- **Biblioteca Neural Customizada (`neuro_core`)**: Implementação própria de Tensores, Autograd, Camadas Densas, Recorrentes (LSTM), Atenção (Multi-Head Attention) e Otimizadores.
- **Arquitetura Híbrida**: Combina o poder de extração de contexto global dos Transformers com a modelagem sequencial das LSTMs.
- **Engenharia de Features Avançada**: Utiliza indicadores técnicos (RSI, MACD, Bollinger Bands) e simulação de dados macroeconômicos.
- **Alta Precisão**: Cálculos e relatórios com 10 dígitos de precisão decimal.
- **Visualização Profissional**: Gráficos de alta resolução para análise de previsões, perda e resíduos.

## Estrutura do Projeto
- `neuro_core/`: Biblioteca de Deep Learning (Backend, Tensores, Camadas, Otimizadores).
- `dados/`: Carregamento e processamento de dados (Yahoo Finance, Indicadores).
- `modelos/`: Definição das arquiteturas de redes neurais.
- `treino/`: Loops de treinamento e métricas.
- `visualizacao/`: Geração de gráficos e relatórios.
- `main.py`: Script principal de orquestração.

## Como Executar
1. Instale as dependências:
   ```bash
   pip install numpy pandas matplotlib seaborn scikit-learn yfinance
   ```
2. Execute o script principal:
   ```bash
   python main.py
   ```
3. Os resultados serão gerados na pasta `resultados/`.

## Requisitos
- Python 3.8+
- Numpy
- Pandas
- Matplotlib
- Seaborn
- Yfinance
- Scikit-learn

---
*Desenvolvido por Luiz Tiago Wilcke - 2025*
