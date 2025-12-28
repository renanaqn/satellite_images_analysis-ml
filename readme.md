# 🛰️ Classificação de Solo via Satélite
> **Sistema de Visão Computacional para CubeSats capaz de classificar automaticamente o uso do solo (Floresta, Urbano, Água) usando Redes Neurais Convolucionais (CNNs).**

---

## Contexto

Satélites de observação da Terra geram terabytes de imagens diariamente. Em missões de baixo custo (como CubeSats universitários), a largura de banda de rádio para enviar essas fotos para a Terra é extremamente limitada e cara.

Então por que gastar bateria e dados transmitindo fotos de oceano aberto ou nuvens, se a missão é monitorar desmatamento ou expansão urbana?

Esse projeto entra nisso por ser um algoritmo leve de Deep Learning projetado para rodar a bordo do satélite. Ele processa a imagem *antes* do envio, classifica o conteúdo e decide: *"Isso é uma floresta? Se sim, envie. Se for mar, descarte."*

---

## Arquitetura da IA

O modelo utiliza uma **Rede Neural Convolucional (CNN)** treinada no dataset **EuroSAT** (Sentinel-2). A arquitetura foi otimizada para evitar *overfitting* em datasets limitados.

### Pipeline de Processamento
Utilizamos um pipeline moderno no TensorFlow (`tf.data`) para máxima performance:

```mermaid
graph LR
    A["Input Image<br>64x64 RGB"] --> B{"Data Augmentation<br>(Treino Apenas)"}
    B -->|Rotação/Zoom/Flip| C["Feature Extraction<br>(Conv2D + MaxPool)"]
    C --> D["Classificação<br>(Dense + Dropout)"]
    D --> E["Output<br>Probabilidade"]
    
    %% Cores Ajustadas para Leitura
    style A fill:#f0f0f0,stroke:#333,stroke-width:2px,color:black
    style B fill:#ffbb33,stroke:#e65100,stroke-width:2px,color:black
    style C fill:#4db8ff,stroke:#005580,stroke-width:2px,color:black
    style D fill:#99ff99,stroke:#008000,stroke-width:2px,color:black
    style E fill:#f0f0f0,stroke:#333,stroke-width:2px,color:black
```

<div align="center">
  <p><i>Fig 1: Arquitetura da CNN implementada.</i></p>
</div>

### Estratégia Anti-Overfitting (Data Augmentation)
Inicialmente, o modelo sofria de overfitting (decorava as imagens de treino). Para corrigir isso, foi implementado uma camada de Data Augmentation dentro da rede neural, que aplica transformações aleatórias a cada época:

- `RandomFlip`: Espelhamento horizontal/vertical.
- `RandomRotation`: Rotação de até 20%.
- `RandomZoom`: Aproximação/Afastamento de 20%.

Isso força a IA a realmente aprender conceitos visuais, como textura de árvores, em vez de memorizar pixels específicos.


## Resultados e Análise
O modelo foi validado utilizando métricas rigorosas de generalização.

**Métricas de Performance**
- Acurácia de Validação: ~86% (consistente em dados nunca vistos).
- Robustez: Graças ao Data Augmentation, a diferença entre o erro de Treino e Validação (Gap) caiu drasticamente, provando a estabilidade do modelo.

<div align="center"> 
    <img src="assets/acc_loss.png" width="600px" /> 
    <p><i>Fig 2: Gráfico de Acurácia e Perda.</i></p> 
</div>

**Matriz de Confusão:**
- Teve uma distinção muito boa entre Forest (Floresta) e SeaLake (Água).
- Teve uma confusão ocasional entre Highway (Estrada) e River (Rio), explicável pela similaridade geométrica (ambos são linhas sinuosas vistas de cima).

<div align="center"> 
    <img src="assets/confusion_matrix.png" width="600px" /> 
    <p><i>Fig 3: Matriz de Confusão do modelo final. A diagonal escura indica alta precisão.</i></p> 
</div>


## Tecnologias Utilizadas
- Linguagem: Python 3.13.7
- Deep Learning: TensorFlow 2 & Keras
- Processamento de Imagem: NumPy, Matplotlib
- Dataset: EuroSAT (Sentinel-2 Satellite Data)