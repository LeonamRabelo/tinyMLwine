# TinyML – Classificação do Dataset Wine no Raspberry Pi Pico W  
### Prática com Rede Neural Artificial (RNA) para Microcontroladores

Este projeto implementa uma **Rede Neural Artificial (RNA)**, Perceptron Multicamadas (MLP), embarcada no **Raspberry Pi Pico W**, utilizando a biblioteca **TensorFlow Lite Micro (TFLM)** para executar inferência diretamente no microcontrolador — abordagem típica de **TinyML**.

Este código faz parte de um projeto que demonstra como treinar, converter e executar um modelo inteligente real em um dispositivo de recursos extremamente limitados. Como conteúdo complementar, o modelo foi treinado usando o google colab, o link do código está disponível em: https://colab.research.google.com/drive/1SIwVkmgMKdOxS66pFDWOtO7GHSRkHHW-?usp=sharing
---

## 📌 Objetivos

- Demonstrar o fluxo completo de TinyML:  
  **Criação do modelo → Treinamento → Conversão → Deploy → Inferência embarcada**
- Normalizar dados embarcados de forma idêntica ao treinamento.
- Executar inferências usando TFLM. Biblioteca disponível em: https://github.com/raspberrypi/pico-tflmicro.git
- Construir e imprimir a **matriz de confusão** 3×3.
- Calcular a acurácia final diretamente no microcontrolador.
- Integrar código C/C++ ao TensorFlow Lite Micro via wrapper.

---

## 🧠 Visão geral

A aplicação embarcada no Pico W:

1. Carrega um modelo **MLP (rede neural multicamadas)** treinado com o dataset Wine.
2. Aplica normalização padrão (média e desvio).
3. Executa inferência amostra por amostra (178).
4. Constrói a **matriz de confusão 3×3** (real × predito).
5. Calcula a acurácia final da rede.
6. Exibe tudo via USB/serial.

---

## 📁 Organização dos arquivos

### `tiny_ml_02.c`
Aplicação principal em C.  
Responsável por:

- Inicializar o Pico W e o ambiente TFLM.  
- Normalizar cada amostra com `wine_means` e `wine_stds`.  
- Realizar inferências via `tflm_infer()`.  
- Construir a matriz de confusão.  
- Calcular a acurácia e imprimir os resultados.

---

### `tflm_wrapper.h` / `tflm_wrapper.cpp`
Wrapper em C/C++ para o TensorFlow Lite Micro. Forma uma camada de abstração que encapsula o TensorFlow Lite Micro, oferecendo funções simples para inicializar o modelo, passar entradas e pegar saídas, sem que você precise lidar diretamente com todos os detalhes internos da biblioteca.

- Configura a arena de tensores.  
- Carrega o modelo embarcado (`wine_mlp_float_tflite`).  
- Registra operações necessárias (Dense, ReLU, Softmax).  
- Expõe:
  - `tflm_init_model()`  
  - `tflm_infer(float input[4], float output[3])`

---

### `wine_mlp_float.h`
Modelo TFLite convertido para array C (`unsigned char[]`), contendo a rede neural MLP treinada previamente em Python.

---

### `iris_dataset.h`
Dataset Iris embarcado no firmware:

- `wine_features[178][13]`  
- `wine_labels[178]`

---

### `iris_normalization.h`
Estatísticas de normalização utilizadas:

- `wine_mean[13]`  
- `wine_scale[13]`

Esses valores replicam exatamente o StandardScaler do treinamento, garantindo consistência na inferência.

---

### `CMakeLists.txt`
Arquivo de build usando pico-sdk + TFLM:

- Configuração do projeto
- Inclusão do TensorFlow Lite Micro
- Compilação dos arquivos `.c` e `.cpp`
- Links com bibliotecas padrão do Pico

---

## 🔧 Como compilar o projeto

### 1. Instale o Pico SDK
Disponível em:  
https://github.com/raspberrypi/pico-sdk

---

### 2. Configure e compile
```bash
mkdir build
cd build
cmake ..
make -j4
