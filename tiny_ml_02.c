#include <stdio.h>
#include "pico/stdlib.h"

#include "tflm_wrapper.h"
#include "wine_dataset.h"          // wine_features[178][13], wine_labels[178]
#include "wine_normalization.h"    // wine_mean[13], wine_scale[13]

#define NUM_SAMPLES   178
#define NUM_FEATURES  13
#define NUM_CLASSES   3

// Matriz de confusão 3x3: real x predito
static int conf_matrix[NUM_CLASSES][NUM_CLASSES];

/*
 * Função normalize_input
 * Aplica StandardScaler:
 *     x_norm = (x - mean) / std
 * Deve ser IDÊNTICA à usada no treino em Python
 */
void normalize_input(const float in[NUM_FEATURES],
                     float out[NUM_FEATURES]) {
    for (int i = 0; i < NUM_FEATURES; i++) {
        out[i] = (in[i] - wine_mean[i]) / wine_scale[i];
    }
}

/*
 * Retorna o índice do maior valor (argmax)
 */
int argmax(const float v[NUM_CLASSES]) {
    int idx = 0;
    float max = v[0];
    for (int i = 1; i < NUM_CLASSES; i++) {
        if (v[i] > max) {
            max = v[i];
            idx = i;
        }
    }
    return idx;
}

int main() {
    // Inicializa stdio via USB
    stdio_init_all();
    sleep_ms(10000);    //tempo maior para abrir o serial monitor

    printf("\n=== TinyML Wine - Matriz de Confusao ===\n");

    // Inicializa TensorFlow Lite Micro
    if (tflm_init_model() != 0) {
        printf("Erro ao inicializar o modelo TFLM.\n");
        return 1;
    }

    printf("Modelo inicializado com sucesso!\n");
    printf("Iniciando inferencia nas %d amostras do dataset Wine...\n",
           NUM_SAMPLES);

    // Zera matriz de confusão
    for (int i = 0; i < NUM_CLASSES; i++)
        for (int j = 0; j < NUM_CLASSES; j++)
            conf_matrix[i][j] = 0;

    int correct = 0;

    /*
     * Loop principal de inferência
     */
    for (int i = 0; i < NUM_SAMPLES; i++) {

        float features_norm[NUM_FEATURES];
        float scores[NUM_CLASSES];

        // Normaliza entrada
        normalize_input(wine_features[i], features_norm);

        // Inferência
        tflm_infer(features_norm, scores);

        // Predição
        int pred = argmax(scores);
        int real = wine_labels[i];

        if (pred == real)
            correct++;

        conf_matrix[real][pred]++;

        // Log das 10 primeiras
        if (i < 10) {
            printf("Amostra %3d | Real: %d | Pred: %d | "
                   "[%.3f %.3f %.3f]\n",
                   i, real, pred,
                   scores[0], scores[1], scores[2]);
        }
    }

    // Exibe matriz de confusão
    printf("\nMatriz de Confusao (real x predito)\n");
    printf("          Pred0   Pred1   Pred2\n");
    for (int r = 0; r < NUM_CLASSES; r++) {
        printf("Real %d", r);
        for (int c = 0; c < NUM_CLASSES; c++) {
            printf("   %8d", conf_matrix[r][c]);
        }
        printf("\n");
    }

    // Acurácia
    float accuracy = (float)correct / NUM_SAMPLES;
    printf("\nAcuracia final: %.4f (%d / %d)\n",
           accuracy, correct, NUM_SAMPLES);

    printf("\nFim da inferencia. Loop infinito.\n");

    while (1)
        tight_loop_contents();
}