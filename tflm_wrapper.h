#ifndef TFLM_WRAPPER_H_
#define TFLM_WRAPPER_H_

#ifdef __cplusplus
extern "C" {
#endif

// Inicializa o modelo TensorFlow Lite Micro
// (aloca arena, tensores, resolve operadores etc.)
// Retorna 0 em sucesso, <0 em erro.
int tflm_init_model(void);

// Executa uma inferência no modelo Wine
// in_features : 13 entradas do dataset Wine (já normalizadas)
// out_scores  : 3 saídas (scores/probabilidades para cada classe)
// Retorna 0 em sucesso, <0 em erro.
int tflm_infer(const float in_features[13], float out_scores[3]);

#ifdef __cplusplus
}
#endif

#endif  // TFLM_WRAPPER_H_
