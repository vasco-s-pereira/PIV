# Parte I — testes para o relatório

Corrida fixa de `part1_without_tennis/test_report.py` (código simplificado, seed 42).
Nada falhou (`issues.json` vazio).

- Pasta: `runs/part1/report/run_20261215_231556_152439`
- Sintético: 640×480, 80 frames, limiar de aceitação 3 px, OpenCV com 1 thread
- Repetições de tempo e escalabilidade: 3 (mediana)
- Gráficos: `plots/` nessa pasta. Tabelas: os CSV na raiz da corrida

Reproduzir, a partir de `part1_without_tennis/`:

```bash
python test_report.py --all --output ../runs/part1/report \
  --real rally_01 ../datasets/rally_01 ../ref/rally_01 \
  --real rally_02 ../datasets/rally_02 ../ref/rally_02 \
  --real rally_03 ../datasets/rally_03 ../ref/rally_03 \
  --real rally_04 ../datasets/rally_04 ../ref/rally_04
```

O erro é o RMSE, em píxeis, de uma grelha na zona visível em comum, contra a homografia verdadeira. Um frame conta como correcto se esse RMSE é ≤ 3 px. Frames sem homografia válida não entram na média do erro, mas entram na taxa de sucesso.

## Estratégias

Na mesma sequência com translação grande, rotação, escala e perspectiva:

| Estratégia | Frames correctos | RMSE mediano (px) | RMSE máximo (px) | Inliers (mediana) |
| :--- | ---: | ---: | ---: | ---: |
| Directa | 85% (12/80 rejeitados) | 0.11 | 0.21 | 149 |
| Sequencial | 100% | 0.59 | 1.19 | 416 |
| Híbrida | 100% | 0.11 | 0.24 | 168 |

A directa não deriva, mas perde o campo quando a câmara se afasta da referência (15% de rejeições, zero aceitações erradas). A sequencial não falha nenhum frame e acumula erro (p95 = 1.05 px). A híbrida fica com o erro da directa e a cobertura da sequencial: 100% dos frames abaixo de 1 px.

Figura: `plots/strategy_error.png`.

## Movimento de referência (híbrida)

80/80 frames válidos. RMSE médio 0.11 px, mediano 0.11 px, p95 0.20 px, máximo 0.24 px. Figura: `plots/accuracy.png`.

## Robustez

Seis frames perturbados depois do frame de referência. 100% correctos em todos os níveis, excepto sobreposição de 25% e 10%, em que a estimativa é recusada (o suporte espacial mínimo não chega). Não houve aceitações erradas.

| Perturbação | Nível mais difícil ainda aceite | RMSE mediano (px) |
| :--- | :--- | ---: |
| Ruído gaussiano σ | 40 níveis de cinzento | 0.18 |
| Desfoque (kernel) | 31 px | 1.33 |
| Brilho | ×0.4 e ×1.6 | 0.07 e 0.22 |
| Oclusão central | 75% da largura | 0.26 |
| Rotação | 45° | 0.31 |
| Escala | ×0.5 e ×2 | 0.38 e 0.21 |
| Sobreposição | 50% ainda aceite; 25% e 10% recusados | 0.001 a 50% |

Figuras: `plots/robust_*_median_frame_rmse_px.png`.

## Cortes e frames sem correspondências

Sequência com um bloco de 26 frames de outra cena no meio:

- os 26 frames foram todos recusados (0 aceitações falsas);
- o primeiro frame depois do corte já está correcto (atraso de recuperação 0);
- RMSE mediano nos frames com campo: 0.09 px.

Dois frames cinzentos no meio de uma sequência curta foram recusados, e os outros quatro ficaram correctos (RMSE mediano 0.05 px).

Figura: `plots/cuts_acceptance.png`.

## Ablação (mesma sequência, estratégia directa salvo a última linha)

| Configuração | Frames correctos | RMSE mediano (px) |
| :--- | ---: | ---: |
| DLT + RANSAC, sem o resto | 100% | 0.114 |
| + normalização de Hartley | 100% | 0.113 |
| + RootSIFT | 100% | 0.109 |
| + teste mútuo | 100% | 0.108 |
| + refinamento LM | 100% | 0.108 |
| + validação geométrica | 85% | 0.108 |
| Híbrida, com tudo | 100% | 0.110 |

Nesta sequência sintética o ganho de cada peça é pequeno porque a textura é forte. A validação geométrica é o que rejeita as 15% de directas quando a câmara se afasta; a híbrida recupera esses frames sem subir o erro. Figura: `plots/ablation.png`.

## Sensibilidade (híbrida, 80 frames)

Os três parâmetros por omissão (ratio 0.8, limiar 3.5 px, 2000 iterações) estão no patamar em que a taxa de frames correctos já é 100%. Mudar o ratio de 0.6 a 0.9, o limiar de 1 a 8 px, ou as iterações de 100 a 2000 não tira nenhum frame dos 3 px. O RMSE mediano sobe pouco com um ratio ou um limiar mais folgados (0.093 px no limiar 1 px, 0.120 px no ratio 0.9). Figuras: `plots/sensitivity_*.png`.

## Tempo e escalabilidade

Mediana de 3 repetições, 640×480, extracção SIFT incluída, OpenCV a 1 thread. O tempo cresce de forma linear com o número de frames (~57 ms/frame de ponta a ponta).

| Estratégia | Tracking (ms/frame) | Ponta a ponta (ms/frame) | fps |
| :--- | ---: | ---: | ---: |
| Directa | 16.0 | 57.4 | 17.4 |
| Sequencial | 17.7 | 58.7 | 17.0 |
| Híbrida | 17.4 | 58.4 | 17.1 |

Na híbrida perfilada, por frame: SIFT 41.1 ms, correspondências 5.3 ms, refinamento LM 4.7 ms, DLT 3.2 ms, RANSAC 2.8 ms. O SIFT é a maior parte do tempo.

| Frames (640×480) | Tempo total mediano (s) |
| ---: | ---: |
| 50 | 3.08 |
| 100 | 6.16 |
| 250 | 15.4 |
| 500 | 28.7 |
| 1000 | 56.8 |

| Resolução (30 frames) | Tempo total mediano (s) |
| :--- | ---: |
| 320×240 | 0.59 |
| 640×480 | 1.70 |
| 960×720 | 4.62 |
| 1280×960 | 10.7 |

Figuras: `plots/scalability_frames.png`, `plots/scalability_pixels.png`, `runs/motion/profile_hybrid/profile.png`.

## Rallies reais (template do frame de referência)

Sem marcas manuais, por isso esta corrida não tem RMSE em píxeis nestes clips. O que fica fixo é a taxa de frames com homografia aceite e os inliers. Gráficos de inliers: `plots/real_rally_0*_inliers.png`.

| Rally | Frames | Aceites | Directa | Sequencial | Sem alinhamento | Inliers (mediana) | Tempo total (s) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| rally_01 | 127 | 90.6% | 115 | 0 | 12 | 794 | 34.9 |
| rally_02 | 162 | 98.1% | 159 | 0 | 3 | 857 | 52.8 |
| rally_03 | 124 | 60.5% | 43 | 32 | 49 | 529 | 35.9 |
| rally_04 | 220 | 81.4% | 165 | 14 | 41 | 727 | 62.7 |

Os frames sem alinhamento são cortes, grandes planos ou planos em que o campo saiu de vista: a pipeline recusa em vez de escrever uma homografia. O rally_03 é o que mais depende da sequencial e o que mais recusa.
