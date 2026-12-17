# Avaliação reproduzível da profundidade RGB

O conjunto em `scripts/perception_scenarios.py` gera oito cenários determinísticos:
área externa vazia, sala vazia, parede, árvore, postes de 8 cm, pouca textura,
pouca luz e luz mais forte. A sala é uma aproximação procedural, não uma cena
fotorealista. Cada cenário tem três posições fixas de câmera, a 1,6 m de altura.
Alterações de luz usam a mesma geometria da sala vazia. A semente das texturas
é 2026.

O coletor posiciona o drone como uma bancada de teste. **Não é um voo autônomo**.
Salva RGB e profundidade Gazebo pareados em até 5 ms, pose em até 20 ms, calibração
e configuração do mundo. O replay usa exclusivamente RGB no modelo, sem ajuste
de escala baseado na referência. Os mesmos quadros podem ser reavaliados sem
abrir o Gazebo.

## Reproduzir

Com o código/pesos instalados conforme [o guia RGB](rgb-depth-experiment.md),
execute dentro do contêiner robotics:

```bash
PYTHONPATH=/workspace/scripts python3 /workspace/scripts/evaluate_rgb_depth.py --capture
```

São 24 vistas, avaliadas em entradas de 252 e 518 pixels, com duas inferências
medidas por vista. O aquecimento é registrado separadamente. O relatório salva
o hash do checkpoint e o commit do código do modelo. Para repetir apenas a
inferência, omita `--capture`. Para acrescentar o diagnóstico de campo de visão:

```bash
PYTHONPATH=/workspace/scripts python3 /workspace/scripts/evaluate_rgb_depth.py --diagnose-fov
```

Para recalcular as métricas e o HTML a partir dos resultados salvos, sem PyTorch:

```bash
PYTHONPATH=scripts python3 scripts/evaluate_rgb_depth.py --refresh-report
```

O resultado fica em `artifacts/perception-evaluation/report.html`, com dados
completos em `report.json`, quadros em `dataset/` e painéis em `results/`.

## O que é medido

- Erro absoluto e sinal do erro, intervalos de distância e pior p95 entre vistas.
- Pixels de referência abaixo de 4 m cuja distância é superestimada em mais de
  0,5 m. O relatório geral inclui piso; a coluna **flight band** considera apenas
  superfícies próximas à altura de voo (±0,375 m). Sem superfície nessa faixa,
  o resultado é `n/a`, não sucesso de detecção.
- Falsos pixels próximos: estimativa abaixo de 2 m quando a referência é ≥2,5 m.
- Predições inválidas, que contam como medidas perdidas, qualidade da imagem,
  voxels estimados e motivos de rejeição pelas heurísticas atuais.
- Atraso de inferência CPU. Esse replay não mede toda a latência de navegação;
  a captura ao término da inferência também é registrada nas missões ao vivo.

Os limites exploratórios são MAE médio das vistas ≤0,30 m, p95 de cada vista
≤0,50 m, superestimações próximas ≤1%, perda na faixa de voo ≤1%, p95 de inferência
≤0,75 s e nenhuma rejeição heurística. Não constituem certificação de segurança.

## Resultado desta execução (2026-10-16)

Nenhuma combinação de cenário e resolução passou todos os critérios.

| Cenário | MAE 252 px | MAE 518 px | Perda na faixa de voo 252 / 518 px |
| --- | --- | --- | --- |
| Área externa vazia | 1,65 m | 2,33 m | n/a |
| Sala vazia | 0,93 m | 0,47 m | n/a |
| Parede | 0,81 m | 0,28 m | 100% / 0,20% |
| Árvore | 0,36 m | 0,96 m | 10,03% / 0,08% |
| Postes finos | 1,29 m | 0,71 m | 100% / 1,11% |
| Pouca textura | 1,38 m | 2,22 m | n/a |
| Pouca luz | 1,35 m | 2,05 m | n/a |
| Luz mais forte | 1,06 m | 0,48 m | n/a |

O p95 da inferência ficou em 0,39–0,44 s a 252 px e 3,38–4,00 s a 518 px neste
CPU, usando quatro threads. A resolução maior ajuda na parede e nos postes,
mas não resolve todos os cenários e excede o prazo de navegação.

A parede de posição conhecida e o piso confirmaram a projeção axial e os
extrínsecos com resíduos de aproximadamente 2–3 mm. O wrapper RGB e a inferência
oficial diferiram em menos de 0,00003 m no quadro comparado. Portanto os grandes
erros não são explicados pela troca RGB/BGR ou pela projeção.

A câmera simulada tem HFOV de 80°; o treinamento Hypersim usa aproximadamente
60°. Comparando os mesmos pixels centrais, um recorte de 60° reduziu o MAE de
0,90 para 0,24 m na sala e de 0,82 para 0,17 m na parede. Piorou a árvore
(0,47 → 0,87 m), a área externa (2,21 → 2,75 m) e a pouca textura
(1,64 → 2,83 m). Esse recorte é somente diagnóstico e deixaria bordas sem
observação; não foi ativado na navegação.

As heurísticas de iluminação e crescimento de voxels aceitaram algumas vistas
com erros perigosos, incluindo postes. Por isso `MetricIndoorDepth.navigation_ready`
permanece falso: essa fonte registra observações, mas não autoriza avanço
horizontal, mesmo que as heurísticas passem. Quadros rejeitados por qualidade ou
crescimento excessivo de superfícies não são integrados ao mapa. A linha de base Gazebo permanece disponível explicitamente
com `--depth-source gazebo`.

O próximo trabalho é validar uma estimativa que resolva os erros de escala,
textura e estruturas finas no conjunto fixado, preservando também o prazo de
processamento. A pose por câmera continua sendo uma etapa independente; este
ensaio usa pose do simulador e não mede drift de localização.

## Demonstração ao vivo

O ensaio gráfico de comparação percorreu todo o perímetro circular de 2 m,
mas parou durante a varredura ao observar superfícies que invadiram a margem
inflada na posição atual. O teste completo de missão, portanto, não passou;
seu gráfico e log estão em `artifacts/circle-camera-flight-check.*`. Esse
resultado não invalida o teste pontual anterior de ida/desvio/volta, mas limita
o que se pode afirmar sobre missões completas.

Na primeira execução RGB com Gazebo e painel abertos, a inferência levou
0,75 s e o atraso desde o recebimento chegou a 0,79 s. O limite de 0,75 s
interrompeu o avanço. O conjunto de replay sem essas janelas não mede essa
carga adicional. O painel identifica a fonte utilizada e mantém o motivo
da parada visível; fechar o gráfico encerra o Gazebo daquela sessão.

## Comparação de YOLO26n Depth, fluxo óptico e fusão

Ensaio de 16 de dezembro de 2026. Capturamos no Gazebo 48 imagens RGB de
640 × 480, organizadas em 24 pares independentes. Em cada um dos oito cenários
há três poses finais. Cada pose anterior fica 10 cm à direita da final, com a
mesma orientação. O Tello EDU é posicionado cinematicamente. São pares
estáticos, sem borrão de movimento, latência de rede ou deriva de pose. O
plugin ArduPilot estava ausente na bancada isolada. A captura utiliza os
serviços de pose e as câmeras do Gazebo.

### Procedimento

- **YOLO26n Depth** recebe somente o RGB atual. O ONNX oficial usa entrada
  768 × 768, RGB em [0, 1], redimensionada sem bordas. O resultado volta à
  resolução original por interpolação bilinear com cantos alinhados. Avaliamos
  diretamente os valores em metros contra Z axial do Gazebo, sem alinhar a
  escala pela referência. A convenção axial precisa ser confirmada também
  com a câmera física.
- **Fluxo** usa até 500 cantos no RGB atual e rastreia para o quadro anterior
  com Lucas–Kanade piramidal. As duas poses métricas do simulador e a
  calibração fornecem a escala para triangular Z. Filtramos erro de retorno
  maior ou igual a 1 pixel, interseções atrás da câmera, resíduo de 3 cm ou
  mais e número de condição a partir de 100. Sem medida, o pixel fica NaN.
  Em operação física, a substituição das poses ideais é um problema em aberto.
- **Fusão** estima uma correção global pela mediana do logaritmo da razão
  entre profundidade triangulada e prevista nos pontos correspondentes.
  Exige pelo menos 8 pares válidos, desvio absoluto mediano de até 0,20 em
  escala logarítmica e fator entre 0,5 e 2. Esses limites são experimentais.
  Em 11 dos 24 pares, manteve a previsão original. Uma escala global pode
  corrigir o piso e ainda errar um objeto estreito.

As medições de referência entram somente na avaliação. Os tempos incluem
pré-processamento, inferência e pós-processamento em CPU Ryzen 7 5700U,
ONNX Runtime com quatro threads e OpenCV com uma. Uma rodada de aquecimento
por modo foi excluída. Cada método foi executado três vezes em cada par,
alternando a ordem, com 72 tempos por modo. Na fusão os dois algoritmos
rodam novamente em sequência. O cálculo das métricas, leitura e escrita em
disco ficam fora do cronômetro.

### Resultados

| Método | MAE (m) | RMSE (m) | AbsRel | Cobertura | MAE comum (m) | P50 (ms) | P95 (ms) | Quadros/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| YOLO26n Depth | 1,436 | 2,322 | 0,377 | 95,608% | 1,350 | 282,5 | 291,7 | 3,52 |
| Fluxo | 1,373 | 2,401 | 0,203 | 0,0129% | 1,373 | 19,0 | 31,9 | 55,07 |
| Fusão | 1,154 | 2,228 | 0,294 | 95,616% | 0,994 | 301,7 | 317,8 | 3,31 |

MAE, RMSE e erro relativo absoluto médio (AbsRel) agregam pixels com referência
e previsão finitas entre 0,08 e 20 m. A cobertura divide esse total pela
quantidade de referências válidas. A comparação no mesmo suporte considera
apenas os 922 pixels válidos nos três métodos. São cantos rastreáveis, uma
amostra enviesada. O fluxo é esparso por construção. O MAE comum caiu 26,4%
com a fusão em relação ao YOLO26n Depth. Nos mapas densos a queda foi de 19,7%.

| Cena | MAE YOLO (m) | MAE fluxo (m) | MAE fusão (m) | Falhas YOLO na faixa | Falhas fusão na faixa |
|---|---:|---:|---:|---:|---:|
| Exterior | 6,113 | — | 6,113 | — | — |
| Sala | 1,108 | 0,006 | 0,425 | — | — |
| Parede | 0,578 | 1,506 | 0,499 | 0,84% | 0,90% |
| Árvore | 1,116 | 1,117 | 0,401 | 0,11% | 0,42% |
| Postes finos | 0,615 | 2,062 | 0,571 | 31,39% | 31,84% |
| Pouca textura | 1,800 | — | 1,800 | — | — |
| Pouca luz | 1,575 | — | 1,575 | — | — |
| Luz forte | 1,170 | 0,007 | 0,591 | — | — |

A faixa compreende 247.699 pixels com Z de referência inferior a 4 m e altura
até 37,5 cm acima ou abaixo do drone. Falha significa previsão ausente,
inválida ou mais de 0,5 m além da referência. Traço indica ausência de amostras.
Nessa faixa falharam 3,77% dos pixels com YOLO, 99,98% com fluxo esparso e
3,99% com fusão. Esses percentuais não representam probabilidades de colisão.
Nenhum modo atingiu o critério exploratório de até 1% de falhas na faixa.
Os três permanecem restritos à avaliação. A missão conserva seu controlador.

### Detecção de objetos

Medimos separadamente o YOLOv8n treinado para o pilar, com 48 imagens de teste,
42 instâncias e 6 imagens negativas. O Ultralytics 8.4.243 avaliou as caixas
antes do filtro geométrico, com entrada 320, lote 1, confiança mínima 0,001
e IoU de supressão 0,50. O mAP@0,90 usa a coluna de IoU 0,90 da curva de AP
de 0,50 a 0,95. Há somente uma classe. Veja as
[definições de AP e mAP](https://docs.ultralytics.com/guides/yolo-performance-metrics/).

| Precisão | Recall | mAP@0,50 | mAP@0,75 | mAP@0,90 | mAP@0,50:0,95 |
|---:|---:|---:|---:|---:|---:|
| 0,9987 | 1,0000 | 1,0000 | 1,0000 | 1,0000 | 0,9801 |

O conjunto reproduz a aparência do pilar usada no treinamento. A métrica não
avalia vítimas, classes desconhecidas, distância ou desempenho em vídeo real.
O detector é independente dos três estimadores de profundidade e seu custo
não está incluído no P95 da tabela.

### Reprodução na raiz do projeto

A avaliação usa um ambiente separado das dependências do Tello físico.
Na máquina preparada, execute os dois últimos comandos deste bloco.

```bash
python3 -m venv third_party/depth-bench
third_party/depth-bench/bin/python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.16.0+cpu torchvision==0.29.2+cpu
third_party/depth-bench/bin/python -m pip install numpy==2.5.5 opencv-python==5.1.0.95 onnxruntime==1.32.0 ultralytics==8.4.243
mkdir -p models
curl -fL https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n-depth.onnx -o models/yolo26n-depth.onnx
echo '6583ec12521a7e75eacb209db63393158c7e0e772cda9fdad8c8c0fe74af2a1e  models/yolo26n-depth.onnx' | sha256sum -c -
OPENBLAS_NUM_THREADS=1 third_party/depth-bench/bin/python scripts/evaluate_rgb_depth.py --compare --repeats 3
third_party/depth-bench/bin/python scripts/prepare_yolo_pillar.py --map
```

Em um clone novo, antes dos dois últimos comandos, prepare o
[conjunto e os pesos do pilar](yolo-rgb-navigation.md) e capture os pares
dentro do contêiner robotics com Gazebo Harmonic.

```bash
python3 /workspace/scripts/evaluate_rgb_depth.py --capture-only --short-pairs
```

O ambiente medido usou Python 3.14 em Linux x86-64. Os pesos, ambientes e
artefatos locais são ignorados pelo Git. A captura de pares preserva o
conjunto anterior de Depth Anything V2. A comparação gera
`artifacts/depth-comparison/comparison.html`, `comparison.json` no mesmo
diretório e os mapas em `estimates/`. A avaliação das caixas gera
`artifacts/yolo-pillar/test-ap.json`.

## Extensões experimentais

O [relatório em LaTeX](relatorio-tello-sard.tex) e o
[PDF](relatorio-tello-sard.pdf) comparam as alterações nas páginas 6 a 9.
Para repetir a extensão de profundidade e o ajuste de dimensões, use o
ambiente de pesquisa na raiz do projeto após a comparação de três modos e
a validação do pilar.

    python scripts/evaluate_rgb_depth.py --fast-depth models/fast_depth_256x320.onnx --repeats 3
    python scripts/prepare_yolo_pillar.py --geometry

A versão ONNX é do [PINTO 146](https://github.com/PINTO0309/PINTO_model_zoo/tree/main/146_FastDepth).
O arquivo interno saved_model_256x320/fast_depth_256x320.onnx tem SHA-256
dfc532a08f0ee34283d890d845e3824973f17240ad1d7eb617d9959ec8dc23c9.
A saída bruta é comparada como profundidade em metros, sem normalização
por cena. Os resultados locais estão em artifacts/depth-comparison/fastdepth.json
e artifacts/yolo-pillar/geometry-comparison.json. O novo ajuste do cilindro
é diagnóstico. Não substitui a geometria de segurança do controlador.
TTC foi ensaiado em projeções sintéticas de aproximação frontal constante.
O sensor ToF multizona continua proposto para uma etapa futura.
