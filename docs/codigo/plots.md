# `src/plots/plots.py` — gráficos

Funções de gráfico dos sinais do PA. Antes ficavam definidas dentro do `grid_search_lstm.ipynb`; foram movidas para cá em 2026-11-13.

```python
from plots import (plot_AM_AM, plot_gain, gain_limits, plot_AM_PM, plot_PM_PM, plot_constellation, plot_PSD,
                   plot_comparison, save_figure, COLOR_DATASET, COLOR_LSTM, COLOR_ERROR)
```

## Funções

| Função | Eixos | Observação |
|---|---|---|
| `plot_AM_AM(x, y, db=True)` | \|x\| × \|y\| | compressão de ganho |
| `plot_gain(x, y, db=True, ylim=None)` | \|x\| × \|y\|/\|x\| | ganho de cada amostra em função da sua entrada; em dB, \|y\|_dB − \|x\|_dB |
| `plot_AM_PM(x, y, db=True, remove_offset=True)` | \|x\| × (∠y − ∠x) | rotação de fase com a amplitude; `remove_offset` tira a rotação constante (média circular) |
| `plot_PM_PM(x, y)` | ∠x × ∠y | |
| `plot_constellation(y)` | I × Q | amostras **no tempo** (ver abaixo) |
| `plot_PSD(signals, fs, bw=None, colors=None)` | f (MHz) × PSD (dB/Hz) | várias séries: `signals = {label: sinal}`; `bw` desenha as bordas dos canais |
| `plot_comparison(x, y_true, y_pred, fs=None, bw=None)` | grade | todas as anteriores, com dataset e LSTM sobrepostos |

## Argumentos comuns: `color`, `ax`, `label`

- **`color`**: a cor da série. As cores padrão do projeto:

  | Constante | Cor | Uso |
  |---|---|---|
  | `COLOR_DATASET` | azul (`tab:blue`) | dados medidos |
  | `COLOR_LSTM` | laranja (`tab:orange`) | previsão da LSTM |
  | `COLOR_ERROR` | cinza (`tab:gray`) | erro (na PSD) |

- **`ax`**: sem `ax`, a função cria a figura e já mostra (`plt.show()`), como antes. Com `ax`, ela só desenha naquele eixo, e assim dá para **sobrepor** séries:
  ```python
  fig, ax = plt.subplots(figsize=(10, 5))
  plot_AM_AM(x, y_true, ax=ax, color=COLOR_DATASET, label="Dataset")
  plot_AM_AM(x, y_pred, ax=ax, color=COLOR_LSTM,    label="LSTM")
  plt.show()
  ```
- **`label`**: nome da série na legenda. A legenda só aparece se houver `label`.

## Ganho: `plot_gain` e `gain_limits`

`plot_gain` mostra o **ganho de cada amostra**, |y|/|x|, em função da amplitude de entrada |x|. É o mesmo conteúdo do AM/AM, mas a zona linear vira uma **linha horizontal** (o ganho constante), e a compressão aparece como a queda dessa linha no fim. Adicionada em 2026-11-19.

- Rótulos padrão: eixo x "Input |x|" e eixo y "Gain |y|/|x| of each input |x|".
- `db=True`: os dois eixos em dB. Como log(a/b) = log a − log b, o ganho em dB é |y|_dB − |x|_dB.
- `db=False`: eixos lineares. O denominador recebe `EPS` para evitar divisão por zero.
- **Escala do eixo y:** nas amplitudes muito baixas, |y|/|x| é dominado pelo ruído e varia dezenas de dB, o que esticaria o eixo e achataria a compressão (~1 dB). Por isso existe o argumento `ylim` e a função auxiliar `gain_limits(x, y, db=True, q=(1, 99), margin=.1)`, que devolve os percentis 1 % e 99 % do ganho com 10 % de margem. No teste do APA, o eixo fica de −2,1 a 4,6 dB.

## Salvar figuras: `save_figure(fig, path, dpi=200)`

Salva a figura em PNG (`bbox_inches="tight"`) e cria as pastas que faltarem. Adicionada em 2026-12-01.

- As funções sem `ax` chamam `plt.show()` e não devolvem a figura. Para salvar, crie a figura no notebook e passe o `ax`: `fig, ax = plt.subplots(...)`, `plot_...(..., ax=ax)`, `save_figure(fig, ...)`, `plt.show()`.
- `plot_comparison` cria a própria grade, por isso agora **devolve a `fig`**. Salvar depois do `plt.show()` funciona: a figura fechada continua podendo ser gravada.

### Onde os notebooks salvam

| Notebook | Pasta | Arquivos |
|---|---|---|
| `grid_search_lstm.ipynb` | `<RUN_DIR>/imagens/treino_validacao/` | `lstm_history.png` (loss e EVM de treino × validação do melhor modelo), `lstm_architecture.png` |
| | `<RUN_DIR>/imagens/teste/` | `amam_*`, `ampm_*`, `pmpm_*`, `constellation_*` (`_lstm` e `_dataset`), `lstm_psd.png`, `lstm_comparison.png`, `constellation_256qam_*` ([evm_256qam.md](evm_256qam.md)) |
| `dpd_lstm.ipynb` | `results/APA_200MHz/dpd/imagens/treino_validacao/` | `dpd_history.png`, `dpd_architecture.png` |
| | `results/APA_200MHz/dpd/imagens/teste/` | `pa_extrapolation.png`, `dpd_amam_ampm.png`, `dpd_gain.png`, `dpd_psd.png`, `dpd_characteristic.png`, `constellation_256qam_nodpd.png`, `constellation_256qam_dpd.png` |

No `grid_search_lstm.ipynb`, a pasta é a do `ANALYSIS_DIR` (`results/APA_200MHz/` no APA). Os nomes batem com os que a apresentação (`presentation/apresentacao.tex`) espera em `figs/`.

## Arquitetura das LSTMs: `src/plots/architecture.py`

Diagramas de blocos das redes treinadas, para a apresentação. Adicionados em 2026-12-02.

```python
from plots import plot_lstm_architecture, plot_dpd_architecture
from lstm import count_parameters

fig = plot_lstm_architecture(model, ws)   # PaLSTM: janela -> camadas LSTM -> Linear -> ŷ[n]
fig = plot_dpd_architecture(dpd, wd)      # DpdLSTM: u[n] = x[n] + f(janela)
```

- As duas funções **devolvem a `fig`** (para o `save_figure`) e não chamam `plt.show()`.
- O tamanho da janela (`ws`/`wd`) vem dos hiperparâmetros, porque não fica guardado no modelo. O resto (`hidden_size`, `num_layers`, dropout) é lido do próprio modelo, então a figura sempre corresponde aos pesos carregados.
- Cada bloco mostra o número de parâmetros dele, e o título mostra o total.
- No DPD, o somador mostra a conexão residual: a última amostra da janela, x[n], soma com a correção da rede. Ela não tem parâmetros.
- Os rótulos das setas são as dimensões: `(ws×2)` na entrada, `(ws×hs)` entre camadas LSTM e `h[n] (hs)` na saída da última camada. Só o estado do último instante vai para a camada Linear (`out[:, -1, :]` no `PaLSTM.forward`).

### `count_parameters(model)` (`src/lstm/lstm.py`)

Devolve `{grupo: n}`: a LSTM separada por camada (`lstm.l0`, `lstm.l1`, …), os outros módulos inteiros (`fc`) e o `total`. No `DpdLSTM` os nomes vêm com o prefixo `f.` (`f.lstm.l0`, `f.fc`).

- Conta **todos** os parâmetros, inclusive os congelados. O PA carregado por `load_pa_twin` tem `requires_grad=False`, e um filtro por `requires_grad` daria 0.
- Conta por camada: uma camada LSTM com entrada `n_in` e `hs` unidades tem `4·hs·(n_in + hs) + 8·hs` parâmetros. São 4 portas, cada uma com pesos de entrada e recorrentes, e o PyTorch usa **dois** vetores de bias por porta (`bias_ih` e `bias_hh`). A Linear tem `hs·2 + 2`.
- Exemplo (`hs=16`, `nl=2`): camada 1 = 1.280, camada 2 = 2.176, fc = 34, total = 3.490.

Nos notebooks, a contagem é impressa logo depois de carregar o melhor modelo: em `grid_search_lstm.ipynb`, na célula seguinte a "Building Model"; em `dpd_lstm.ipynb`, na célula seguinte a "Loading the best DPD". O total do PA congelado também é impresso na seção 1.3.

## Constelação: por que é uma "nuvem"

`plot_constellation` mostra I × Q de cada amostra **no tempo**. Num sinal OFDM, cada amostra é a soma de centenas de subportadoras, e o resultado parece uma nuvem circular (quase gaussiana), não os 256 pontos do 256QAM.

Para ver os pontos QAM, é preciso **demodular** (agora feito por `src/metrics/evm_256qam.py`, ver [evm_256qam.md](evm_256qam.md)): sincronizar no prefixo cíclico, aplicar a FFT por símbolo e pegar as subportadoras ativas. No APA_200MHz, isso não é possível no conjunto de teste: um símbolo OFDM tem 32.768 amostras mais o prefixo cíclico, e o teste tem só 19.662 amostras.

Ainda assim, o gráfico é útil. A compressão do PA aparece como um **achatamento na borda da nuvem**, e dá para comparar visualmente o espalhamento do dataset com o da LSTM.

## `plot_comparison`

Uma figura só, com as duas séries sobrepostas (dataset em azul, LSTM em laranja):

```
┌─────────┬─────────┬─────────┬─────────┐
│  AM/AM  │  Ganho  │  AM/PM  │  PM/PM  │
├─────────┼─────────┴─────────┴─────────┤
│ Constel.│             PSD             │
└─────────┴─────────────────────────────┘
```

- O painel de ganho foi adicionado em 2026-11-19. O eixo y usa `gain_limits` do dataset (y_true), o mesmo para as duas séries.

- Na PSD também aparece o erro (cinza), com as bordas do canal principal e dos adjacentes tracejadas.
- Sem `fs` (nosso PA, com dados embaralhados), o painel da PSD fica oculto.
- Como a série da LSTM é desenhada por cima, onde as duas coincidem só se vê o laranja. As regiões em que o azul aparece são onde o modelo erra.
