# `src/metrics/evm_256qam.py` — EVM e constelação 256-QAM

Código fornecido pelo orientador e adicionado ao projeto em 2026-12-02 sem alterações. Demodula o sinal OFDM do APA_200MHz e mede a EVM das subportadoras contra a grade 256-QAM.

```python
from metrics.evm_256qam import avaliar_evm
r = avaliar_evm(x, y, faixa=(inicio, fim), titulo="PA LSTM", arquivo="constelacao.png")
# r = {"evm_grade_pct", "evm_entrada_pct", "evm_entrada_vs_grade_pct", "blocos"}
```

## Por que demodular

A constelação no tempo (`plot_constellation`) é uma nuvem: cada amostra OFDM soma centenas de subportadoras (ver [plots.md](plots.md)). Para ver os 256 pontos é preciso voltar às subportadoras:

1. isolar cada uma das 5 portadoras LTE de 20 MHz (−80, −40, 0, 40 e 80 MHz);
2. achar o início dos símbolos OFDM pela correlação do prefixo cíclico, **só na entrada x**, e ajustar a janela da FFT pela curtose mínima;
3. FFT de 32.768 pontos por símbolo, guardando as 1.200 subportadoras de dados. Cada par (portadora, símbolo) é um **bloco**;
4. em cada bloco, um fator complexo `h` leva a entrada para a grade (escala, rotação pela 4ª potência e refinamento por decisão); a saída é dividida pelo seu ganho complexo em relação à entrada e recebe o mesmo `h`. Blocos em que menos de 80 % dos pontos caem perto da grade são descartados (não são 256-QAM).

## As três EVMs

| Chave | Compara | Significado |
|---|---|---|
| `evm_entrada_pct` | saída × subportadoras da entrada | quanto o PA (ou o modelo) distorce; referência conhecida |
| `evm_grade_pct` | saída × ponto 256-QAM mais próximo | decisão direta, como num receptor |
| `evm_entrada_vs_grade_pct` | entrada × grade | **piso**: a própria entrada já não está exatamente sobre a grade |

## Limitação: só 3 blocos depois do treino

Um símbolo tem 32.768 + 2.304 amostras, mais que o conjunto de teste (19.662). Por isso a demodulação roda sobre o **registro inteiro** (treino + validação + teste, que estão em ordem temporal) e `faixa=(len(train), N)` mantém só os blocos com mais da metade da FFT depois do treino. Com só o teste, nenhum bloco é encontrado. No registro inteiro há 8 blocos; depois do treino, 3.

A validação não foi usada para ajustar os pesos, mas foi usada no *early stopping* e na escolha dos hiperparâmetros.

PA medido, `faixa` = validação + teste: EVM de 6,25 % contra a entrada e 5,67 % contra a grade, com piso de 1,97 % (3 blocos).

## Uso nos notebooks

As saídas dos modelos são mais curtas que a entrada (a janela não existe no começo). Para manter uma saída por amostra, alinhada com `x`, a entrada recebe **zeros antes do início** (sinal desligado): `W − 1` zeros para a LSTM do PA, `W_d + W_p − 2` para a cascata DPD + PA. Esses zeros ficam dentro do treino e não entram nos blocos avaliados.

| Notebook | Célula | Arquivos (em `imagens/teste/`) |
|---|---|---|
| `grid_search_lstm.ipynb` | seção 5 | `constellation_256qam_measured.png`, `constellation_256qam_lstm.png` |
| `dpd_lstm.ipynb` | última | `constellation_256qam_nodpd.png`, `constellation_256qam_dpd.png` |

"Sem DPD" é a LSTM do PA sozinha: a mesma saída de `constellation_256qam_lstm.png`.
