# Figuras da apresentação (`presentation/apresentacao.tex`)

Guia de cada figura, na ordem dos slides: o que mostra, como ler e o que concluir. Escrito em 2026-12-02.

**Convenção de cores** (em quase todos os gráficos):

| Cor | Série |
|---|---|
| azul | PA medido (nos slides da LSTM) ou **sem DPD** (nos slides do DPD) |
| laranja | previsão da LSTM (nos slides da LSTM) ou **com DPD** (nos slides do DPD) |
| cinza | alvo ideal `G·x` ou erro |

---

## Sem DPD × com DPD: o que é cada um

Esta é a dúvida central dos resultados, por isso vem primeiro.

### É só a saída do PA?

**Sim, nos dois casos é a saída do PA, e do mesmo PA: a LSTM do PA congelada (o gêmeo digital).** Nenhum dos dois é o PA físico. O que muda é **a entrada** que o PA recebe:

```
Sem DPD:   x ──────────────► LSTM do PA ──► ŷ_sem = f(x)
Com DPD:   x ──► DPD ──u──► LSTM do PA ──► ŷ_com = f(DPD(x))
```

- **Sem DPD**: o sinal original `x` entra direto no PA.
- **Com DPD**: o sinal entra primeiro no DPD, que o **pré-distorce** (gera `u`), e só então `u` entra no PA.

Os pesos da LSTM do PA são idênticos nos dois casos.

### Por que os valores são diferentes?

Porque o PA recebe entradas diferentes, e o DPD foi treinado justamente para escolher uma entrada `u` que faça a saída sair linear. O PA comprime perto do pico e gira a fase com a amplitude (AM/PM). O DPD faz o contrário **antes** dele:

- nas amplitudes altas, ele **aumenta** a amplitude da entrada (`|u| > |x|`). O PA comprime esse valor maior e a saída cai onde a reta `G·x` estaria;
- ele gira a fase no sentido **oposto** à rotação que o PA vai aplicar;
- como tem memória (janela de `W_d` amostras), ele também compensa parte do efeito das amostras passadas.

Na saída, as distorções do DPD e do PA se cancelam, e o resultado fica perto de `G·x`.

### Contra o que as métricas são calculadas

Nos slides do DPD, **as duas colunas são comparadas com o alvo ideal `G·x`**, e não com o `y` medido. A métrica responde "quão longe a saída está de um amplificador perfeitamente linear?":

| (teste, alvo `G·x`) | NMSE (dB) | EVM (%) | ACEPR (dB) |
|---|---|---|---|
| PA **medido** (sem DPD, dados reais) | −19,65 | 10,41 | −30,74 |
| LSTM do PA, sem DPD | −19,81 | 10,22 | −30,89 |
| LSTM do PA, com DPD | **−36,99** | **1,41** | **−49,47** |

A primeira linha não está na apresentação. Foi calculada com os dados medidos, nas mesmas amostras da tabela do DPD. Ela mostra que **a coluna "sem DPD" representa bem o PA real**: a LSTM sozinha fica tão longe da reta `G·x` quanto o PA medido. Já a coluna "com DPD" **não tem** equivalente medido: o DPD nunca foi testado no PA físico.

### Não confundir com as métricas da LSTM

No slide "Melhor modelo e desempenho no teste", a LSTM tem EVM de 2,52 %, e no slide do DPD a coluna "sem DPD" tem 10,22 %. Não há contradição: a **referência** é diferente.

| Slide | Compara | Pergunta respondida |
|---|---|---|
| Melhor modelo (LSTM) | LSTM × **`y` medido** | A LSTM imita bem o PA? (erro do **modelo**: 2,52 %) |
| Resultados do DPD | saída × **`G·x`** | A saída é linear? (distância da **linearidade**: 10,22 % sem DPD, 1,41 % com DPD) |

### O que o resultado com DPD garante

O DPD foi treinado e avaliado contra o gêmeo digital. O ganho de 17 dB em NMSE vale para a LSTM do PA. Ele só vale para o PA real na medida em que a LSTM representa o PA. Isso inclui a região em que o DPD leva `|u|` acima de 1, onde a LSTM **extrapola** (sem medições). Por isso a validação no PA real (ou no MATLAB) aparece nos próximos passos.

---

## Seção: Contexto

### Problema: `amam_lin.png`

AM/AM do PA medido em escala linear: `|y|` × `|x|`, com os dois eixos de 0 a 1.

- Até |x| ≈ 0,7 a nuvem segue uma reta: **zona linear**.
- Perto de |x| = 1, a nuvem entorta para baixo: **compressão**. O PA não consegue entregar mais potência.
- A **espessura** da nuvem é a **memória**: para o mesmo `|x|`, a saída varia conforme as amostras anteriores.

### Roteiro do trabalho (diagrama TikZ)

As quatro etapas e a dependência entre elas: modelo do PA → grid search → ganho linear G → DPD.

---

## Seção: Modelo do PA com LSTM

### Arquitetura PA-LSTM (diagrama TikZ)

Janela de `W` amostras I/Q → camadas LSTM → último estado `h_W` → camada linear → uma amostra `ŷ[n]`. É um modelo *many-to-one*: uma janela inteira gera só a saída do último instante.

A versão gerada por código (`lstm_architecture.png`) mostra o mesmo desenho, com o número de parâmetros de cada camada. Ela ainda não está nos slides.

### Teste: medido × LSTM: `lstm_comparison.png`

Grade com seis painéis, todos no conjunto de teste. Azul = PA medido, laranja = LSTM, desenhado por cima.

| Painel | O que mostra |
|---|---|
| AM/AM | `|y|` × `|x|`: compressão |
| Ganho | `|y|/|x|` × `|x|`: a zona linear vira uma linha horizontal e a compressão aparece como a queda no fim |
| AM/PM | `∠y − ∠x` × `|x|`: rotação de fase com a amplitude |
| PM/PM | `∠y` × `∠x` |
| Constelação | I × Q das amostras **no tempo**: nuvem circular (OFDM), não os pontos 256-QAM |
| PSD | espectro da saída medida, da prevista e do erro |

**Como ler:** onde só aparece laranja, a LSTM coincide com o PA. Onde sobra azul visível, o modelo erra.

### Teste: espectro: `lstm_psd.png`

PSD (densidade espectral de potência, método de Welch) da saída medida, da prevista pela LSTM e do **erro** (cinza). As linhas tracejadas marcam as bordas do canal principal e dos adjacentes.

- As curvas medida e prevista se sobrepõem: a LSTM reproduz o espectro, inclusive o "ombro" de distorção fora do canal.
- A curva do erro, bem abaixo do sinal, dá a ACEPR (−41,98 dB): é a potência do erro nos canais adjacentes relativa ao sinal no canal principal.

### Constelação 256-QAM: como é obtida (slide de texto)

Explica a demodulação (`src/metrics/evm_256qam.py`, ver [../codigo/evm_256qam.md](../codigo/evm_256qam.md)). Por que ela é necessária: no tempo, cada amostra OFDM soma centenas de subportadoras, e só depois da FFT por símbolo aparecem os pontos 256-QAM.

### Constelação 256-QAM: PA medido: `constellation_256qam_measured.png`

Dois painéis com as subportadoras demoduladas (blocos de validação + teste) e a grade 256-QAM ideal (`+` vermelho):

- **esquerda (cinza):** a entrada `x`. Os pontos ficam colados na grade. A EVM contra a grade (1,97 %) é o **piso**: nem a entrada é perfeita;
- **direita (azul):** a saída medida. Os pontos se espalham em torno da grade. A EVM é de 6,25 % contra a entrada e 5,67 % contra a grade.

O espalhamento é a distorção do PA vista pelo receptor: quanto maior, mais perto os pontos ficam dos vizinhos, e mais fácil é decidir errado.

### Constelação 256-QAM: LSTM do PA: `constellation_256qam_lstm.png`

Mesmo gráfico, com a saída da LSTM no lugar da medida. Se a LSTM representa bem o PA, a dispersão e a EVM ficam **parecidas** com as do PA medido. Não precisam ser menores: o objetivo do modelo é imitar o PA, inclusive a distorção.

---

## Seção: Ganho linear por mínimos quadrados

### Qual ganho o DPD deve impor?: `amam_db.png`

AM/AM com os dois eixos em dB (0 dB = pico).

- Na zona linear, a nuvem é uma **reta de inclinação 1**: cada dB a mais na entrada dá 1 dB a mais na saída.
- Em amplitudes baixas (à esquerda), a nuvem se espalha: é **ruído** de medição.
- Perto de 0 dB, a reta dobra: é a **compressão**.

A figura mostra por que `G` deve vir **só da zona linear**. As amostras comprimidas puxariam a reta para baixo.

### Ajuste na zona linear: `fit_slope.png`

AM/AM linear com a reta `|y| = m·|x|` ajustada por mínimos quadrados **apenas** com as amostras de 0 < |x| < 0,7 (97.635 de 98.304).

- Dentro do intervalo, a nuvem fica centrada na reta.
- Acima de |x| ≈ 0,7, os pontos ficam **abaixo** da reta: é a compressão, que de propósito não entrou no ajuste.

O `G` usado pelo DPD é a versão complexa do mesmo ajuste, nas mesmas amostras: `G = 1,1660 + j0,0057`.

### Saída real × saída linear: `real_vs_linear.png` e `gain_deviation.png`

- **`real_vs_linear.png`:** dois painéis, I e Q. No eixo x está a saída linear ideal (`G·x`), no eixo y a saída medida. Se o PA fosse linear, todos os pontos estariam sobre a diagonal cinza. A nuvem estreita em torno dela mostra que `G` captura bem o comportamento médio. A largura da nuvem é a distorção mais a memória.
- **`gain_deviation.png`:** desvio `|y|_dB − |G·x|_dB` em função de `|x|` (dB).
  - Na zona linear (de −25 a −5 dB) o desvio fica em torno de **0**: `G` está certo ali.
  - Perto de 0 dB, o desvio fica **negativo**: o PA entrega menos que `G·x` (compressão).
  - À esquerda (abaixo de −25 dB), a dispersão grande é ruído.

### Consequência: o alvo passa do que o PA entrega (diagrama TikZ)

Barra horizontal com as amplitudes de entrada do PA (`|u|`):

- **verde (0 a 1):** amplitudes vistas no treino da LSTM do PA. Ali a rede foi ajustada a medições;
- **vermelho (acima de 1):** **extrapolação**. Não há medições, e a resposta da LSTM é um "palpite" da rede;
- marcas: `max|x|` do teste (0,917), `max|x|` do treino (1,0) e `max|u|` com DPD (1,215).

A cadeia de causas: `|G|·max|x| = 1,166` é maior que o máximo que o PA entrega (`max|y| = 1`). Para tentar alcançar esse alvo nos picos, o DPD **expande** a entrada além de 1, e entra na região vermelha.

### Extrapolação: o que a LSTM do PA faz fora dos dados: `pa_extrapolation.png`

AM/AM com três séries:

- **azul:** o PA medido;
- **laranja:** a LSTM com a entrada real. Coincide com o azul: o modelo está validado;
- **verde:** a LSTM com a entrada **aumentada 30 %** (`x × 1,3`). Isso força a rede a responder fora da faixa do treino.

A linha tracejada marca `max|x|` do treino. À direita dela, a curva verde **satura** em `|y| ≈ 1` (com mais dispersão), em vez de subir indefinidamente ou cair de forma estranha. É um comportamento fisicamente plausível, já que um PA real também satura. Isso dá alguma confiança na extrapolação, **sem provar** que ela está certa.

---

## Seção: DPD por aprendizado direto

### Por que "aprendizado direto"? (dois diagramas TikZ)

- **Indireto (ILA):** um pós-distorcedor aprende a desfazer o PA (entrada `y/G`, saída `x`) e depois é copiado para antes do PA. O erro é medido **depois do pós-distorcedor**.
- **Direto (DLA, o nosso):** o DPD é otimizado pelo erro **na saída do PA**: `min ‖PA(DPD(x)) − G·x‖²`. Para isso é preciso derivar através do PA, e por isso usamos a LSTM (diferenciável) no lugar do PA físico.

### A ideia: treinar o DPD através do gêmeo digital (diagrama TikZ)

Caminho direto: `x` → DPD → `u` → LSTM do PA → `ŷ`. A seta tracejada vermelha é a **realimentação**: o gradiente da loss volta de `ŷ`, atravessa a LSTM do PA (sem alterá-la) e atualiza os pesos `θ` do DPD. O bloco de baixo, sem setas, só explica como a loss é calculada: o erro quadrático entre `ŷ` e o alvo `G·x`.

### Modelo do DPD (diagrama TikZ)

`u[n] = x[n] + f_θ(janela)`: a conexão residual soma a entrada ao que a LSTM calcula. A camada final começa em zero, então o DPD começa como a identidade.

A versão gerada por código (`dpd_architecture.png`) mostra o mesmo desenho, com o número de parâmetros. Ela ainda não está nos slides.

### Cascata DPD → PA com duas janelas (diagrama TikZ)

Exemplo com `W_d = W_p = 3`. Uma janela de `W_d + W_p − 1` amostras de `x` é quebrada em `W_p` sub-janelas. Cada sub-janela vira uma amostra de `u` no DPD, e as `W_p` amostras de `u` formam a janela da LSTM do PA, que gera `ŷ[n]`.

### Treino do melhor DPD: `dpd_history.png`

Dois painéis por época:

- **esquerda, NMSE de `PA(DPD(x))` contra `G·x`** (treino e validação): cai rápido (de −22 para −34 dB em 3 épocas) e depois melhora devagar. As curvas de treino e validação andam juntas: não há sobreajuste;
- **direita, `max|u|`:** a maior amplitude que o DPD pede ao PA. A linha tracejada é `max|x|` do treino (1,0). A curva passa de 1 já na primeira época e **continua subindo** (≈ 1,37) mesmo quando a NMSE quase não muda. O DPD vai usando cada vez mais a região em que a LSTM extrapola.

### AM/AM, AM/PM e ganho: `dpd_amam_ampm.png` e `dpd_gain.png`

Cinza = alvo `G·x`; azul = **sem DPD**; laranja = **com DPD** (ver a primeira seção).

- **AM/AM:**
  - sem DPD, a nuvem azul é larga (memória) e se curva para baixo acima de |x| ≈ 0,7 (compressão);
  - com DPD, a nuvem laranja é fina e segue a reta `G·x` até |x| ≈ 0,8;
  - acima disso, ainda fica abaixo do alvo: o alvo (até 1,07) passa do que o PA entrega (≈ 1).
- **AM/PM:**
  - sem DPD, a fase varia ± dezenas de graus nas amplitudes baixas e desce alguns graus nas altas;
  - com DPD, fica concentrada perto de 0°.
  - A dispersão enorme perto de |x| = 0 é natural: a fase de um sinal quase nulo é muito sensível a ruído.
- **Ganho `|y|/|x|`:**
  - o alvo é a linha horizontal `|G| = 1,166`;
  - sem DPD, o ganho se espalha e cai nos picos;
  - com DPD, se concentra em torno de `|G|`.

### Espectro e característica do DPD: `dpd_psd.png` e `dpd_characteristic.png`

- **`dpd_psd.png`:** PSD do alvo `G·x` (cinza), sem DPD (azul) e com DPD (laranja).
  - O alvo não tem potência fora do canal: é a referência ideal.
  - Com o DPD, a potência nos canais adjacentes cai cerca de 20 dB perto das bordas do canal (de ≈ −118 para ≈ −138 dB/Hz), o que corresponde à melhora da ACEPR (de −30,89 para −49,47 dB).
  - Ainda fica longe do alvo. Além de ±350 MHz, a curva com DPD fica um pouco acima da curva sem DPD.
- **`dpd_characteristic.png`:** a curva do próprio DPD, `|u|` × `|x|`.
  - A diagonal tracejada é a identidade (`u = x`, sem DPD).
  - Pontos **acima** dela mostram o DPD **expandindo** a amplitude para compensar a compressão do PA, e a expansão cresce com `|x|`.
  - A linha pontilhada vermelha é `max|x|` do treino: os pontos acima dela são as poucas amostras (|x| > 0,85) que levam o PA à extrapolação.

### Constelação 256-QAM: sem DPD: `constellation_256qam_nodpd.png`

Constelação demodulada da LSTM do PA sozinha. É a **mesma saída** de `constellation_256qam_lstm.png`, gerada no notebook do DPD para servir de comparação direta.

### Constelação 256-QAM: com DPD: `constellation_256qam_dpd.png`

Constelação de DPD + LSTM do PA.

- A EVM **contra a entrada** mede o quanto a cascata ficou linear: se `PA(DPD(x)) = G·x` exatamente, ela seria zero. O ganho complexo de cada bloco é descontado, então o valor de `G` não pesa.
- A EVM **contra a grade** cairia ao piso da entrada (1,97 %).
- Comparada com a figura sem DPD, os pontos devem ficar visivelmente mais concentrados em torno dos `+`.

---

## Onde cada figura é gerada

| Figura | Notebook | Pasta de origem |
|---|---|---|
| `amam_lin`, `amam_db`, `fit_slope`, `real_vs_linear`, `gain_deviation` | `apa_linear_gain.ipynb` | extraídas para `presentation/figs/` |
| `lstm_comparison`, `lstm_psd`, `constellation_256qam_lstm`, `constellation_256qam_measured` | `grid_search_lstm.ipynb` | `results/APA_200MHz/imagens/teste/` |
| `lstm_architecture` | `grid_search_lstm.ipynb` | `results/APA_200MHz/imagens/treino_validacao/` |
| `pa_extrapolation`, `dpd_amam_ampm`, `dpd_gain`, `dpd_psd`, `dpd_characteristic`, `constellation_256qam_nodpd`, `constellation_256qam_dpd` | `dpd_lstm.ipynb` | `results/APA_200MHz/dpd/imagens/teste/` |
| `dpd_history`, `dpd_architecture` | `dpd_lstm.ipynb` | `results/APA_200MHz/dpd/imagens/treino_validacao/` |
