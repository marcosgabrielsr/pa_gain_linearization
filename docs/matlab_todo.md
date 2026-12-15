# To-do: rodar PA LSTM + DPD no MATLAB

Migração da simulação PyTorch para o MATLAB (pasta `matlab/`), usando os modelos exportados em `.pt2` + `scalers.json` ([codigo/results_storage.md](codigo/results_storage.md)).

| Modelo | Arquivo | Janela (`ws`) | Entrada → saída |
|---|---|---|---|
| DPD (só a LSTM `f` do `DpdLSTM`) | `results/models/dpd/best_model.pt2` | 10 | `x` (`scaler_x`) → `f(janela)`; `u = x[n] + f` (`scaler_x`) |
| PA LSTM (`PaLSTM`) | `results/models/pa/best_model.pt2` | 30 | `u` (`scaler_x`) → `y` (`scaler_y`) |

## 1. Corrigir o que já existe no `main.m`

- [x] Trocar `jsondecode(path_dpd_lstm_scaler)` por `jsondecode(fileread(...))`. Do jeito que está, o MATLAB decodifica o texto do caminho, e não o conteúdo do arquivo.
- [x] Ler **os dois** `scalers.json` (DPD com `ws = 10`, PA com `ws = 30`).
- [x] Terminar a normalização: `iqn = (iq - s.scaler_x.mean') ./ s.scaler_x.scale'`.
- [x] Colocar `matlab/*.asv` no `.gitignore`.

## 2. Importar as redes

- [x] Conferir se a versão do MATLAB e o *Deep Learning Toolbox Converter for PyTorch Models* aceitam `.pt2`. O R2026a só lê `.pt2` exportado com **torch 2.8** (pin no `pyproject.toml`).
- [x] `net_dpd = importNetworkFromPyTorch(path_dpd_lstm)` e `net_pa = importNetworkFromPyTorch(path_pa_lstm)`.
- [x] Evitar camadas *placeholder*/custom: exportar com batch fixo 1, sem `h0`/`c0` explícitos e, no DPD, só a LSTM `f`. As duas redes viram camadas nativas.
- [x] Ordem de dimensões: entrada `dlarray(X, "CBT")` com `X` de tamanho `(2, batch, ws)`. Saída `(2, batch)`. No DPD, `u = X(:, :, end) + saída` (soma residual no MATLAB). Ver [codigo/results_storage.md](codigo/results_storage.md).

## 3. Montar as janelas deslizantes (o `unfold` do Python)

- [x] Criar uma função que transforme o sinal normalizado `(N, 2)` em janelas `(2, B, W)`, com `B = N-W+1` (formato `"CBT"`): `make_windows` no `main.m`.
- [x] Respeitar o alinhamento do `run_dpd` (`src/dpd/chain.py`):
  - `u[k]` corresponde a `x[k + wd - 1]`
  - `y_hat[k]` corresponde a `x[k + wd + wp - 2]`

## 4. Rodar a cascata DPD → PA

- [x] Passar as janelas de `x` (normalizado com `scaler_x`) pelo DPD para obter `u`, que continua normalizado com `scaler_x`.
- [x] Montar janelas de `u` com `wp = 30` e passar pelo PA para obter `y_hat`, normalizado com `scaler_y`.
- [x] Desnormalizar: `u` com `scaler_x` e `y_hat` com `scaler_y`. Depois voltar para complexo.
- [x] Rodar também o PA sozinho, sem DPD, para ter a linha de base.

## 5. Validar contra o Python (antes de confiar nos números)

- [x] Criar um script Python que rode `run_pa` e `run_dpd` no `test_input.csv` e salve `u` e `y_hat` em CSV ou `.mat`: `scripts/export_matlab_reference.py` grava `results/models/python_reference.mat` (`u`, `y_hat`, `y_pa`).
- [x] No MATLAB, comparar com essas saídas. O erro máximo deve ficar perto de 1e-5 (float32). Resultado: `u` 1.3e-7, `y_hat` 5.5e-7, `y_pa` 5.8e-7.

## 6. Métricas e figuras no MATLAB

- [x] Alvo linear: `G·x`, com `G = gi + 1j*gq` de `results/models/pa/linear_gain.json`.
- [x] Portar NMSE, EVM e ACEPR (`src/metrics/metrics.py`). Os valores precisam bater com os do Python. Bateram até a 3ª casa. O Welch do ACEPR foi escrito à mão (`psd_lin`), porque `hann`/`pwelch` exigem o *Signal Processing Toolbox*.
- [x] Comparar com e sem DPD: AM/AM, AM/PM e PSD (Welch).
- [x] (Opcional) EVM 256-QAM (`src/metrics/evm_256qam.py`): seção 8 do `main.m`, com `find_peaks` próprio (sem toolbox). Índices e `find_peaks` conferidos com uma tradução em numpy; falta conferir a tabela no MATLAB contra o Python (`qam_*` no `python_reference.mat`).

## 7. Organização e documentação

- [ ] Separar o `main.m` em funções (`load_scalers`, `make_windows`, `run_cascade`, métricas).
- [ ] Criar `docs/codigo/matlab.md` e atualizar a seção "Uso no MATLAB" de [codigo/results_storage.md](codigo/results_storage.md). O exemplo de lá usa só uma janela.
- [ ] Commitar a pasta `matlab/`.
