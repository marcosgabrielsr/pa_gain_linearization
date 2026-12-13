# `src/lstm/results_storage.py` — resultados do grid search e exportação para o MATLAB

O `ResultsStorage` é usado pelos dois grid searches (`GridSearchLSTM` e `GridSearchDPD`). Ele grava os resultados numa pasta:

| Arquivo | Conteúdo |
|---|---|
| `summary.csv` | Uma linha por combinação, com as métricas da melhor época |
| `histories/*.csv` | Histórico completo de cada combinação |
| `best_model.pt` | `state_dict` do melhor modelo (PyTorch) |
| `best_params.json` | Hiperparâmetros e métrica do melhor modelo |
| `scalers.joblib` | `scaler_x` e `scaler_y` (sklearn) |
| `best_model.pt2` | Melhor modelo exportado com `torch.export`, para o MATLAB |
| `scalers.json` | `ws`, mais `mean` e `scale` dos dois scalers, para o MATLAB |

## Exportação `.pt2`

O `save_best` chama `_export_matlab`, que grava o `best_model.pt2` e o `scalers.json` toda vez que surge um novo melhor modelo.

- O modelo é copiado (`deepcopy`), passado para CPU/float32 e posto em `eval()`, com o dropout desligado. O modelo que segue no treino não é alterado.
- A entrada é `(batch, ws, 2)` (I/Q normalizados), com `batch` dinâmico. O exemplo usado na exportação tem batch 2, porque com batch 1 o `torch.export` fixa essa dimensão em 1.
- **LSTM do PA:** janela de `x` normalizado com `scaler_x` → `y` normalizado com `scaler_y` (último instante).
- **DPD (`DpdLSTM`):** janela de `x` normalizado com `scaler_x` → `u` normalizado com `scaler_x`. Só o DPD é exportado, sem o gêmeo do PA.

### Resultados que já existiam: `export_best(build_model)`

Pastas treinadas antes desta mudança não têm o `.pt2`. Para gerar, o `build_model(params)` deve devolver a arquitetura do `state_dict` salvo:

```python
from lstm import PaLSTM, ResultsStorage
from dpd import DpdLSTM

ResultsStorage("results/APA_200MHz").export_best(lambda p: PaLSTM(2, p["hs"], p["nl"], p["dr"]))
ResultsStorage(DPD_DIR, key_metric="val_nmse").export_best(lambda p: DpdLSTM(p["hs"], p["nl"], p["dr"]))
```

## Uso no MATLAB

O `importNetworkFromPyTorch` com arquivos `.pt2` precisa de uma versão recente do MATLAB e do *Deep Learning Toolbox Converter for PyTorch Models*.

O conversor do MATLAB R2026a usa internamente o PyTorch 2.8 e só lê `.pt2` exportado com `torch.export` nessa versão. Um `.pt2` de uma versão mais nova falha com *"PyTorch model failed to load"*. Por isso o `pyproject.toml` fixa `torch>=2.8,<2.9`. Se o MATLAB for atualizado, confira qual versão o novo conversor usa e ajuste o pin. Arquivos `.pt2` antigos são regerados com `scripts/export_pt2.py`.

```matlab
net = importNetworkFromPyTorch("best_model.pt2");
s = jsondecode(fileread("scalers.json"));

% x: sinal complexo (coluna), janela com as últimas s.ws amostras
iq = ([real(x) imag(x)] - s.scaler_x.mean') ./ s.scaler_x.scale';
win = reshape(iq(end-s.ws+1:end, :), 1, s.ws, 2);   % (batch, ws, 2)
out = predict(net, win);                           % a ordem das dimensões pode exigir dlarray/permute, conforme o import
out = out .* s.scaler_y.scale' + s.scaler_y.mean';  % DPD: use s.scaler_x
y = out(1) + 1j*out(2);
```

A ordem das dimensões que o MATLAB espera depende de como o import interpreta a rede. Por isso, a primeira vez convém conferir o resultado contra o `run_pa`/`run_dpd` em Python, com a mesma janela.
