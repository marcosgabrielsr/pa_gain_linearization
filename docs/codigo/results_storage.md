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
- A entrada é `(1, ws, 2)` (I/Q normalizados), com batch **fixo em 1**. O conversor do MATLAB não aceita `dynamic_shapes`, e a rede importada aceita qualquer batch no `predict` mesmo assim.
- **LSTM do PA:** janela de `x` normalizado com `scaler_x` → `y` normalizado com `scaler_y` (último instante).
- **DPD (`DpdLSTM`):** só a LSTM interna `f` é exportada, sem o gêmeo do PA. Ela leva a janela de `x` normalizado com `scaler_x` à correção `f(janela)`, e a soma residual `u = x[n] + f(janela)` é feita no MATLAB. Exportado inteiro, o `DpdLSTM` vira camadas custom no MATLAB, e a saída sai no formato errado.
- O `PaLSTM.forward` não cria `h0`/`c0` com `torch.zeros`: o `nn.LSTM` já começa do zero. Com os `torch.zeros`, o import gera uma camada custom com código `.m` inválido.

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

Com a exportação acima, as duas redes viram camadas nativas (`SequenceInputLayer`, `NetworkLayer` com a LSTM, `FullyConnectedLayer`). A entrada é um `dlarray` no formato `"CBT"`, de tamanho `(2, batch, ws)`, e a saída é `(2, batch)`:

```matlab
net = importNetworkFromPyTorch("best_model.pt2");
s = jsondecode(fileread("scalers.json"));

% x: sinal complexo (coluna). Janelas deslizantes das últimas s.ws amostras
iq = ([real(x) imag(x)] - s.scaler_x.mean') ./ s.scaler_x.scale';          % (N, 2)
idx = (0:s.ws-1) + (1:size(iq, 1)-s.ws+1)';                                  % (B, ws)
X = permute(reshape(iq(idx, :), [], s.ws, 2), [3 1 2]);                     % (2, B, ws)
out = extractdata(predict(net, dlarray(single(X), "CBT")));                % (2, B)

% PA:  y = out, desnormalizado com s.scaler_y
% DPD: u = X(:, :, end) + out (soma residual), desnormalizado com s.scaler_x
out = out' .* s.scaler_y.scale' + s.scaler_y.mean';
y = out(:, 1) + 1j*out(:, 2);
```

Conferido no MATLAB R2026a contra o PyTorch, com 64 janelas: diferença máxima de 2e-6 no PA e 1e-7 no DPD.
