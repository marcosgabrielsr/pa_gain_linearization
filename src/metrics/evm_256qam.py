"""EVM e constelação 256-QAM de um PA a partir dos sinais de entrada e de saída.

Uso como módulo:
    from evm_256qam import avaliar_evm
    r = avaliar_evm(x, y, fs=983.04e6)                  # sinais OFDM no tempo (padrão: APA_200MHz do OpenDPD)
    r = avaliar_evm(X, Y, simbolos=True)                # ou subportadoras já demoduladas

Uso como script (exemplo com o dataset APA_200MHz do OpenDPD, baixado para ./APA_200MHz/):
    python evm_256qam.py

Como funciona:
1. Grade ideal: níveis ímpares ±1, ±3, ..., ±15 em I e Q (256 pontos); ESC = rms da grade = sqrt(170).
2. Os sinais no tempo são demodulados por portadora: cada portadora é isolada, os símbolos OFDM são
   localizados pela correlação do prefixo cíclico na ENTRADA, e a FFT de cada símbolo dá as subportadoras.
   Cada par (portadora, símbolo) é um bloco.
3. Para cada bloco, um fator complexo h leva as subportadoras da entrada para a grade: escala pelo rms,
   rotação pela 4a potência e refinamento por decisão (mínimos quadrados contra o ponto mais próximo).
4. A saída de cada bloco é dividida pelo seu ganho complexo em relação à entrada e recebe o mesmo h.
5. EVM contra a grade: erro até o ponto 256-QAM mais próximo (decisão direta).
   EVM contra a entrada: erro em relação às subportadoras da própria entrada (referência conhecida).

Dependências: numpy, scipy, matplotlib (pandas só no exemplo do script).
"""

import numpy as np                                    # vetores complexos
from scipy.signal import find_peaks                   # picos da correlação do prefixo cíclico
import matplotlib.pyplot as plt                       # gráficos

# ---------------- Grade 256-QAM ----------------
NIVEIS = np.arange(-15, 16, 2)                        # níveis de I e de Q: ±1, ±3, ..., ±15 (16 níveis)
ESC = np.sqrt(2 * np.mean(NIVEIS ** 2))               # rms da grade: sqrt(170) ~ 13,04
GRADE = (NIVEIS[:, None] + 1j * NIVEIS[None, :]).ravel()   # os 256 pontos I + jQ


def decidir(v):                                       # ponto 256-QAM mais próximo de cada símbolo
    q = lambda u: np.clip(2 * np.round((u - 1) / 2) + 1, -15, 15)   # inteiro ímpar mais próximo, limitado a ±15
    return q(v.real) + 1j * q(v.imag)


def correcao_grade(X, iteracoes=15):                  # fator complexo h tal que X h fique sobre a grade
    h = ESC / np.sqrt(np.mean(np.abs(X) ** 2))        # 1) escala: mesmo rms da grade
    h *= np.exp(-1j * np.angle(-np.mean((X * h) ** 4)) / 4)   # 2) rotação pela 4a potência (ambígua em 90 graus)
    for _ in range(iteracoes):                        # 3) refinamento por decisão
        v = X * h                                     # símbolos na escala da grade
        h *= np.vdot(v, decidir(v)) / np.vdot(v, v)   # ganho de mínimos quadrados que leva v aos pontos decididos
    return h


def eh_256qam(X, h, limiar=0.8):                      # True se pelo menos 80 % dos pontos caem perto da grade
    v = X * h
    return bool(np.mean(np.abs(v - decidir(v)) < 0.5) >= limiar)


# ---------------- Demodulação OFDM ----------------
def _isolar(s, fc, fs, largura):                      # portadora fc em banda base, passa-faixa retangular de ±largura/2
    sb = s * np.exp(-2j * np.pi * fc * np.arange(len(s)) / fs)   # desloca a portadora para 0 Hz
    F = np.fft.fftshift(np.fft.fft(sb))               # espectro do registro inteiro
    c, meia = len(s) // 2, int(round(largura / 2 * len(s) / fs))   # bin central e meia largura em bins
    Ff = np.zeros_like(F); Ff[c - meia:c + meia + 1] = F[c - meia:c + meia + 1]   # filtro
    return np.fft.ifft(np.fft.ifftshift(Ff))          # portadora isolada no tempo


def _subportadoras(sb, ini, nfft, n_sc):              # FFT de um símbolo -> n_sc subportadoras de dados (sem DC)
    F = np.fft.fftshift(np.fft.fft(sb[ini:ini + nfft]))
    dc = nfft // 2
    return np.concatenate([F[dc - n_sc // 2:dc], F[dc + 1:dc + n_sc // 2 + 1]])


def _inicios_simbolos(sb, nfft, cp):                  # inícios dos prefixos cíclicos pela correlação s[n] s*[n+nfft]
    M = len(sb) - nfft
    cs = np.concatenate([[0], np.cumsum(sb[:M] * np.conj(sb[nfft:]))])
    corr = np.abs(cs[cp:] - cs[:-cp])                 # correlação em janelas de cp amostras
    e = np.concatenate([[0], np.cumsum(np.abs(sb) ** 2)])
    e1 = e[cp:M + 1] - e[:M - cp + 1]                 # energia da janela n..n+cp
    e2 = e[nfft + cp:] - e[nfft:len(sb) - cp + 1]     # energia da janela n+nfft..n+nfft+cp
    r = corr[:len(e1)] / np.sqrt(e1 * e2[:len(e1)] + 1e-30)   # correlação normalizada
    picos, _ = find_peaks(r, height=0.5, distance=nfft // 2)
    return [int(p) for p in picos if p + cp // 2 + nfft <= len(sb)]


def _curtose(v):                                      # mínima quando a janela da FFT está alinhada ao símbolo
    return np.mean(v.real ** 4) / np.mean(v.real ** 2) ** 2 + np.mean(v.imag ** 4) / np.mean(v.imag ** 2) ** 2


def demodular(x, y, fs, portadoras, nfft, cp, n_sc, largura, faixa=None):
    """Subportadoras de entrada e saída, bloco a bloco. A temporização vem só da entrada x.

    faixa: (início, fim) em amostras; se dada, só entram blocos com mais da metade da FFT dentro dela.
    """
    Xb, Yb = [], []                                   # subportadoras por bloco
    for fc in portadoras:
        sx, sy = _isolar(x, fc, fs, largura), _isolar(y, fc, fs, largura)   # portadora isolada na entrada e na saída
        for p in _inicios_simbolos(sx, nfft, cp):     # cada símbolo completo da portadora
            cand = [p + cp + o for o in range(-40, 41) if p + cp + o + nfft <= len(x)]   # ajuste fino de ±40 amostras
            ini = min(cand, key=lambda i: _curtose(_subportadoras(sx, i, nfft, n_sc)))
            if faixa is not None:                     # fração da janela dentro da faixa pedida
                dentro = max(0, min(faixa[1], ini + nfft) - max(faixa[0], ini)) / nfft
                if dentro <= 0.5:
                    continue
            Xb.append(_subportadoras(sx, ini, nfft, n_sc))
            Yb.append(_subportadoras(sy, ini, nfft, n_sc))
    return Xb, Yb


# ---------------- Avaliação ----------------
def avaliar_evm(x, y, simbolos=False, fs=983.04e6, portadoras=(-80e6, -40e6, 0.0, 40e6, 80e6), nfft=32768,
                cp=2304, n_sc=1200, largura=40e6, faixa=None, plotar=True, titulo="PA output", arquivo=None):
    """EVM RMS de y contra a grade 256-QAM e contra a entrada x, com o gráfico das constelações.

    simbolos=False: x e y são sinais OFDM no tempo (padrão: APA_200MHz do OpenDPD, 5 portadoras LTE de 20 MHz).
    simbolos=True: x e y já são subportadoras demoduladas (um vetor, ou uma lista de vetores, um por bloco).
    Devolve um dicionário com os EVMs (%), o piso da entrada contra a grade e o número de blocos usados.
    """
    if simbolos:                                      # subportadoras já fornecidas
        Xb = [np.asarray(x)] if np.ndim(x[0]) == 0 else [np.asarray(v) for v in x]
        Yb = [np.asarray(y)] if np.ndim(y[0]) == 0 else [np.asarray(v) for v in y]
    else:                                             # demodulação OFDM
        Xb, Yb = demodular(np.asarray(x), np.asarray(y), fs, portadoras, nfft, cp, n_sc, largura, faixa)

    e_in = r_in = e_gr = r_gr = e_x = r_x = 0.0       # somas de erro e de referência
    pts_x, pts_y, usados = [], [], 0                  # pontos para o gráfico e blocos usados
    for X, Y in zip(Xb, Yb):
        m = np.abs(X) ** 2 > 0.01 * np.median(np.abs(X) ** 2)   # descarta subportadoras vazias
        X, Y = X[m], Y[m]
        h = correcao_grade(X)                         # fator que leva a entrada para a grade
        if not eh_256qam(X, h):                       # bloco que não é 256-QAM: fora
            continue
        usados += 1
        g = np.vdot(X, Y) / np.vdot(X, X)             # ganho complexo da saída em relação à entrada
        e_in += np.sum(np.abs(Y - g * X) ** 2); r_in += np.sum(np.abs(g * X) ** 2)   # EVM contra a entrada
        vy = Y / g * h; dy = decidir(vy)              # saída na escala da grade e pontos decididos
        e_gr += np.sum(np.abs(vy - dy) ** 2); r_gr += np.sum(np.abs(dy) ** 2)        # EVM contra a grade
        vx = X * h; dx = decidir(vx)                  # entrada na escala da grade
        e_x += np.sum(np.abs(vx - dx) ** 2); r_x += np.sum(np.abs(dx) ** 2)          # piso: entrada contra a grade
        pts_x.append(vx / ESC); pts_y.append(vy / ESC)   # pontos normalizados (potência média 1)
    if usados == 0:
        raise ValueError("nenhum bloco 256-QAM encontrado")

    res = {"evm_grade_pct": float(100 * np.sqrt(e_gr / r_gr)),        # saída contra a grade (decisão direta)
           "evm_entrada_pct": float(100 * np.sqrt(e_in / r_in)),      # saída contra a entrada
           "evm_entrada_vs_grade_pct": float(100 * np.sqrt(e_x / r_x)),   # piso: a própria entrada contra a grade
           "blocos": usados}

    if plotar:                                        # entrada e saída lado a lado, com a grade
        g_n = GRADE / ESC                             # grade normalizada
        fig, axs = plt.subplots(1, 2, figsize=(10, 5.2), sharex=True, sharey=True)
        for ax, pts, cor, tit in ((axs[0], np.concatenate(pts_x), "#7f7f7f",
                                   f"Input\nEVM RMS vs grid: {res['evm_entrada_vs_grade_pct']:.2f} %"),
                                  (axs[1], np.concatenate(pts_y), "#1f5fb8",
                                   f"{titulo}\nEVM RMS: {res['evm_entrada_pct']:.2f} % vs input, {res['evm_grade_pct']:.2f} % vs grid")):
            ax.scatter(pts.real, pts.imag, s=2, lw=0, color=cor, alpha=0.7)          # subportadoras
            ax.scatter(g_n.real, g_n.imag, s=12, marker="+", color="#d62728", lw=0.6)  # grade 256-QAM ideal
            ax.set_xlim(-1.3, 1.3); ax.set_ylim(-1.3, 1.3); ax.set_aspect("equal")
            ax.set_xlabel("I"); ax.set_title(tit, fontsize=10)
        axs[0].set_ylabel("Q")
        fig.tight_layout()
        if arquivo:                                   # grava a figura, se pedido
            fig.savefig(arquivo, dpi=200)
        plt.show()
    return res


# ---------------- Exemplo: APA_200MHz do OpenDPD ----------------
if __name__ == "__main__":
    import urllib.request                             # download do dataset
    from pathlib import Path                          # caminhos
    import pandas as pd                               # leitura dos CSV

    pasta = Path("APA_200MHz"); pasta.mkdir(exist_ok=True)   # pasta local do dataset
    base = "https://raw.githubusercontent.com/lab-emi/OpenDPD/main/datasets/APA_200MHz/"
    partes = ("train", "val", "test")                 # conjuntos, na ordem do registro
    for nome in [f"{p}_{s}.csv" for p in partes for s in ("input", "output")]:
        if not (pasta / nome).exists():               # baixa só o que falta
            urllib.request.urlretrieve(base + nome, pasta / nome)
    ler = lambda n: (lambda v: v[:, 0] + 1j * v[:, 1])(pd.read_csv(pasta / n).to_numpy(dtype=float))   # CSV -> complexo
    x = np.concatenate([ler(f"{p}_input.csv") for p in partes])    # entrada do PA no registro inteiro
    y = np.concatenate([ler(f"{p}_output.csv") for p in partes])   # saída medida do PA no registro inteiro
    n_treino = len(ler("train_input.csv"))            # fim do treino

    r = avaliar_evm(x, y, faixa=(n_treino, len(x)), titulo="Measured PA (APA_200MHz)", arquivo="constelacao_pa_medido.png")
    print(f"blocos 256-QAM usados: {r['blocos']}")
    print(f"EVM da entrada contra a grade (piso): {r['evm_entrada_vs_grade_pct']:.2f} %")
    print(f"EVM da saída contra a entrada:        {r['evm_entrada_pct']:.2f} %")
    print(f"EVM da saída contra a grade:          {r['evm_grade_pct']:.2f} %")
