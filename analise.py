"""Reproduz os resultados do Marco 3 a partir do recorte da tabela 11.

Execute extrair.py antes deste arquivo para reconstruir o CSV do PDF original.
Nenhum detector ou modelo gerador e executado nesta reanalise.
"""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy
from scipy import stats

BASE = Path(__file__).resolve().parent
OUT = BASE / "resultados_marco3"
OUT.mkdir(exist_ok=True)
DETECTORES = ("bert-base-multilingual-cased", "xlm-roberta-large")
GERADORES = (
    "alpaca-lora-30b", "gpt-3.5-turbo", "gpt-4", "llama-65b",
    "opt-66b", "opt-iml-max-1.3b", "text-davinci-003", "vicuna-13b",
)

with (BASE / "dados/resultados_pt.csv").open(encoding="utf-8", newline="") as f:
    registros = list(csv.DictReader(f))
pares = {}
for r in registros:
    chave = r["gerador"], r["detector"]
    if chave in pares or r["idioma_treino"] != "en" or r["idioma_teste"] != "pt":
        raise ValueError(f"Registro duplicado ou fora do recorte: {r}")
    valor = float(r["macro_f1"])
    if not 0 <= valor <= 1:
        raise ValueError("Macro-F1 fora de [0, 1]")
    pares[chave] = valor
if set(pares) != {(g, d) for g in GERADORES for d in DETECTORES}:
    raise ValueError("O recorte deve conter exatamente os oito pares do protocolo")

a, b = (np.array([pares[g, det] for g in GERADORES]) for det in DETECTORES)
d = b - a
n = len(d)
teste = stats.ttest_rel(b, a, alternative="two-sided")
ic = teste.confidence_interval(confidence_level=0.95)
media = float(np.mean(d))
sd = float(np.std(d, ddof=1))
se = sd / np.sqrt(n)
critico = stats.t.ppf(0.975, n - 1)
# Conferencia independente da API do teste por formula e distribuicao t.
assert np.isclose(teste.statistic, media / se, atol=1e-12)
assert np.isclose(teste.pvalue, 2 * stats.t.sf(abs(media / se), n - 1), atol=1e-12)
assert np.allclose([ic.low, ic.high], [media - critico * se, media + critico * se])

positivos, negativos = int(np.sum(d > 0)), int(np.sum(d < 0))
sinais = stats.binomtest(positivos, positivos + negativos, p=0.5, alternative="two-sided")
ordenadas = np.sort(d)
# Intervalo central nao aleatorizado por estatisticas de ordem para a mediana.
# Seleciona o menor intervalo com cobertura de pelo menos 95%.
intervalos = []
for k in range(1, n // 2 + 1):
    cobertura = float(1 - 2 * stats.binom.cdf(k - 1, n, 0.5))
    if cobertura >= 0.95:
        intervalos.append((k, cobertura))
k, cobertura = intervalos[-1]
ic_mediana = [float(ordenadas[k - 1]), float(ordenadas[n - k])]
q1, q3 = np.quantile(d, [0.25, 0.75], method="linear")
limite_sup = float(q3 + 1.5 * (q3 - q1))
limite_inf = float(q1 - 1.5 * (q3 - q1))

def descritiva(x):
    return {"n": len(x), "media": float(np.mean(x)),
            "dp_amostral": float(np.std(x, ddof=1)),
            "mediana": float(np.median(x)), "minimo": float(np.min(x)),
            "maximo": float(np.max(x))}

leave_one_out = [
    {"gerador_retirado": g, "media_restante": float(np.mean(np.delete(d, i)))}
    for i, g in enumerate(GERADORES)
]
resultados = {
    "fonte": "Macko et al. (2023), tabela 11, coluna pt, treino en",
    "diferenca": "XLM-RoBERTa-large menos mBERT",
    "alpha": 0.05, "n_pares": n, "observacoes_excluidas": 0,
    "numero_testes_inferenciais": 2,
    "descritiva": {"mBERT": descritiva(a), "XLM-R": descritiva(b), "diferenca": descritiva(d)},
    "t_pareado_planejado": {"t": float(teste.statistic), "gl": int(teste.df),
        "p_bilateral": float(teste.pvalue), "diferenca_media": media,
        "ic95_diferenca_media": [float(ic.low), float(ic.high)],
        "erro_padrao": float(se), "d_z": media / sd, "rejeitar_H0": bool(teste.pvalue < 0.05)},
    "sinais_alternativa_prevista": {"positivos": positivos, "negativos": negativos,
        "empates": int(np.sum(d == 0)), "p_bilateral": float(sinais.pvalue),
        "mediana": float(np.median(d)), "ic_mediana": ic_mediana,
        "cobertura_ic_mediana": cobertura, "ordens": [k, n - k + 1]},
    "diagnostico_descritivo": {"q1": float(q1), "q3": float(q3),
        "cercas_tukey": [limite_inf, limite_sup],
        "geradores_fora_cercas": [g for g, v in zip(GERADORES, d) if v < limite_inf or v > limite_sup]},
    "analise_exploratoria_leave_one_out": leave_one_out,
    "versoes": {"numpy": np.__version__, "scipy": scipy.__version__, "matplotlib": matplotlib.__version__},
}
(OUT / "resultados.json").write_text(json.dumps(resultados, ensure_ascii=False, indent=2), encoding="utf-8")
with (OUT / "pares.csv").open("w", encoding="utf-8", newline="") as f:
    w = csv.writer(f)
    w.writerow(["gerador", "mBERT", "XLM_RoBERTa_large", "diferenca"])
    w.writerows(zip(GERADORES, a, b, np.round(d, 4)))

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                     "axes.spines.top": False, "axes.spines.right": False})
# Uma figura em pontos mostra todos os pares e o IC da media na mesma escala.
fig, ax = plt.subplots(figsize=(8.0, 3.55))
y = np.arange(n)[::-1] + 1
ax.scatter(d, y, color="#334E68", s=31, zorder=3)
ax.errorbar(media, -0.35, xerr=[[media - ic.low], [ic.high - media]],
            fmt="D", color="#111111", capsize=4, markersize=5, linewidth=1.5)
ax.axvline(0, color="#777777", linewidth=0.9, linestyle="--")
ax.axhline(0.25, color="#D9D9D9", linewidth=0.8)
ax.set_yticks(list(y) + [-0.35], list(GERADORES) + ["Média e IC de 95%"])
ax.set_xlim(-0.16, 0.25)
ax.set_ylim(-1, 8.65)
ax.set_xticks([-0.15, -0.10, -0.05, 0, 0.05, 0.10, 0.15, 0.20, 0.25])
ax.set_xticklabels(["-0,15", "-0,10", "-0,05", "0", "0,05", "0,10", "0,15", "0,20", "0,25"])
ax.set_xlabel("Diferença de macro-F1  (XLM-RoBERTa-large menos mBERT)")
ax.grid(axis="x", color="#EEEEEE", linewidth=0.6)
fig.tight_layout(pad=0.5)
fig.savefig(OUT / "diferencas.png", dpi=220, facecolor="white")
plt.close(fig)

# Versao para a coluna de 3,33 polegadas do template do artigo final.
# Os mesmos dados e IC sao reapresentados; nao ha nova analise inferencial.
with plt.rc_context({"font.size": 7.5}):
    fig, ax = plt.subplots(figsize=(3.33, 3.1))
    ax.scatter(d, y, color="#334E68", s=18, zorder=3)
    ax.errorbar(media, -0.35, xerr=[[media - ic.low], [ic.high - media]],
                fmt="D", color="black", capsize=3, markersize=4, linewidth=1)
    ax.axvline(0, color="#777777", linewidth=0.8, linestyle="--")
    ax.axhline(0.25, color="#D9D9D9", linewidth=0.7)
    ax.set_yticks(list(y) + [-0.35], list(GERADORES) + ["Média e IC 95%"])
    ax.set_xlim(-0.16, 0.25)
    ax.set_ylim(-1, 8.65)
    ax.set_xticks([-0.1, 0, 0.1, 0.2])
    ax.set_xticklabels(["-0,10", "0", "+0,10", "+0,20"])
    ax.set_xlabel("Diferença de macro-F1\n(XLM-RoBERTa-large menos mBERT)")
    ax.grid(axis="x", color="#EEEEEE", linewidth=0.5)
    fig.tight_layout(pad=0.4)
    fig.savefig(OUT / "diferencas_artigo.png", dpi=300, facecolor="white")
    plt.close(fig)

fig, ax = plt.subplots(figsize=(5.0, 3.6))
stats.probplot(d, dist="norm", plot=ax)
ax.set_title("Gráfico quantil-quantil das oito diferenças")
ax.set_xlabel("Quantis teóricos normais")
ax.set_ylabel("Diferença de macro-F1 ordenada")
fig.tight_layout()
fig.savefig(OUT / "diagnostico_qq.png", dpi=180, facecolor="white")
plt.close(fig)
print(json.dumps(resultados, ensure_ascii=False, indent=2))
