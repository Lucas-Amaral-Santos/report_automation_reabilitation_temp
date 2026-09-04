"""
Relatório — Mudanças discrepantes (Agendamentos) | Associação Fluminense de Reabilitação
Requisitos:
  pip install pandas numpy sqlalchemy pymysql weasyprint matplotlib seaborn

Se WeasyPrint reclamar de dependência no Linux, instale pacotes do sistema e tente de novo.

---------------------------------------------------------------------------
NOTA DE RECONSTRUÇÃO (leia antes de rodar)
---------------------------------------------------------------------------
Este arquivo é uma reconstrução. O original foi perdido; o que sobrou foram
duas coisas:
  1) uma versão ANTIGA deste script (janelas de "1 Mês / 3 Meses / 6 Meses"
     como janela DESLIZANTE de dias — WINDOWS_DAYS = {"1 Mês": 30, "3 Meses":
     90, "6 Meses": 180} —, PDF via WeasyPrint, leitura via SQLAlchemy +
     `config_env.DB_URL`/`TABLE_NAME`) — usada aqui como base de
     arquitetura, nomes de coluna e estilo de código;
  2) o HTML gerado pela versão MAIS NOVA do relatório — mesmas 3 janelas
     "1 Mês / 3 Meses / 6 Meses" e mesma ordem/rótulos do script antigo,
     porém agora como BLOCOS DE MESES-CALENDÁRIO COMPLETOS em vez de dias
     corridos (ex.: com corte em 2026-07-31, "3 Meses" compara mai-jul/2026
     com fev-abr/2026, não "os últimos 90 dias") — com badges
     OK/AUMENTO/QUEDA, links de download em CSV, heatmap de taxa de falta,
     e 4 listas de "Top 5" por janela — usado aqui como o formato-alvo da
     saída. A aba aberta por padrão ao carregar a página é sempre "1 Mês".

Ou seja: a arquitetura de carga de dados/PDF é a da versão antiga; a
definição das janelas evoluiu de "dias corridos" para "meses-calendário
completos", mantendo os mesmos 3 rótulos/ordem; o resto do relatório
(tabelas, alertas, heatmap) segue o HTML mais novo.

Pontos que não davam pra confirmar 100% só pelo HTML e ficaram como
suposição razoável (fáceis de ajustar nas constantes abaixo):
  - critério de desempate na ordenação das linhas "OK" dentro de cada
    tabela (usei maior variação absoluta primeiro);
  - se o mínimo de 30 registros do check de Δ% exige só a Base ou Base E
    Atual (usei só a Base, já que o texto original só fala "Δ% só conta
    com ≥ 30", sem citar "Base e Atual" como faz a linha da taxa).
---------------------------------------------------------------------------
"""

from __future__ import annotations

import os
import base64
import io
import unicodedata
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Dict, List, Optional, Tuple, Any

import numpy as np
import pandas as pd
from sqlalchemy import create_engine, text

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

try:
    from config_env import DB_URL, TABLE_NAME
except ImportError:
    # Fallback só para dev local / --demo. Em produção, use sempre config_env.py
    # (NUNCA volte a colar usuário/senha direto neste arquivo).
    DB_URL = os.getenv("DB_URL", "")
    TABLE_NAME = os.getenv("TABLE_NAME", "agendamentos")


# =========================
# CONFIG
# =========================

DATE_COL = "Data"
PATIENT_COL = "Atendido"
PRO_COL = "Profissional"
SECTOR_COL = "Setor"
INSURANCE_COL = "Convênio.1"
SHIFT_COL = "Turno"
ABSENCE_COL = "Falta"

# Limiares de discrepância (ver caixa "Parâmetros de alerta" no HTML)
PCT_ALERT = 0.25            # Δ% >= 25%
ABS_ALERT = np.inf          # Δ absoluto -> desativado
NO_SHOW_PP_ALERT = 10.0     # Δ na taxa de falta >= 10 p.p.

# Mínimo de registros para um check "contar" (evita alerta em amostra pequena)
MIN_REGISTROS_PCT = 30      # check de Δ% (usa a contagem da Base)
MIN_REGISTROS_TAXA = 30     # check de taxa de falta (Base E Atual)

ROWS_PER_TABLE = 15         # tabelas no HTML mostram só o topo; CSV tem tudo
TOP_N_ALERTAS = 5

# Janelas do relatório — mesmos rótulos/ordem do WINDOWS_DAYS do script antigo,
# mas agora como blocos de meses-calendário completos (não dias corridos):
# "N Mês(es)" compara os N meses-calendário completos mais recentes (Atual)
# com os N meses-calendário completos imediatamente anteriores (Base).
WINDOW_MONTHS: Dict[str, int] = {"1 Mês": 1, "3 Meses": 3, "6 Meses": 6}

DIAS_SEMANA_PT = ["segunda", "terça", "quarta", "quinta", "sexta", "sábado", "domingo"]


# =========================
# HELPERS
# =========================

def _norm_text(s: pd.Series) -> pd.Series:
    out = s.astype("string").str.strip().str.lower()
    out = out.replace("", pd.NA)
    return out

def _is_falta(s: pd.Series) -> pd.Series:
    x = s.astype("string").str.strip().str.lower()
    return (x == "falta").astype(int)

def _safe_pct(delta: float, base: float) -> Optional[float]:
    if base is None or base == 0:
        return None
    return float(delta) / float(base)

def _fmt_pct(x: Optional[float]) -> str:
    """Espera fração (0.25 -> '25.0%'). None/NaN -> '—'."""
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "—"
    return f"{x * 100:.1f}%"

def _fmt_pp(x: Optional[float]) -> str:
    """Espera pontos percentuais já multiplicados (ex.: -3.5 -> '-3.5 p.p.')."""
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "—"
    return f"{x:.1f} p.p."

def _fmt_int(x) -> str:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "—"
    return f"{int(round(x)):,}".replace(",", ".")

def _badge(status: str) -> str:
    """status ∈ {'OK', 'AUMENTO', 'QUEDA'} — como no HTML-alvo."""
    cls = {"OK": "badge-ok", "AUMENTO": "badge-up", "QUEDA": "badge-down"}[status]
    return f"<span class='badge {cls}'>{status}</span>"

def _slug_download_name(mes: str, titulo: str) -> str:
    return f"{mes} — {titulo}".replace(" — ", "___").replace(" ", "_") + ".csv"


# =========================
# DATA LOAD (idêntico ao script antigo)
# =========================

def load_data(db_url: str, table: str, min_date: Optional[date] = None) -> pd.DataFrame:
    engine = create_engine(db_url, pool_pre_ping=True)
    cols = [DATE_COL, PATIENT_COL, PRO_COL, SECTOR_COL, INSURANCE_COL, SHIFT_COL, ABSENCE_COL]

    where = f"WHERE `{DATE_COL}` IS NOT NULL"
    params: Dict[str, Any] = {}
    if min_date is not None:
        where += f" AND `{DATE_COL}` >= :min_date"
        params["min_date"] = min_date

    sql = text(f"""
        SELECT {", ".join(f"`{c}`" for c in cols)}
        FROM `{table}`
        {where}
    """)

    with engine.connect() as conn:
        df = pd.read_sql(sql, conn, params=params)

    df[DATE_COL] = pd.to_datetime(df[DATE_COL])

    df["paciente_norm"] = _norm_text(df.get(PATIENT_COL, pd.Series(dtype="string")))
    df["prof_norm"] = _norm_text(df.get(PRO_COL, pd.Series(dtype="string")))
    df["setor_norm"] = _norm_text(df.get(SECTOR_COL, pd.Series(dtype="string")))
    df["convenio_norm"] = _norm_text(df.get(INSURANCE_COL, pd.Series(dtype="string")))
    df["turno_norm"] = _norm_text(df.get(SHIFT_COL, pd.Series(dtype="string")))
    df["is_falta"] = _is_falta(df.get(ABSENCE_COL, pd.Series(dtype="string")))
    return df


# =========================
# JANELAS (calendário — substitui as janelas deslizantes do script antigo)
# =========================

@dataclass
class Janela:
    label: str       # "1 Mês", "3 Meses", "6 Meses" — usado em títulos, KPI, CSV
    id_slug: str      # "1_Mês", "3_Meses", "6_Meses" — usado no id="" das tabelas e no nome do CSV
    tab_slug: str     # "1-mes", "3-meses", "6-meses" — usado no id/data-tab da aba (sem acento)
    base_ini: date
    base_fim: date
    atual_ini: date
    atual_fim: date


def _slugify_tab(label: str) -> str:
    """'1 Mês' -> '1-mes' (sem acento, minúsculo, espaços viram hífen)."""
    ascii_txt = unicodedata.normalize("NFKD", label).encode("ascii", "ignore").decode("ascii")
    return ascii_txt.lower().replace(" ", "-")


def _add_months(y: int, m: int, delta: int) -> Tuple[int, int]:
    total = (y * 12 + (m - 1)) + delta
    return total // 12, total % 12 + 1


def _first_day_shifted(d: date, delta_months: int) -> date:
    y, m = _add_months(d.year, d.month, delta_months)
    return date(y, m, 1)


def month_block_window(asof: date, n_meses: int) -> Tuple[Tuple[date, date], Tuple[date, date]]:
    """
    Bloco de N meses-calendário completos. Ex.: asof=2026-07-31, n=3 ->
    Atual = 2026-05-01..2026-07-31 ; Base = 2026-02-01..2026-04-30.
    Não é janela deslizante de dias (diferença do WINDOWS_DAYS do script antigo).
    """
    atual_fim = asof
    atual_ini = _first_day_shifted(asof, -(n_meses - 1))
    base_fim = atual_ini - timedelta(days=1)
    base_ini = _first_day_shifted(base_fim, -(n_meses - 1))
    return (base_ini, base_fim), (atual_ini, atual_fim)


def compute_janelas(asof: date) -> List[Janela]:
    janelas = []
    for label, n_meses in WINDOW_MONTHS.items():
        (base_ini, base_fim), (atual_ini, atual_fim) = month_block_window(asof, n_meses)
        janelas.append(Janela(
            label=label,
            id_slug=label.replace(" ", "_"),
            tab_slug=_slugify_tab(label),
            base_ini=base_ini, base_fim=base_fim,
            atual_ini=atual_ini, atual_fim=atual_fim,
        ))
    return janelas


def _filter_range(df: pd.DataFrame, start: date, end: date) -> pd.DataFrame:
    d = pd.to_datetime(df[DATE_COL]).dt.date
    return df[(d >= start) & (d <= end)]


# =========================
# CLASSIFICAÇÃO DE DISCREPÂNCIA
# =========================

def classifica_contagem(delta_abs: float, base: float, atual: float) -> str:
    discrepante = abs(delta_abs) >= ABS_ALERT
    pct = _safe_pct(delta_abs, base)
    if pct is not None and base >= MIN_REGISTROS_PCT and abs(pct) >= PCT_ALERT:
        discrepante = True
    if not discrepante:
        return "OK"
    return "AUMENTO" if delta_abs > 0 else "QUEDA"


def classifica_taxa(delta_pp: float, n_base: float, n_atual: float) -> str:
    if n_base >= MIN_REGISTROS_TAXA and n_atual >= MIN_REGISTROS_TAXA and abs(delta_pp) >= NO_SHOW_PP_ALERT:
        return "AUMENTO" if delta_pp > 0 else "QUEDA"
    return "OK"


# =========================
# MÉTRICAS GERAIS DA JANELA (equivalente ao compute_summary antigo)
# =========================

def compute_kpis(df_base: pd.DataFrame, df_atual: pd.DataFrame) -> Dict[str, Any]:
    ag_base, ag_atual = len(df_base), len(df_atual)
    pac_base = df_base["paciente_norm"].nunique(dropna=True)
    pac_atual = df_atual["paciente_norm"].nunique(dropna=True)

    falt_base = int(df_base["is_falta"].sum())
    falt_atual = int(df_atual["is_falta"].sum())
    taxa_base = (falt_base / ag_base) if ag_base else 0.0
    taxa_atual = (falt_atual / ag_atual) if ag_atual else 0.0
    delta_pp = (taxa_atual - taxa_base) * 100

    ag_delta = ag_atual - ag_base
    pac_delta = pac_atual - pac_base

    status_ag = classifica_contagem(ag_delta, ag_base, ag_atual)
    status_taxa = classifica_taxa(delta_pp, ag_base, ag_atual)
    status_geral = status_ag if status_ag != "OK" else status_taxa

    return dict(ag_base=ag_base, ag_atual=ag_atual, ag_delta=ag_delta,
                pac_base=pac_base, pac_atual=pac_atual, pac_delta=pac_delta,
                taxa_base=taxa_base, taxa_atual=taxa_atual, taxa_delta_pp=delta_pp,
                status_geral=status_geral)


# =========================
# TABELAS POR DIMENSÃO (equivalente ao compare_by_dimension antigo)
# =========================

def tabela_contagem(df_base: pd.DataFrame, df_atual: pd.DataFrame, dim_col: str,
                     rotulo: str, metrica: str = "agendamentos") -> pd.DataFrame:
    def agg(d: pd.DataFrame) -> pd.Series:
        g = d.dropna(subset=[dim_col]).groupby(dim_col)
        if metrica == "agendamentos":
            return g.size()
        return g["paciente_norm"].nunique(dropna=True)

    s_base, s_atual = agg(df_base), agg(df_atual)
    tab = pd.concat({"Base": s_base, "Atual": s_atual}, axis=1).fillna(0)
    tab["Base"] = tab["Base"].astype(int)
    tab["Atual"] = tab["Atual"].astype(int)
    tab["_delta"] = tab["Atual"] - tab["Base"]
    tab["_pct"] = [_safe_pct(d, b) for d, b in zip(tab["_delta"], tab["Base"])]
    tab["Status"] = [classifica_contagem(d, b, a) for d, b, a in zip(tab["_delta"], tab["Base"], tab["Atual"])]
    tab = tab.reset_index().rename(columns={dim_col: dim_col})

    tab["_ordem"] = (tab["Status"] == "OK").astype(int)
    tab = tab.sort_values(by=["_ordem", "_delta"],
                           key=lambda s: s.abs() if s.name == "_delta" else s,
                           ascending=[True, False], kind="mergesort")

    disp = pd.DataFrame({
        dim_col: tab[dim_col],
        f"{rotulo} (Base)": tab["Base"].map(_fmt_int),
        f"{rotulo} (Atual)": tab["Atual"].map(_fmt_int),
        "Variação (Δ abs)": tab["_delta"].map(_fmt_int),
        "Variação (Δ %)": [_fmt_pct(p) for p in tab["_pct"]],
        "Status": tab["Status"].map(_badge),
    })
    disp.attrs["raw"] = tab[[dim_col, "Base", "Atual", "_delta", "_pct", "Status"]]
    return disp


def tabela_taxa(df_base: pd.DataFrame, df_atual: pd.DataFrame, dim_col: str) -> pd.DataFrame:
    def agg(d: pd.DataFrame):
        g = d.dropna(subset=[dim_col]).groupby(dim_col)
        n = g.size()
        f = g["is_falta"].sum()
        return n, f

    n_base, f_base = agg(df_base)
    n_atual, f_atual = agg(df_atual)
    idx = n_base.index.union(n_atual.index)
    n_base, f_base = n_base.reindex(idx, fill_value=0), f_base.reindex(idx, fill_value=0)
    n_atual, f_atual = n_atual.reindex(idx, fill_value=0), f_atual.reindex(idx, fill_value=0)

    taxa_base = np.where(n_base > 0, f_base / n_base, 0.0)
    taxa_atual = np.where(n_atual > 0, f_atual / n_atual, 0.0)
    delta_pp = (taxa_atual - taxa_base) * 100
    status = [classifica_taxa(dp, nb, na) for dp, nb, na in zip(delta_pp, n_base, n_atual)]

    tab = pd.DataFrame({dim_col: idx, "Agendamentos (Base)": n_base.values,
                         "Agendamentos (Atual)": n_atual.values,
                         "_taxa_base": taxa_base, "_taxa_atual": taxa_atual,
                         "_delta_pp": delta_pp, "Status": status})
    tab["_ordem"] = (tab["Status"] == "OK").astype(int)
    tab = tab.sort_values(by=["_ordem", "_delta_pp"],
                           key=lambda s: s.abs() if s.name == "_delta_pp" else s,
                           ascending=[True, False], kind="mergesort")

    disp = pd.DataFrame({
        dim_col: tab[dim_col],
        "Agendamentos (Base)": tab["Agendamentos (Base)"].map(_fmt_int),
        "Agendamentos (Atual)": tab["Agendamentos (Atual)"].map(_fmt_int),
        "Taxa de falta (Base)": [f"{v*100:.1f}%" for v in tab["_taxa_base"]],
        "Taxa de falta (Atual)": [f"{v*100:.1f}%" for v in tab["_taxa_atual"]],
        # cabeçalho mantido genérico ("Δ abs") de propósito, para bater com o HTML-alvo
        "Variação (Δ abs)": tab["_delta_pp"].map(_fmt_pp),
        "Status": tab["Status"].map(_badge),
    })
    disp.attrs["raw"] = tab[[dim_col, "Agendamentos (Base)", "Agendamentos (Atual)",
                              "_taxa_base", "_taxa_atual", "_delta_pp", "Status"]]
    return disp


def tabela_profissional(df_base: pd.DataFrame, df_atual: pd.DataFrame) -> pd.DataFrame:
    def agg(d: pd.DataFrame):
        g = d.dropna(subset=[PRO_COL]).groupby(PRO_COL)
        n = g.size()
        f = g["is_falta"].sum()
        turno = g[SHIFT_COL].apply(lambda s: " / ".join(sorted(set(s.dropna().astype(str)))))
        setor = g[SECTOR_COL].apply(lambda s: " / ".join(sorted(set(s.dropna().astype(str)))))
        return n, f, turno, setor

    n_base, f_base, turno_base, setor_base = agg(df_base)
    n_atual, f_atual, turno_atual, setor_atual = agg(df_atual)
    idx = n_base.index.union(n_atual.index)
    n_base, f_base = n_base.reindex(idx, fill_value=0), f_base.reindex(idx, fill_value=0)
    n_atual, f_atual = n_atual.reindex(idx, fill_value=0), f_atual.reindex(idx, fill_value=0)
    turno = turno_atual.reindex(idx).fillna(turno_base.reindex(idx))
    setor = setor_atual.reindex(idx).fillna(setor_base.reindex(idx))

    delta_ag = n_atual - n_base
    taxa_base = np.where(n_base > 0, f_base / n_base, 0.0)
    taxa_atual = np.where(n_atual > 0, f_atual / n_atual, 0.0)
    delta_pp = (taxa_atual - taxa_base) * 100

    status_ag = [classifica_contagem(d, b, a) for d, b, a in zip(delta_ag, n_base, n_atual)]
    status_taxa = [classifica_taxa(dp, nb, na) for dp, nb, na in zip(delta_pp, n_base, n_atual)]

    tab = pd.DataFrame({
        PRO_COL: idx, "Turno": turno.values, "Setor": setor.values,
        "Base": n_base.values, "Atual": n_atual.values, "_delta": delta_ag.values,
        "Status": status_ag, "_taxa_base": taxa_base, "_taxa_atual": taxa_atual,
        "_delta_pp": delta_pp, "Status taxa": status_taxa,
    })
    tab["_pct"] = [_safe_pct(d, b) for d, b in zip(tab["_delta"], tab["Base"])]
    tab["_discrepante"] = (tab["Status"] != "OK") | (tab["Status taxa"] != "OK")
    tab = tab.sort_values(by=["_discrepante", "_delta"],
                           key=lambda s: s.abs() if s.name == "_delta" else s,
                           ascending=[False, False], kind="mergesort")

    disp = pd.DataFrame({
        "Profissional": tab[PRO_COL],
        "Turno": tab["Turno"],
        "Setor": tab["Setor"],
        "Agendamentos (Base)": tab["Base"].map(_fmt_int),
        "Agendamentos (Atual)": tab["Atual"].map(_fmt_int),
        "Variação agendamentos (Δ abs)": tab["_delta"].map(_fmt_int),
        "Variação agendamentos (Δ %)": [_fmt_pct(p) for p in tab["_pct"]],
        "Status agendamentos": tab["Status"].map(_badge),
        "Taxa de falta (Base)": [f"{v*100:.1f}%" for v in tab["_taxa_base"]],
        "Taxa de falta (Atual)": [f"{v*100:.1f}%" for v in tab["_taxa_atual"]],
        "Variação taxa (Δ p.p.)": tab["_delta_pp"].map(_fmt_pp),
        "Status taxa": tab["Status taxa"].map(_badge),
    })
    disp.attrs["raw"] = tab[[PRO_COL, "Base", "Atual", "_delta", "_pct", "Status",
                              "_taxa_base", "_taxa_atual", "_delta_pp", "Status taxa"]]
    return disp


# =========================
# TOP 5 (geral + 3 focados) — equivalente ao extract_top_alerts antigo,
# adaptado para as 4 listas do HTML-alvo
# =========================

def top5_focados(raw_turno_ag, raw_conv_ag, raw_setor_ag,
                  raw_conv_pac, raw_setor_pac, raw_conv_taxa) -> Tuple[List[str], List[str], List[str]]:
    # 🔴 maiores aumentos de taxa de falta (só Convênio — não existe tabela de taxa por Setor)
    d = raw_conv_taxa.rename(columns={raw_conv_taxa.columns[0]: "nome"})
    aumentos_taxa = d[d["_delta_pp"] > 0].sort_values("_delta_pp", ascending=False).head(TOP_N_ALERTAS)
    itens_taxa = [f"{r['nome']} — aumento de {_fmt_pp(r['_delta_pp'])}." for _, r in aumentos_taxa.iterrows()]

    # 🔵 maiores quedas de pacientes únicos (Convênio + Setor)
    partes = [raw.rename(columns={raw.columns[0]: "nome"})[["nome", "_delta"]]
              for raw in (raw_conv_pac, raw_setor_pac)]
    quedas_pac = pd.concat(partes)
    quedas_pac = quedas_pac[quedas_pac["_delta"] < 0].sort_values("_delta").head(TOP_N_ALERTAS)
    itens_pac = [f"{r['nome']} — queda de {_fmt_int(abs(r['_delta']))} pacientes." for _, r in quedas_pac.iterrows()]

    # 🟠 maiores quedas de agendamentos (Turno + Convênio + Setor)
    partes = [raw.rename(columns={raw.columns[0]: "nome"})[["nome", "_delta"]]
              for raw in (raw_turno_ag, raw_conv_ag, raw_setor_ag)]
    quedas_ag = pd.concat(partes)
    quedas_ag = quedas_ag[quedas_ag["_delta"] < 0].sort_values("_delta").head(TOP_N_ALERTAS)
    itens_ag = [f"{r['nome']} — queda de {_fmt_int(abs(r['_delta']))} agendamentos." for _, r in quedas_ag.iterrows()]

    return itens_taxa, itens_pac, itens_ag


def top5_geral(tabelas_raw: List[Tuple[str, Optional[str], pd.DataFrame, str]]) -> List[str]:
    """'Top 5 alertas desta janela': todas as linhas discrepantes de todas
    as dimensões/métricas, ordenadas pela magnitude do desvio."""
    linhas = []
    for dimensao, metrica, raw, tipo in tabelas_raw:
        col_nome = raw.columns[0]
        disc = raw[raw["Status"] != "OK"]
        if tipo == "contagem":
            for _, r in disc.iterrows():
                pct = r["_pct"]
                score = abs(pct) if pct is not None and not pd.isna(pct) else 0.0
                texto = (f"{dimensao} '{r[col_nome]}' — {metrica}: {_fmt_int(r['Base'])} → {_fmt_int(r['Atual'])} "
                         f"(Δ {_fmt_int(r['_delta'])}, {_fmt_pct(pct)}).")
                linhas.append((score, texto))
        else:
            for _, r in disc.iterrows():
                score = abs(r["_delta_pp"])
                texto = (f"{dimensao} '{r[col_nome]}' — Taxa de falta mudou de "
                         f"{r['_taxa_base'] * 100:.1f}% para {r['_taxa_atual'] * 100:.1f}% "
                         f"(Δ {_fmt_pp(r['_delta_pp'])}).")
                linhas.append((score, texto))
    linhas.sort(key=lambda t: t[0], reverse=True)
    out = [t for _, t in linhas[:TOP_N_ALERTAS]]
    return out or ["Nenhuma discrepância relevante encontrada nesta janela com os limiares atuais."]


# =========================
# HEATMAP
# =========================

def gerar_heatmap_b64(df_atual: pd.DataFrame) -> str:
    df = df_atual.copy()
    df["_dia_semana"] = pd.to_datetime(df[DATE_COL]).dt.dayofweek.map(dict(enumerate(DIAS_SEMANA_PT)))
    pivot = df.pivot_table(index=SHIFT_COL, columns="_dia_semana", values="is_falta", aggfunc="mean")
    pivot = pivot.reindex(columns=[d for d in DIAS_SEMANA_PT if d in pivot.columns])

    fig, ax = plt.subplots(figsize=(7.6, 3.4))
    sns.heatmap(pivot * 100, annot=True, fmt=".0f", cmap="RdYlGn_r",
                cbar_kws={"label": "Taxa de falta (%)"}, ax=ax, linewidths=0.5)
    ax.set_xlabel("")
    ax.set_ylabel("")
    fig.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=140)
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode("ascii")


# =========================
# TABELA HTML + DOWNLOAD CSV (base64, BOM utf-8)
# =========================

def df_to_table_html(df_display: pd.DataFrame, table_id: str, max_rows: int = ROWS_PER_TABLE) -> str:
    html = df_display.head(max_rows).to_html(index=False, classes=["table"], border=0,
                                              table_id=table_id, escape=False)
    return html.replace(' border="0"', "")


def csv_data_uri(df_display: pd.DataFrame) -> str:
    df_csv = df_display.copy()
    for col in df_csv.columns:
        if df_csv[col].astype(str).str.contains("<span").any():
            df_csv[col] = df_csv[col].astype(str).str.extract(r">(\w+)<")[0]
    buf = io.StringIO()
    df_csv.to_csv(buf, index=False)
    csv_bytes = ("﻿" + buf.getvalue()).encode("utf-8")
    return "data:text/csv;base64," + base64.b64encode(csv_bytes).decode("ascii")


def render_secao_tabela(mes: str, titulo: str, df_display: pd.DataFrame, table_id: str) -> str:
    total = len(df_display)
    n_show = min(ROWS_PER_TABLE, total)
    return f"""<div class='section'><h3>{titulo}</h3>
      <div class="tablehead">
        <div>
          <div class="tabletitle">{mes} — {titulo}</div>
          <div class="tabledesc muted">Mostrando {n_show} de {total} linhas
            (download contém tudo).</div>
        </div>
        <a class="dlbtn" download="{_slug_download_name(mes, titulo)}"
           href="{csv_data_uri(df_display)}">Baixar Excel (CSV)</a>
      </div>
      {df_to_table_html(df_display, table_id)}
    </div>"""


# =========================
# CSS / JS (abas funcionais no navegador; @media print mostra tudo no PDF)
# =========================

CSS = """
      body { font-family: Inter, Arial, sans-serif; margin: 26px; color: #111; line-height: 1.35; }
      h1 { margin: 0 0 6px 0; font-size: 24px; }
      h2 { margin-top: 28px; font-size: 18px; }
      h3 { margin-top: 14px; font-size: 15px; }
      ul { margin: 8px 0 0 18px; padding: 0; }
      li { margin: 6px 0; }
      .muted { color: #555; font-size: 13px; }
      .note { background: #f7f7f9; border: 1px solid #eee; padding: 12px;
               border-radius: 12px; margin-top: 12px; }
      .kpi { display:flex; gap: 12px; flex-wrap: wrap; margin-top: 10px; }
      .kpi .box { border:1px solid #eee; border-radius: 12px; padding: 10px 12px;
                   min-width: 260px; background: #fff; }
      .kpi .title { font-size: 12px; color:#555; margin-bottom: 6px; }
      .badge { display:inline-block; padding:3px 10px; border-radius:999px;
                font-size:12px; font-weight:700; }
      .badge-alert { background:#ffe6e6; color:#8a1212; border:1px solid #ffc9c9; }
      .badge-ok    { background:#e8f6ea; color:#116a24; border:1px solid #ccead3; }
      .badge-up    { background:#e6f0ff; color:#1a4fad; border:1px solid #b3cdf7; }
      .badge-down  { background:#fff8e1; color:#7a5c00; border:1px solid #ffe082; }
      table.table { border-collapse: collapse; width: 100%; margin-top: 10px; }
      table.table th, table.table td { border-bottom: 1px solid #eee; padding: 9px;
                                        text-align:left; font-size: 13px; vertical-align: top; }
      table.table th { background: #fafafa; font-weight: 700; }
      .section { border:1px solid #eee; border-radius: 14px; padding: 14px;
                  margin-top: 12px; background:#fff; }
      .two { display:grid; grid-template-columns: 1fr 1fr; gap: 14px; }
      @media (max-width: 900px) { .two { grid-template-columns: 1fr; } }
      .legend { font-size: 12px; color:#444; margin-top: 8px; }
      .hr { height:1px; background:#eee; margin: 20px 0; }
      code { background:#f2f2f2; padding:2px 6px; border-radius:8px; }
      .alertbox { background:#fff7e6; border:1px solid #ffe1a6;
                   border-radius: 14px; padding: 12px; }
      .alertbox h4 { margin: 0 0 6px 0; font-size: 14px; }
      .pagebreak { page-break-before: always; }
      .tabs { display:flex; gap: 8px; flex-wrap: wrap; margin-top: 14px; }
      .tabbtn { border: 1px solid #e6e6e6; background: #fafafa; padding: 8px 12px;
                 border-radius: 12px; cursor: pointer; font-size: 13px;
                 font-weight: 700; color: #222; }
      .tabbtn.active { background: #111; color: #fff; border-color: #111; }
      .tabpanel { display: none; margin-top: 14px; }
      .tabpanel.active { display: block; }
      @media print {
        .tabs { display:none; }
        .tabpanel { display:block; }
      }
      .tablehead { display:flex; align-items:flex-start; justify-content:space-between;
                    gap:12px; margin-top: 10px; }
      .tabletitle { font-weight: 800; font-size: 13px; margin-bottom: 2px; }
      .dlbtn { border: 1px solid #e6e6e6; background: #111; color: #fff;
                padding: 8px 12px; border-radius: 12px; text-decoration: none;
                font-size: 13px; font-weight: 800; white-space: nowrap; }
      .dlbtn:hover { opacity: 0.9; }
"""

def build_js(default_tab_slug: str) -> str:
    # A aba padrão é sempre a primeira janela ("1 Mês"), igual ao HTML-modelo
    # (que abre 'tab-1-mes' fixo — diferente do formato por mês-calendário,
    # que abria a última aba dinamicamente).
    return f"""
      function openTab(tabId) {{
        document.querySelectorAll('.tabpanel').forEach(p => p.classList.remove('active'));
        document.querySelectorAll('.tabbtn').forEach(b => b.classList.remove('active'));
        var panel = document.getElementById(tabId);
        if (panel) panel.classList.add('active');
        var btn = document.querySelector("[data-tab='" + tabId + "']");
        if (btn) btn.classList.add('active');
      }}
      window.addEventListener('DOMContentLoaded', function() {{ openTab('tab-{default_tab_slug}'); }});
"""


def render_kpi_box(j: Janela, k: Dict[str, Any]) -> str:
    return f"""
          <div class='box'>
            <div class='title'>{j.label} • {_badge(k['status_geral'])}</div>
            <div class='muted'>
              Base: <b>{j.base_ini}</b>→<b>{j.base_fim}</b><br/>
              Atual: <b>{j.atual_ini}</b>→<b>{j.atual_fim}</b>
            </div>
            <div class='legend'><b>Agendamentos:</b>
              {_fmt_int(k['ag_base'])} → {_fmt_int(k['ag_atual'])}
              (Δ {_fmt_int(k['ag_delta'])}, {_fmt_pct(_safe_pct(k['ag_delta'], k['ag_base']))})
            </div>
            <div class='legend'><b>Pacientes:</b>
              {_fmt_int(k['pac_base'])} →
              {_fmt_int(k['pac_atual'])}
              (Δ {_fmt_int(k['pac_delta'])},
               {_fmt_pct(_safe_pct(k['pac_delta'], k['pac_base']))})
            </div>
            <div class='legend'><b>Taxa de falta:</b>
              {k['taxa_base']*100:.1f}% → {k['taxa_atual']*100:.1f}%
              (Δ {_fmt_pp(k['taxa_delta_pp'])})
            </div>
          </div>
        """


def render_report(df: pd.DataFrame, asof: date) -> str:
    janelas = compute_janelas(asof)

    kpi_boxes, tab_buttons, tabpanels = [], [], []

    for j in janelas:
        df_base = _filter_range(df, j.base_ini, j.base_fim)
        df_atual = _filter_range(df, j.atual_ini, j.atual_fim)

        kpis = compute_kpis(df_base, df_atual)
        kpi_boxes.append(render_kpi_box(j, kpis))

        turno_ag = tabela_contagem(df_base, df_atual, SHIFT_COL, "Agendamentos")
        conv_ag = tabela_contagem(df_base, df_atual, INSURANCE_COL, "Agendamentos")
        conv_pac = tabela_contagem(df_base, df_atual, INSURANCE_COL, "Pacientes", metrica="pacientes")
        conv_taxa = tabela_taxa(df_base, df_atual, INSURANCE_COL)
        setor_ag = tabela_contagem(df_base, df_atual, SECTOR_COL, "Agendamentos")
        setor_pac = tabela_contagem(df_base, df_atual, SECTOR_COL, "Pacientes", metrica="pacientes")
        pro = tabela_profissional(df_base, df_atual)

        itens_taxa, itens_pac, itens_ag = top5_focados(
            turno_ag.attrs["raw"], conv_ag.attrs["raw"], setor_ag.attrs["raw"],
            conv_pac.attrs["raw"], setor_pac.attrs["raw"], conv_taxa.attrs["raw"])

        raw_pro = pro.attrs["raw"]
        raw_pro_ag = raw_pro.drop(columns=["Status taxa"])  # já com Base/Atual/_delta/_pct/Status
        raw_pro_taxa = raw_pro.drop(columns=["Status"]).rename(columns={"Status taxa": "Status"})

        tabelas_raw = [
            ("Turno", "Agendamentos", turno_ag.attrs["raw"], "contagem"),
            ("Convênio", "Agendamentos", conv_ag.attrs["raw"], "contagem"),
            ("Convênio", "Pacientes", conv_pac.attrs["raw"], "contagem"),
            ("Setor", "Agendamentos", setor_ag.attrs["raw"], "contagem"),
            ("Setor", "Pacientes", setor_pac.attrs["raw"], "contagem"),
            ("Convênio", None, conv_taxa.attrs["raw"], "taxa"),
            ("Profissional", "Agendamentos", raw_pro_ag, "contagem"),
            ("Profissional", None, raw_pro_taxa, "taxa"),
        ]
        alertas_gerais = top5_geral(tabelas_raw)

        def bloco(itens, vazio):
            if not itens or itens == ["Nenhuma discrepância relevante encontrada nesta janela com os limiares atuais."]:
                return f"<div class='muted'>{vazio}</div>" if not itens else "<ul>" + "".join(f"<li>{i}</li>" for i in itens) + "</ul>"
            return "<ul>" + "".join(f"<li>{i}</li>" for i in itens) + "</ul>"

        heatmap_b64 = gerar_heatmap_b64(df_atual)

        tabpanel = f"""<div class='tabpanel' id='tab-{j.tab_slug}'>
<h3>Detalhamento — {j.label}</h3>
<div class='muted'>Base: <b>{j.base_ini}</b>→<b>{j.base_fim}</b> • Atual: <b>{j.atual_ini}</b>→<b>{j.atual_fim}</b></div>
<div class='section alertbox'><h4>Top 5 alertas desta janela</h4>{bloco(alertas_gerais, "Nenhum alerta nesta janela.")}</div>
<div class='section'>
<h4>🔴 Top 5 — Maiores aumentos de taxa de falta</h4>
{bloco(itens_taxa, "Nenhum aumento relevante de taxa de falta.")}
</div>
<div class='section'>
<h4>🔵 Top 5 — Maiores quedas de pacientes únicos</h4>
{bloco(itens_pac, "Nenhuma queda relevante de pacientes.")}
</div>
<div class='section'>
<h4>🟠 Top 5 — Maiores quedas de agendamentos</h4>
{bloco(itens_ag, "Nenhuma queda relevante de agendamentos.")}
</div>
<div class='two'>
{render_secao_tabela(j.label, "Agendamentos por Turno", turno_ag, f"turno_{j.id_slug}")}
{render_secao_tabela(j.label, "Convênio — Agendamentos", conv_ag, f"conv_ag_{j.id_slug}")}
</div>
<div class='two'>
{render_secao_tabela(j.label, "Setor — Agendamentos", setor_ag, f"setor_ag_{j.id_slug}")}
{render_secao_tabela(j.label, "Setor — Pacientes", setor_pac, f"setor_pac_{j.id_slug}")}
</div>
<div class='two'>
{render_secao_tabela(j.label, "Convênio — Pacientes", conv_pac, f"conv_pac_{j.id_slug}")}
{render_secao_tabela(j.label, "Convênio — Taxa de falta", conv_taxa, f"conv_taxa_{j.id_slug}")}
</div>
{render_secao_tabela(j.label, "Por Profissional — Agendamentos e Taxa de falta", pro, f"pro_{j.id_slug}")}
<div class='section'><h3>Heatmap — Taxa de falta por Turno e Dia da semana (janela atual)</h3><div class='muted'>Ajuda a identificar padrões recorrentes de falta por dia e turno.</div><img src='data:image/png;base64,{heatmap_b64}' style='max-width:50%; border-radius:12px; border:1px solid #eee;'/></div>
</div>"""
        tabpanels.append(tabpanel)
        tab_buttons.append(f"<button class='tabbtn' data-tab='tab-{j.tab_slug}' onclick=\"openTab('tab-{j.tab_slug}')\">{j.label}</button>")

    abs_txt = "∞ (desativado)" if ABS_ALERT == np.inf else _fmt_int(ABS_ALERT)
    js = build_js(janelas[0].tab_slug if janelas else "1-mes")

    html = f"""<!doctype html><html><head><meta charset='utf-8'>
    <style>{CSS}    </style>

    <script>{js}    </script>
    </head><body>
<h1>Relatório — Mudanças discrepantes (Agendamentos)</h1>
<div class='muted'>Data de referência (corte): <b>{asof.isoformat()}</b>.</div>

      <div class='note'>
      <b>Parâmetros de alerta</b><br/>
        • <b>Discrepante se: (AUMENTO ou QUEDA)</b><br/>
        ---<code style="color: #8a1212;">Δ% ≥ {PCT_ALERT*100:.0f}%</code> ou <br/>
        ---<code style="color: #8a1212;">Δ abs ≥ {abs_txt}</code> ou <br/>
        ---<code style="color: #8a1212;">Δ taxa de falta ≥ {NO_SHOW_PP_ALERT:.0f} p.p.</code>.<br/>
        • <b>Mínimo de registros:</b> <br/>
        --- Δ% só conta com <span style="color: #8a1212;">≥ {MIN_REGISTROS_PCT}</span> e <br/>
        --- taxa só conta com <span style="color: #8a1212;">≥ {MIN_REGISTROS_TAXA} agendamentos</span> (Base e Atual).<br/>
      </div>

<h2>Resumo executivo por janela</h2>
<div class='kpi'>
{''.join(kpi_boxes)}</div>
<div class='hr'></div>
<h2>Detalhamento</h2>
<div class='tabs'>
{''.join(tab_buttons)}
</div>
{''.join(tabpanels)}
</body></html>"""
    return html


# =========================
# PDF (idêntico ao script antigo)
# =========================

def html_to_pdf(html_str: str, pdf_path: str) -> None:
    """Converte HTML para PDF usando WeasyPrint."""
    try:
        from weasyprint import HTML
    except Exception as e:
        raise RuntimeError("WeasyPrint não está disponível. Rode: pip install weasyprint") from e
    HTML(string=html_str, base_url=os.getcwd()).write_pdf(pdf_path)


# =========================
# RUN
# =========================

def run_report(*, asof: date, make_pdf: bool = True) -> Dict[str, str]:
    # Base da maior janela configurada (hoje, "6 Meses") define o quanto de
    # histórico precisamos puxar do banco.
    maior_janela = max(WINDOW_MONTHS.values())
    (min_date, _), _ = month_block_window(asof, maior_janela)
    df = load_data(DB_URL, TABLE_NAME, min_date=min_date)

    html = render_report(df, asof)

    out_dir = os.getenv("OUT_DIR", ".")
    os.makedirs(out_dir, exist_ok=True)

    html_path = os.path.join(out_dir, f"relatorio_discrepancias_{asof.isoformat()}.html")
    with open(html_path, "w", encoding="utf-8") as f:
        f.write(html)

    result = {"html": html_path}
    if make_pdf:
        pdf_path = os.path.join(out_dir, f"relatorio_discrepancias_{asof.isoformat()}.pdf")
        html_to_pdf(html, pdf_path)
        result["pdf"] = pdf_path
    return result


def _gerar_dados_demo(asof: date, n_linhas: int = 60000, seed: int = 42) -> pd.DataFrame:
    """Só para testar o script sem acesso ao MySQL (USE_DEMO_DATA=True)."""
    rng = np.random.default_rng(seed)
    convenios = ["particular", "unimed", "bradesco saúde", "sus", "amil", "petrobrás", "cassi"]
    setores = ["fisioterapia geral", "pilates", "rpg", "psicologia", "fonoaudiologia", "eletroterapia"]
    turnos = ["manhã", "tarde", "noite"]
    profissionais = [f"profissional {i:02d}" for i in range(1, 41)]

    ini = pd.Timestamp(asof) - pd.DateOffset(months=13)
    fim = pd.Timestamp(asof)
    datas = pd.to_datetime(rng.integers(ini.value // 10**9, fim.value // 10**9, size=n_linhas), unit="s")

    df = pd.DataFrame({
        DATE_COL: datas,
        INSURANCE_COL: rng.choice(convenios, n_linhas),
        SECTOR_COL: rng.choice(setores, n_linhas),
        SHIFT_COL: rng.choice(turnos, n_linhas),
        PRO_COL: rng.choice(profissionais, n_linhas),
        PATIENT_COL: [f"paciente {i}" for i in rng.integers(0, 4000, n_linhas)],
    })
    df[ABSENCE_COL] = np.where(rng.random(n_linhas) < 0.30, "Falta", "Compareceu")

    df["paciente_norm"] = _norm_text(df[PATIENT_COL])
    df["prof_norm"] = _norm_text(df[PRO_COL])
    df["setor_norm"] = _norm_text(df[SECTOR_COL])
    df["convenio_norm"] = _norm_text(df[INSURANCE_COL])
    df["turno_norm"] = _norm_text(df[SHIFT_COL])
    df["is_falta"] = _is_falta(df[ABSENCE_COL])
    return df


# =========================
# CONFIGURE AQUI (SEM INPUT)
# =========================
if __name__ == "__main__":

    ASOF = date(2026, 8, 31)
    USE_DEMO_DATA = False   # True = gera com dados sintéticos, sem precisar do MySQL (só para testar o script)

    if USE_DEMO_DATA:
        df_demo = _gerar_dados_demo(ASOF)
        html_demo = render_report(df_demo, ASOF)
        out_path = f"relatorio_discrepancias_{ASOF.isoformat()}_demo.html"
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(html_demo)
        print(f"OK (demo, sem banco)! HTML: {out_path}")
    else:
        paths = run_report(asof=ASOF, make_pdf=False)
        print(f"OK! HTML: {paths['html']}")
        print(f"OK! PDF:  {paths.get('pdf', '—')}")