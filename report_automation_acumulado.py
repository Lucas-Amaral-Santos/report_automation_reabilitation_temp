"""
Relatório — Mudanças discrepantes (Agendamentos) | Associação Fluminense de Reabilitação
✅ Gera HTML + PDF (WeasyPrint)

Versão 3 — abas por mês corrido em vez de janelas 1/3/6 meses:
  1. Abas agora são meses do calendário (JAN, FEV, MAR, ...), cada uma comparando
     aquele mês contra o mês imediatamente anterior (janela fixa de 1 mês, âncora móvel).
  2. run_report recebe `n_calendar_months` (quantos meses corridos gerar, terminando
     no mês de `asof`) em vez de `windows_months`.
  3. Nova função `_last_n_calendar_months` calcula os pares (label, asof_do_mes).
  4. render_report monta as abas dinamicamente a partir das chaves de `windows`.

Versão 2 — correções em relação a main.py:
  1. Janelas alinhadas ao calendário (meses exatos via relativedelta, não timedelta fixo)
     → Período "1 Mês" com ASOF=2026-04-30 agora cobre Abr exato vs Mar exato.
  2. Filtro de taxa de falta usa contagem de agendamentos (n), não a taxa em si (0–1)
     → bug crítico: everywhere_for_rate comparava 0.15 >= 30, sempre falso.
  3. compare_by_dimension expõe n_base/n_cur para uso consistente nos filtros.
  4. extract_clinical_rankings aplica filtro de mínimo de registros.
  5. run_report recebe abs_alert, no_show_pp_alert e windows_months como parâmetros.
  6. Imports limpos: seaborn, json e duplicatas removidos.

Requisitos:
  pip install pandas sqlalchemy pymysql weasyprint python-dateutil
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Dict, Tuple, Optional, List, Any
import numpy as np
import pandas as pd
import html as _html
import base64 as _base64
from dateutil.relativedelta import relativedelta
from sqlalchemy import create_engine, text
from config_env import DB_URL, TABLE_NAME
import matplotlib.pyplot as plt
import io
import base64

# =========================
# CONFIG
# =========================

DATE_COL     = "Data"
PATIENT_COL  = "Atendido"
PRO_COL      = "Profissional"
SECTOR_COL   = "Setor"
INSURANCE_COL = "Convênio.1"
SHIFT_COL    = "Turno"
ABSENCE_COL  = "Falta"

# Mínimos para evitar discrepância em amostras pequenas
MIN_REGISTROS_PARA_PERCENTUAL = 30
MIN_REGISTROS_PARA_TAXA       = 30

# Thresholds — sobrescritos por run_report; definidos aqui só como fallback
PCT_ALERT        = 0.25
ABS_ALERT        = np.inf
NO_SHOW_PP_ALERT = 0.10

MESES_PT = ["JAN", "FEV", "MAR", "ABR", "MAI", "JUN",
            "JUL", "AGO", "SET", "OUT", "NOV", "DEZ"]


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
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "—"
    return f"{x*100:.1f}%"

def _fmt_pp(x: Optional[float]) -> str:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "—"
    return f"{x*100:.1f} p.p."

def _fmt_int(x) -> str:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "—"
    return f"{int(x):,}".replace(",", ".")

def _badge(flag: bool) -> str:
    cls = "badge badge-alert" if flag else "badge badge-ok"
    txt = "DISCREPANTE" if flag else "OK"
    return f"<span class='{cls}'>{txt}</span>"

def _badge_dir(status: str) -> str:
    s = str(status).strip().upper()
    if s == "AUMENTO":
        return "<span class='badge badge-up'>AUMENTO</span>"
    if s == "QUEDA":
        return "<span class='badge badge-down'>QUEDA</span>"
    return "<span class='badge badge-ok'>OK</span>"


# =========================
# DATA LOAD
# =========================

def load_data(db_url: str, table: str, min_date: date) -> pd.DataFrame:
    engine = create_engine(db_url, pool_pre_ping=True)
    cols = [DATE_COL, PATIENT_COL, PRO_COL, SECTOR_COL, INSURANCE_COL, SHIFT_COL, ABSENCE_COL]

    sql = text(f"""
        SELECT {", ".join([f"`{c}`" for c in cols])}
        FROM `{table}`
        WHERE `{DATE_COL}` IS NOT NULL
          AND `{DATE_COL}` >= :min_date
    """)

    with engine.connect() as conn:
        df = pd.read_sql(sql, conn, params={"min_date": min_date})

    df[DATE_COL] = pd.to_datetime(df[DATE_COL]).dt.date

    df["paciente_norm"] = _norm_text(df.get(PATIENT_COL,  pd.Series(dtype="string")))
    df["prof_norm"]     = _norm_text(df.get(PRO_COL,      pd.Series(dtype="string")))
    df["setor_norm"]    = _norm_text(df.get(SECTOR_COL,   pd.Series(dtype="string")))
    df["convenio_norm"] = _norm_text(df.get(INSURANCE_COL, pd.Series(dtype="string")))
    df["turno_norm"]    = _norm_text(df.get(SHIFT_COL,    pd.Series(dtype="string")))
    df["is_falta"]      = _is_falta(df.get(ABSENCE_COL,   pd.Series(dtype="string")))
    return df


# =========================
# CALENDÁRIO DE MESES
# =========================

def _last_n_calendar_months(asof: date, n: int) -> List[Tuple[str, date]]:
    """
    Retorna [(label, asof_do_mes), ...] do mais antigo para o mais recente,
    cobrindo os últimos `n` meses corridos até o mês de `asof`.

    Cada `asof_do_mes` é o último dia daquele mês, exceto o mês mais recente
    (i == 0), que usa min(fim_do_mes, asof) — permitindo meses em andamento.

    Aviso: para n > 12 os labels de mês (JAN, FEV, ...) se repetem, já que
    não incluem o ano. Para o caso de uso aqui (até 6-12 meses) não há colisão.
    """
    first_of_month = date(asof.year, asof.month, 1)
    out: List[Tuple[str, date]] = []
    for i in range(n - 1, -1, -1):
        month_start = first_of_month - relativedelta(months=i)
        next_month  = month_start + relativedelta(months=1)
        month_end   = next_month - timedelta(days=1)
        if i == 0:
            month_end = min(month_end, asof)
        out.append((MESES_PT[month_start.month - 1], month_end))
    return out


# =========================
# METRICS
# =========================

@dataclass
class WindowResult:
    label: str
    months: int
    base_range: Tuple[date, date]   # (start_incl, end_excl) — usar com _filter_range
    cur_range:  Tuple[date, date]   # (start_incl, end_excl) — usar com _filter_range
    summary: pd.DataFrame

    by_shift_appointments: pd.DataFrame

    by_insurance_appointments: pd.DataFrame
    by_insurance_patients:     pd.DataFrame
    by_insurance_no_show:      pd.DataFrame

    by_sector_appointments: pd.DataFrame
    by_sector_patients:     pd.DataFrame

    by_professional: pd.DataFrame


def _date_ranges(asof: date, n_months: int) -> Tuple[Tuple[date, date], Tuple[date, date]]:
    """
    Retorna intervalos alinhados ao calendário para comparação de n_months vs n_months.

    Atual : primeiro dia do mês (n_months-1) atrás  →  asof (inclusive)
    Base  : primeiro dia do mês (2*n_months-1) atrás →  primeiro dia do mês atual - n_months

    Os fins são exclusivos (uso com df[col] < end).

    Exemplo com ASOF=2026-04-30, n_months=1:
      Atual  [2026-04-01, 2026-05-01)  →  abril inteiro
      Base   [2026-03-01, 2026-04-01)  →  março inteiro

    Exemplo com ASOF=2026-04-30, n_months=3:
      Atual  [2026-02-01, 2026-05-01)  →  fev+mar+abr
      Base   [2025-11-01, 2026-02-01)  →  nov+dez+jan
    """
    cur_end   = asof + timedelta(days=1)                                    # exclusivo
    cur_start = date(asof.year, asof.month, 1) - relativedelta(months=n_months - 1)
    base_end  = cur_start                                                   # exclusivo
    base_start = base_end - relativedelta(months=n_months)
    return (base_start, base_end), (cur_start, cur_end)


def _filter_range(df: pd.DataFrame, start: date, end: date) -> pd.DataFrame:
    return df[(df[DATE_COL] >= start) & (df[DATE_COL] < end)]


def compute_summary(df: pd.DataFrame, asof: date, label: str, n_months: int) -> pd.DataFrame:
    (b0, b1), (c0, c1) = _date_ranges(asof, n_months)
    base = _filter_range(df, b0, b1)
    cur  = _filter_range(df, c0, c1)

    ag_base = len(base)
    ag_cur  = len(cur)

    pac_base = base["paciente_norm"].nunique(dropna=True)
    pac_cur  = cur["paciente_norm"].nunique(dropna=True)

    pro_base = base["prof_norm"].nunique(dropna=True)
    pro_cur  = cur["prof_norm"].nunique(dropna=True)

    falt_base = int(base["is_falta"].sum())
    falt_cur  = int(cur["is_falta"].sum())

    tx_base   = (falt_base / ag_base) if ag_base else None
    tx_cur    = (falt_cur  / ag_cur)  if ag_cur  else None
    delta_pp  = (tx_cur - tx_base) if (tx_cur is not None and tx_base is not None) else None

    out = pd.DataFrame([{
        "Janela": label,
        "Meses": n_months,
        "Período Base (início)": b0,
        "Período Base (fim)":    b1 - timedelta(days=1),   # inclusivo para exibição
        "Período Atual (início)": c0,
        "Período Atual (fim)":    c1 - timedelta(days=1),  # inclusivo para exibição (= asof)

        "Agendamentos (Base)":   ag_base,
        "Agendamentos (Atual)":  ag_cur,
        "Agendamentos (Δ abs)":  ag_cur  - ag_base,
        "Agendamentos (Δ %)":    _safe_pct(ag_cur - ag_base, ag_base),

        "Pacientes (Base) [dedup Atendido]":  pac_base,
        "Pacientes (Atual) [dedup Atendido]": pac_cur,
        "Pacientes (Δ abs)": pac_cur - pac_base,
        "Pacientes (Δ %)":   _safe_pct(pac_cur - pac_base, pac_base),

        "Profissionais (Base) [dedup Profissional]":  pro_base,
        "Profissionais (Atual) [dedup Profissional]": pro_cur,
        "Profissionais (Δ abs)": pro_cur - pro_base,
        "Profissionais (Δ %)":   _safe_pct(pro_cur - pro_base, pro_base),

        "Faltas (Base)":  falt_base,
        "Faltas (Atual)": falt_cur,
        "Faltas (Δ abs)": falt_cur - falt_base,
        "Faltas (Δ %)":   _safe_pct(falt_cur - falt_base, falt_base),

        "Taxa de falta (Base)":    tx_base,
        "Taxa de falta (Atual)":   tx_cur,
        "Taxa de falta (Δ p.p.)":  delta_pp,
    }])

    def _abs_ge(series: pd.Series, thresh: float) -> pd.Series:
        s = pd.to_numeric(series, errors="coerce")
        return s.abs().ge(thresh)

    # Apenas a base precisa ter amostra suficiente: se o atual for pequeno, isso É a discrepância
    ag_base_n = pd.to_numeric(out["Agendamentos (Base)"], errors="coerce")
    enough_for_pct  = (ag_base_n >= MIN_REGISTROS_PARA_PERCENTUAL)
    enough_for_rate = (ag_base_n >= MIN_REGISTROS_PARA_TAXA)

    out["Marcado como discrepante?"] = (
        _abs_ge(out["Agendamentos (Δ abs)"],          ABS_ALERT) |
        _abs_ge(out["Pacientes (Δ abs)"],       ABS_ALERT) |

        (_abs_ge(out["Agendamentos (Δ %)"],       PCT_ALERT) & enough_for_pct) |
        (_abs_ge(out["Pacientes (Δ %)"],    PCT_ALERT) & enough_for_pct) |

        (_abs_ge(out["Taxa de falta (Δ p.p.)"], NO_SHOW_PP_ALERT) & enough_for_rate)
    ).fillna(False)

    return out


def compare_by_dimension(df: pd.DataFrame, asof: date, n_months: int,
                         dim_col: str, metric: str) -> pd.DataFrame:
    (b0, b1), (c0, c1) = _date_ranges(asof, n_months)
    base = _filter_range(df, b0, b1)
    cur  = _filter_range(df, c0, c1)

    def agg(d: pd.DataFrame) -> pd.DataFrame:
        g = d.groupby(dim_col, dropna=True)
        if metric == "agendamentos":
            counts = g.size()
            return pd.DataFrame({"valor": counts, "n": counts})
        elif metric == "pacientes_unicos":
            v = g["paciente_norm"].nunique(dropna=True)
            # n = pacientes únicos (não agendamentos): o mínimo deve ser sobre a métrica exibida
            return pd.DataFrame({"valor": v, "n": v})
        elif metric == "taxa_falta":
            ap = g.size()
            ft = g["is_falta"].sum()
            v  = (ft / ap).replace([np.inf, -np.inf], np.nan)
            # n = contagem de agendamentos (não a taxa!) — necessário para o filtro de mínimo
            return pd.DataFrame({"valor": v, "n": ap})
        else:
            raise ValueError(f"Métrica desconhecida: {metric}")

    a_base = agg(base).rename(columns={"valor": "Base", "n": "n_base"})
    a_cur  = agg(cur).rename(columns={"valor": "Atual", "n": "n_cur"})
    out    = a_base.join(a_cur, how="outer").fillna(0)

    out["Variação (Δ abs)"] = out["Atual"] - out["Base"]
    out["Variação (Δ %)"]   = np.where(out["Base"] > 0,
                                        out["Variação (Δ abs)"] / out["Base"], np.nan)

    out = out.reset_index().rename(columns={dim_col: "Dimensão"})
    out["Métrica"] = metric
    out["Meses"]   = n_months

    # Apenas a base precisa ter amostra suficiente: se o atual for pequeno, isso É a discrepância
    n_base = pd.to_numeric(out["n_base"], errors="coerce")
    enough_for_pct  = (n_base >= MIN_REGISTROS_PARA_PERCENTUAL)
    enough_for_rate = (n_base >= MIN_REGISTROS_PARA_TAXA)

    delta = pd.to_numeric(out["Variação (Δ abs)"], errors="coerce")

    if metric == "taxa_falta":
        is_disc = (delta.abs().ge(NO_SHOW_PP_ALERT) & enough_for_rate).fillna(False)
    else:
        s_pct = pd.to_numeric(out["Variação (Δ %)"], errors="coerce")
        is_disc = (
            delta.abs().ge(ABS_ALERT) | (s_pct.abs().ge(PCT_ALERT) & enough_for_pct)
        ).fillna(False)

    out["Marcado como discrepante?"] = is_disc
    out["Status"] = np.where(~is_disc, "OK",
                    np.where(delta >= 0, "AUMENTO", "QUEDA"))

    return out


def build_window(df: pd.DataFrame, asof: date, label: str, n_months: int) -> WindowResult:
    (b0, b1), (c0, c1) = _date_ranges(asof, n_months)
    summary = compute_summary(df, asof, label, n_months)

    by_shift_appointments = compare_by_dimension(
        df.dropna(subset=["turno_norm"]), asof, n_months, "turno_norm", "agendamentos")

    by_insurance_appointments = compare_by_dimension(
        df.dropna(subset=["convenio_norm"]), asof, n_months, "convenio_norm", "agendamentos")
    by_insurance_patients = compare_by_dimension(
        df.dropna(subset=["convenio_norm"]), asof, n_months, "convenio_norm", "pacientes_unicos")
    by_insurance_no_show = compare_by_dimension(
        df.dropna(subset=["convenio_norm"]), asof, n_months, "convenio_norm", "taxa_falta")

    by_sector_appointments = compare_by_dimension(
        df.dropna(subset=["setor_norm"]), asof, n_months, "setor_norm", "agendamentos")
    by_sector_patients = compare_by_dimension(
        df.dropna(subset=["setor_norm"]), asof, n_months, "setor_norm", "pacientes_unicos")

    by_prof_appt = compare_by_dimension(
        df.dropna(subset=["prof_norm"]), asof, n_months, "prof_norm", "agendamentos")
    by_prof_rate = compare_by_dimension(
        df.dropna(subset=["prof_norm"]), asof, n_months, "prof_norm", "taxa_falta")

    # Inclui n_base/n_cur e Status da taxa para que extract_top_alerts possa filtrar por mínimo
    pro = by_prof_appt.merge(
        by_prof_rate[["Dimensão", "Base", "Atual", "Variação (Δ abs)", "Marcado como discrepante?",
                       "Status", "n_base", "n_cur"]],
        on="Dimensão",
        suffixes=(" (Agendamentos)", " (Taxa de falta)"),
        how="left",
    ).rename(columns={"Dimensão": "Profissional"})

    # Todos os Turnos e Setores distintos por profissional, separados por " / "
    for col_norm, col_label in [("turno_norm", "Turno"), ("setor_norm", "Setor")]:
        lookup = (
            df.dropna(subset=["prof_norm", col_norm])
            .groupby("prof_norm")[col_norm]
            .agg(lambda x: " / ".join(sorted(x.unique())))
            .reset_index()
            .rename(columns={"prof_norm": "Profissional", col_norm: col_label})
        )
        pro = pro.merge(lookup, on="Profissional", how="left")

    return WindowResult(
        label=label,
        months=n_months,
        base_range=(b0, b1),  # fins exclusivos
        cur_range=(c0, c1),   # fins exclusivos
        summary=summary,
        by_shift_appointments=by_shift_appointments,
        by_insurance_appointments=by_insurance_appointments,
        by_insurance_patients=by_insurance_patients,
        by_insurance_no_show=by_insurance_no_show,
        by_sector_appointments=by_sector_appointments,
        by_sector_patients=by_sector_patients,
        by_professional=pro,
    )


# =========================
# TOP 5 ALERTAS
# =========================

def _to_num(x: Any) -> float:
    v = pd.to_numeric(pd.Series([x]), errors="coerce").iloc[0]
    return float(v) if not pd.isna(v) else float("nan")


def _severity(metric: str, delta_abs: Any, delta_pct: Any) -> float:
    da = _to_num(delta_abs)
    dp = _to_num(delta_pct)

    if metric == "taxa_falta":
        return abs(da) * 100.0 if not np.isnan(da) else 0.0

    pct_score = abs(dp) * 100.0 if not np.isnan(dp) else 0.0
    abs_score = (abs(da) / max(float(ABS_ALERT), 1.0)) * 10.0 \
                if (not np.isnan(da) and np.isfinite(ABS_ALERT)) else 0.0
    return max(pct_score, abs_score)


def extract_top_alerts(w: WindowResult, top_n: int = 5) -> List[str]:
    alerts: List[Dict[str, Any]] = []

    def add_from(df: pd.DataFrame, dimensao_label: str, dimensao_nome: str, metric: str) -> None:
        if df is None or df.empty or "Marcado como discrepante?" not in df.columns:
            return
        d = df[df["Marcado como discrepante?"] == True].copy()
        if d.empty:
            return

        for _, r in d.iterrows():
            dim  = r.get("Dimensão")
            base = r.get("Base")
            cur  = r.get("Atual")
            dabs = r.get("Variação (Δ abs)")
            dpct = r.get("Variação (Δ %)")

            # Apenas a base precisa ter amostra suficiente
            base_n = _to_num(r.get("n_base", 0))

            if metric == "taxa_falta":
                if base_n < MIN_REGISTROS_PARA_TAXA:
                    continue
            else:
                if base_n < MIN_REGISTROS_PARA_PERCENTUAL:
                    if np.isfinite(ABS_ALERT) and abs(_to_num(dabs)) < float(ABS_ALERT):
                        continue
                    if not np.isfinite(ABS_ALERT):
                        continue

            alerts.append({
                "score":          _severity(metric, dabs, dpct),
                "dimensao_label": dimensao_label,
                "dimensao_nome":  dimensao_nome,
                "dim":    dim,
                "metric": metric,
                "base":   base,
                "cur":    cur,
                "dabs":   dabs,
                "dpct":   dpct,
            })

    add_from(w.by_shift_appointments,     "Turno",    "Agendamentos",    "agendamentos")
    add_from(w.by_insurance_appointments, "Convênio", "Agendamentos",    "agendamentos")
    add_from(w.by_insurance_patients,     "Convênio", "Pacientes","pacientes_unicos")
    add_from(w.by_insurance_no_show,      "Convênio", "Taxa de falta",   "taxa_falta")
    add_from(w.by_sector_appointments,    "Setor",    "Agendamentos",    "agendamentos")
    add_from(w.by_sector_patients,        "Setor",    "Pacientes","pacientes_unicos")

    # Profissional (tabela mesclada)
    pro = w.by_professional.copy()
    if not pro.empty:
        if "Marcado como discrepante? (Agendamentos)" in pro.columns:
            d = pro[pro["Marcado como discrepante? (Agendamentos)"] == True].copy()
            for _, r in d.iterrows():
                base   = r.get("Base (Agendamentos)")
                cur    = r.get("Atual (Agendamentos)")
                base_n = _to_num(r.get("n_base (Agendamentos)", 0))

                if base_n < MIN_REGISTROS_PARA_PERCENTUAL:
                    if np.isfinite(ABS_ALERT) and \
                            abs(_to_num(r.get("Variação (Δ abs) (Agendamentos)"))) < float(ABS_ALERT):
                        continue
                    if not np.isfinite(ABS_ALERT):
                        continue

                alerts.append({
                    "score": _severity("agendamentos",
                                       r.get("Variação (Δ abs) (Agendamentos)"),
                                       r.get("Variação (Δ %) (Agendamentos)")),
                    "dimensao_label": "Profissional",
                    "dimensao_nome":  "Agendamentos",
                    "dim":    r.get("Profissional"),
                    "metric": "agendamentos",
                    "base":   base,
                    "cur":    cur,
                    "dabs":   r.get("Variação (Δ abs) (Agendamentos)"),
                    "dpct":   r.get("Variação (Δ %) (Agendamentos)"),
                })

        if "Marcado como discrepante? (Taxa de falta)" in pro.columns:
            d = pro[pro["Marcado como discrepante? (Taxa de falta)"] == True].copy()
            for _, r in d.iterrows():
                base   = r.get("Base (Taxa de falta)")
                cur    = r.get("Atual (Taxa de falta)")
                base_n = _to_num(r.get("n_base (Taxa de falta)", 0))

                if base_n < MIN_REGISTROS_PARA_TAXA:
                    continue

                alerts.append({
                    "score": _severity("taxa_falta",
                                       r.get("Variação (Δ abs) (Taxa de falta)"), np.nan),
                    "dimensao_label": "Profissional",
                    "dimensao_nome":  "Taxa de falta",
                    "dim":    r.get("Profissional"),
                    "metric": "taxa_falta",
                    "base":   base,
                    "cur":    cur,
                    "dabs":   r.get("Variação (Δ abs) (Taxa de falta)"),
                    "dpct":   np.nan,
                })

    alerts = [a for a in alerts
              if a["score"] > 0 and a["dim"] is not None and str(a["dim"]).strip() != ""]
    alerts.sort(key=lambda x: x["score"], reverse=True)

    out: List[str] = []
    for a in alerts[:top_n]:
        dim  = a["dim"]
        base = _to_num(a["base"])
        cur  = _to_num(a["cur"])
        dabs = _to_num(a["dabs"])
        dpct = _to_num(a["dpct"])

        if a["metric"] == "taxa_falta":
            out.append(
                f"{a['dimensao_label']} '{dim}' — {a['dimensao_nome']} "
                f"mudou de {_fmt_pct(base)} para {_fmt_pct(cur)} (Δ {_fmt_pp(dabs)})."
            )
        else:
            out.append(
                f"{a['dimensao_label']} '{dim}' — {a['dimensao_nome']}: "
                f"{_fmt_int(base)} → {_fmt_int(cur)} (Δ {_fmt_int(dabs)}, {_fmt_pct(dpct)})."
            )

    if not out:
        out = ["Nenhuma discrepância relevante encontrada nesta janela "
               "com os limiares atuais (e mínimo de registros aplicado)."]

    return out


# =========================
# RANKINGS CLÍNICOS
# =========================

def extract_clinical_rankings(w: WindowResult, top_n: int = 5) -> Dict[str, List[str]]:
    rankings: Dict[str, List[str]] = {
        "aumento_falta":       [],
        "queda_pacientes":     [],
        "queda_agendamentos":  [],
    }

    #  AUMENTO DE TAXA DE FALTA
    falta_sources = []
    for df in [w.by_insurance_no_show]:
        if df is not None and not df.empty:
            d = df.copy()
            d["delta"] = pd.to_numeric(d["Variação (Δ abs)"], errors="coerce")
            if "n_base" in d.columns:
                d = d[d["n_base"] >= MIN_REGISTROS_PARA_TAXA]
            falta_sources.append(d[["Dimensão", "delta"]])

    if falta_sources:
        falta_df = pd.concat(falta_sources).sort_values("delta", ascending=False)
        for _, r in falta_df[falta_df["delta"] > 0].head(top_n).iterrows():
            rankings["aumento_falta"].append(
                f"{r['Dimensão']} — aumento de {_fmt_pp(r['delta'])}"
            )

    #  QUEDA DE PACIENTES
    pac_sources = []
    for df in [w.by_insurance_patients, w.by_sector_patients]:
        if df is not None and not df.empty:
            d = df.copy()
            d["delta"] = pd.to_numeric(d["Variação (Δ abs)"], errors="coerce")
            if "n_base" in d.columns:
                d = d[d["n_base"] >= MIN_REGISTROS_PARA_PERCENTUAL]
            pac_sources.append(d[["Dimensão", "delta"]])

    if pac_sources:
        pac_df = pd.concat(pac_sources).sort_values("delta")
        for _, r in pac_df[pac_df["delta"] < 0].head(top_n).iterrows():
            rankings["queda_pacientes"].append(
                f"{r['Dimensão']} — queda de {_fmt_int(abs(r['delta']))} pacientes"
            )

    #  QUEDA DE AGENDAMENTOS
    ag_sources = []
    for df in [w.by_shift_appointments, w.by_sector_appointments, w.by_insurance_appointments]:
        if df is not None and not df.empty:
            d = df.copy()
            d["delta"] = pd.to_numeric(d["Variação (Δ abs)"], errors="coerce")
            if "n_base" in d.columns:
                d = d[d["n_base"] >= MIN_REGISTROS_PARA_PERCENTUAL]
            ag_sources.append(d[["Dimensão", "delta"]])

    if ag_sources:
        ag_df = pd.concat(ag_sources).sort_values("delta")
        for _, r in ag_df[ag_df["delta"] < 0].head(top_n).iterrows():
            rankings["queda_agendamentos"].append(
                f"{r['Dimensão']} — queda de {_fmt_int(abs(r['delta']))} agendamentos"
            )

    return rankings


# =========================
# HEATMAP
# =========================

def heatmap_faltas_turno_dia(df: pd.DataFrame, start: date, end: date) -> str:
    """end é exclusivo (consistente com _filter_range)."""
    d = df[(df[DATE_COL] >= start) & (df[DATE_COL] < end)].copy()
    d = d.dropna(subset=["turno_norm"])
    if d.empty:
        return ""

    dow_map = {0: "Seg", 1: "Ter", 2: "Qua", 3: "Qui", 4: "Sex", 5: "Sáb", 6: "Dom"}
    d["dow"] = pd.to_datetime(d[DATE_COL]).dt.dayofweek.map(dow_map)

    pivot_total = d.pivot_table(index="turno_norm", columns="dow",
                                values="is_falta", aggfunc="count", fill_value=0)
    pivot_falta = d.pivot_table(index="turno_norm", columns="dow",
                                values="is_falta", aggfunc="sum",  fill_value=0)

    taxa = (pivot_falta / pivot_total).replace([np.inf, -np.inf], np.nan)

    col_order = ["Seg", "Ter", "Qua", "Qui", "Sex", "Sáb", "Dom"]
    taxa = taxa[[c for c in col_order if c in taxa.columns]]
    if taxa.empty:
        return ""

    fig, ax = plt.subplots(figsize=(9, 4.5))
    im = ax.imshow(taxa.values, aspect="auto", cmap="Reds")

    ax.set_title("Heatmap — Taxa de falta (Turno × Dia da semana)")
    ax.set_xlabel("Dia da semana")
    ax.set_ylabel("Turno")
    ax.set_xticks(range(taxa.shape[1]));  ax.set_xticklabels(taxa.columns.tolist())
    ax.set_yticks(range(taxa.shape[0]));  ax.set_yticklabels(taxa.index.tolist())

    for i in range(taxa.shape[0]):
        for j in range(taxa.shape[1]):
            v   = taxa.values[i, j]
            txt = "—" if pd.isna(v) else f"{v*100:.1f}%"
            ax.text(j, i, txt, ha="center", va="center", fontsize=9)

    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Taxa de falta")
    fig.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150)
    plt.close(fig)
    buf.seek(0)

    img_b64 = base64.b64encode(buf.read()).decode("utf-8")
    return (f"<img src='data:image/png;base64,{img_b64}' "
            f"style='max-width:50%; border-radius:12px; border:1px solid #eee;'/>")


# =========================
# HTML HELPERS
# =========================

def df_to_html_table(df: pd.DataFrame, table_id: str, title: str, max_rows: int = 15,
                     highlight_col: str = "Marcado como discrepante?") -> str:
    d = df.copy()

    def _is_status_col(name: str) -> bool:
        n = name.strip().lower()
        return n == "status" or n.startswith("status ")

    if highlight_col in d.columns:
        if _is_status_col(highlight_col):
            d[highlight_col] = d[highlight_col].astype(str).map(_badge_dir)
        else:
            d[highlight_col] = d[highlight_col].astype(bool).map(_badge)

    for col in d.columns:
        if col == highlight_col:
            continue
        col_name = str(col).strip().lower()
        if _is_status_col(col):
            d[col] = d[col].astype(str).map(_badge_dir)
        elif "discrep" in col_name or col_name == "marcado como discrepante?":
            s = d[col]
            if s.dtype == bool:
                d[col] = s.map(_badge)
            else:
                s_norm = s.astype("string").str.strip().str.lower()
                if s_norm.isin(["true", "false", "0", "1"]).any():
                    d[col] = (s_norm.map({"true": True, "1": True,
                                          "false": False, "0": False})
                              .fillna(False).astype(bool).map(_badge))

    csv_bytes   = df.to_csv(index=False).encode("utf-8-sig")
    csv_b64     = _base64.b64encode(csv_bytes).decode("ascii")
    safe_name   = "".join(c if c.isalnum() or c in " _-." else "_" for c in title).strip()
    safe_name   = safe_name.replace(" ", "_")
    download_name = f"{safe_name}.csv"

    view       = d.head(max_rows).copy() if len(d) > max_rows else d
    table_html = view.to_html(index=False, border=0, escape=False,
                               classes="table", table_id=table_id)

    return f"""
      <div class="tablehead">
        <div>
          <div class="tabletitle">{_html.escape(title)}</div>
          <div class="tabledesc muted">Mostrando {min(len(df), max_rows)} de {len(df)} linhas
            (download contém tudo).</div>
        </div>
        <a class="dlbtn" download="{_html.escape(download_name)}"
           href="data:text/csv;base64,{csv_b64}">Baixar Excel (CSV)</a>
      </div>
      {table_html}
    """


def _prep_table_generic(df: pd.DataFrame, dim_name: str,
                        value_base: str, value_cur: str,
                        is_rate: bool = False) -> pd.DataFrame:
    t = df.copy().rename(columns={"Dimensão": dim_name, "Base": value_base, "Atual": value_cur})

    if is_rate:
        t[value_base]          = pd.to_numeric(t[value_base],           errors="coerce").map(_fmt_pct)
        t[value_cur]           = pd.to_numeric(t[value_cur],            errors="coerce").map(_fmt_pct)
        t["Variação (Δ abs)"]  = pd.to_numeric(t["Variação (Δ abs)"],   errors="coerce").map(_fmt_pp)
        if "Variação (Δ %)" in t.columns:
            t = t.drop(columns=["Variação (Δ %)"])
    else:
        t[value_base]          = pd.to_numeric(t[value_base],           errors="coerce").map(_fmt_int)
        t[value_cur]           = pd.to_numeric(t[value_cur],            errors="coerce").map(_fmt_int)
        t["Variação (Δ abs)"]  = pd.to_numeric(t["Variação (Δ abs)"],   errors="coerce").map(_fmt_int)
        t["Variação (Δ %)"]    = pd.to_numeric(t["Variação (Δ %)"],     errors="coerce").map(_fmt_pct)

    return t


# =========================
# HTML REPORT
# =========================

def render_report(df: pd.DataFrame, windows: Dict[str, WindowResult], asof: date,
                  pct_alert_percent: float, abs_alert: float,
                  no_show_pp_alert: float) -> str:
    css = f"""
    <style>
      body {{ font-family: Inter, Arial, sans-serif; margin: 26px; color: #111; line-height: 1.35; }}
      h1 {{ margin: 0 0 6px 0; font-size: 24px; }}
      h2 {{ margin-top: 28px; font-size: 18px; }}
      h3 {{ margin-top: 14px; font-size: 15px; }}
      ul {{ margin: 8px 0 0 18px; padding: 0; }}
      li {{ margin: 6px 0; }}
      .muted {{ color: #555; font-size: 13px; }}
      .note {{ background: #f7f7f9; border: 1px solid #eee; padding: 12px;
               border-radius: 12px; margin-top: 12px; }}
      .kpi {{ display:flex; gap: 12px; flex-wrap: wrap; margin-top: 10px; }}
      .kpi .box {{ border:1px solid #eee; border-radius: 12px; padding: 10px 12px;
                   min-width: 260px; background: #fff; }}
      .kpi .title {{ font-size: 12px; color:#555; margin-bottom: 6px; }}
      .badge {{ display:inline-block; padding:3px 10px; border-radius:999px;
                font-size:12px; font-weight:700; }}
      .badge-alert {{ background:#ffe6e6; color:#8a1212; border:1px solid #ffc9c9; }}
      .badge-ok    {{ background:#e8f6ea; color:#116a24; border:1px solid #ccead3; }}
      .badge-up    {{ background:#e6f0ff; color:#1a4fad; border:1px solid #b3cdf7; }}
      .badge-down  {{ background:#fff8e1; color:#7a5c00; border:1px solid #ffe082; }}
      table.table {{ border-collapse: collapse; width: 100%; margin-top: 10px; }}
      table.table th, table.table td {{ border-bottom: 1px solid #eee; padding: 9px;
                                        text-align:left; font-size: 13px; vertical-align: top; }}
      table.table th {{ background: #fafafa; font-weight: 700; }}
      .section {{ border:1px solid #eee; border-radius: 14px; padding: 14px;
                  margin-top: 12px; background:#fff; }}
      .two {{ display:grid; grid-template-columns: 1fr 1fr; gap: 14px; }}
      @media (max-width: 900px) {{ .two {{ grid-template-columns: 1fr; }} }}
      .legend {{ font-size: 12px; color:#444; margin-top: 8px; }}
      .hr {{ height:1px; background:#eee; margin: 20px 0; }}
      code {{ background:#f2f2f2; padding:2px 6px; border-radius:8px; }}
      .alertbox {{ background:#fff7e6; border:1px solid #ffe1a6;
                   border-radius: 14px; padding: 12px; }}
      .alertbox h4 {{ margin: 0 0 6px 0; font-size: 14px; }}
      .pagebreak {{ page-break-before: always; }}
      .tabs {{ display:flex; gap: 8px; flex-wrap: wrap; margin-top: 14px; }}
      .tabbtn {{ border: 1px solid #e6e6e6; background: #fafafa; padding: 8px 12px;
                 border-radius: 12px; cursor: pointer; font-size: 13px;
                 font-weight: 700; color: #222; }}
      .tabbtn.active {{ background: #111; color: #fff; border-color: #111; }}
      .tabpanel {{ display: none; margin-top: 14px; }}
      .tabpanel.active {{ display: block; }}
      @media print {{
        .tabs {{ display:none; }}
        .tabpanel {{ display:block; }}
      }}
      .tablehead {{ display:flex; align-items:flex-start; justify-content:space-between;
                    gap:12px; margin-top: 10px; }}
      .tabletitle {{ font-weight: 800; font-size: 13px; margin-bottom: 2px; }}
      .dlbtn {{ border: 1px solid #e6e6e6; background: #111; color: #fff;
                padding: 8px 12px; border-radius: 12px; text-decoration: none;
                font-size: 13px; font-weight: 800; white-space: nowrap; }}
      .dlbtn:hover {{ opacity: 0.9; }}
    </style>
    """

    js = """
    <script>
      function openTab(tabId) {
        document.querySelectorAll('.tabpanel').forEach(p => p.classList.remove('active'));
        document.querySelectorAll('.tabbtn').forEach(b => b.classList.remove('active'));
        var panel = document.getElementById(tabId);
        if (panel) panel.classList.add('active');
        var btn = document.querySelector("[data-tab='" + tabId + "']");
        if (btn) btn.classList.add('active');
      }
      window.addEventListener('DOMContentLoaded', function() {
        var tabs = document.querySelectorAll('.tabbtn');
        if (tabs.length) {
          openTab(tabs[tabs.length - 1].getAttribute('data-tab'));
        }
      });
    </script>
    """

    html = [f"<!doctype html><html><head><meta charset='utf-8'>{css}{js}</head><body>"]
    html.append("<h1>Relatório — Mudanças discrepantes (Agendamentos)</h1>")
    html.append(f"<div class='muted'>Data de referência (corte): <b>{asof.isoformat()}</b>.</div>")

    abs_display = str(abs_alert) if np.isfinite(abs_alert) else "∞ (desativado)"
    html.append(f"""
      <div class='note'>
      <b>Parâmetros de alerta</b><br/>
      <!--
        <b>Como ler este relatório</b><br/>
        • <b>Agendamentos</b>: quantidade de registros (linhas) no período.<br/>
        • <b>Pacientes</b>: contagem de <code>{PATIENT_COL}</code>
          sem duplicatas (trim + minúsculas).<br/>
        • <b>Profissionais únicos</b>: contagem de <code>{PRO_COL}</code>
          sem duplicatas (trim + minúsculas).<br/>
        • <b>Faltas</b>: registros em que <code>{ABSENCE_COL}</code> = "Falta".<br/>
        • <b>Taxa de falta</b>: Faltas / Agendamentos.<br/>
        -->
        • <b>Discrepante se: (AUMENTO ou QUEDA)</b><br/>
        ---<code style="color: #8a1212;">Δ% ≥ {pct_alert_percent:.0f}%</code> ou <br/>
        ---<code style="color: #8a1212;">Δ abs ≥ {abs_display}</code> ou <br/>
        ---<code style="color: #8a1212;">Δ taxa de falta ≥ {int(no_show_pp_alert*100)} p.p.</code>.<br/>
        • <b>Mínimo de registros:</b> <br/>
        --- Δ% só conta com <span style="color: #8a1212;">≥ 30</span> e <br/>
        --- taxa só conta com <span style="color: #8a1212;">≥ 30 agendamentos</span> (Base e Atual).<br/>
        <!-- • <b>Janelas alinhadas ao calendário</b>: cada aba compara o mês completo
          com o mês completo anterior (não janela deslizante de dias). -->
      </div>
    """)

    # Resumo executivo
    html.append("<h2>Resumo executivo por mês</h2>")
    html.append("<div class='kpi'>")
    for w in windows.values():
        r = w.summary.iloc[0]
        is_disc = bool(r['Marcado como discrepante?'])
        if is_disc:
            kpi_status = "AUMENTO" if _to_num(r['Agendamentos (Δ abs)']) >= 0 else "QUEDA"
        else:
            kpi_status = "OK"
        html.append(f"""
          <div class='box'>
            <div class='title'>{r['Janela']} • {_badge_dir(kpi_status)}</div>
            <div class='muted'>
              Base: <b>{r['Período Base (início)']}</b>→<b>{r['Período Base (fim)']}</b><br/>
              Atual: <b>{r['Período Atual (início)']}</b>→<b>{r['Período Atual (fim)']}</b>
            </div>
            <div class='legend'><b>Agendamentos:</b>
              {_fmt_int(r['Agendamentos (Base)'])} → {_fmt_int(r['Agendamentos (Atual)'])}
              (Δ {_fmt_int(r['Agendamentos (Δ abs)'])}, {_fmt_pct(r['Agendamentos (Δ %)'])})
            </div>
            <div class='legend'><b>Pacientes:</b>
              {_fmt_int(r['Pacientes (Base) [dedup Atendido]'])} →
              {_fmt_int(r['Pacientes (Atual) [dedup Atendido]'])}
              (Δ {_fmt_int(r['Pacientes (Δ abs)'])},
               {_fmt_pct(r['Pacientes (Δ %)'])})
            </div>
            <div class='legend'><b>Taxa de falta:</b>
              {_fmt_pct(r['Taxa de falta (Base)'])} → {_fmt_pct(r['Taxa de falta (Atual)'])}
              (Δ {_fmt_pp(r['Taxa de falta (Δ p.p.)'])})
            </div>
          </div>
        """)
    html.append("</div>")

    html.append("<div class='hr'></div>")
    html.append("<h2>Detalhamento</h2>")

    # Abas dinâmicas: uma por mês presente em `windows`, na ordem em que foram inseridas
    # (mais antigo → mais recente, conforme _last_n_calendar_months).
    tab_map = [(f"tab-{label.lower()}", label) for label in windows.keys()]

    html.append("<div class='tabs'>")
    for tab_id, label in tab_map:
        html.append(f"<button class='tabbtn' data-tab='{tab_id}' "
                    f"onclick=\"openTab('{tab_id}')\">{label}</button>")
    html.append("</div>")

    def _render_window_detail(df: pd.DataFrame, w: WindowResult, label: str) -> str:
        (b0, b1_excl) = w.base_range
        (c0, c1_excl) = w.cur_range
        b1 = b1_excl - timedelta(days=1)   # fim inclusivo para exibição
        c1 = c1_excl - timedelta(days=1)   # fim inclusivo para exibição (= asof)

        parts = []

        top5      = extract_top_alerts(w, top_n=5)
        top5_html = "<ul>" + "".join(f"<li>{item}</li>" for item in top5) + "</ul>"

        turno_raw    = w.by_shift_appointments.sort_values("Marcado como discrepante?", ascending=False)
        conv_ag_raw  = w.by_insurance_appointments.sort_values("Marcado como discrepante?", ascending=False)
        conv_pac_raw = w.by_insurance_patients.sort_values("Marcado como discrepante?", ascending=False)
        conv_taxa_raw = w.by_insurance_no_show.sort_values("Marcado como discrepante?", ascending=False)
        setor_ag_raw  = w.by_sector_appointments.sort_values("Marcado como discrepante?", ascending=False)
        setor_pac_raw = w.by_sector_patients.sort_values("Marcado como discrepante?", ascending=False)

        turno     = _prep_table_generic(turno_raw,    "Turno",    "Agendamentos (Base)",   "Agendamentos (Atual)")
        conv_ag   = _prep_table_generic(conv_ag_raw,  "Convênio", "Agendamentos (Base)",   "Agendamentos (Atual)")
        conv_pac  = _prep_table_generic(conv_pac_raw, "Convênio", "Pacientes (Base)","Pacientes (Atual)")
        conv_taxa = _prep_table_generic(conv_taxa_raw,"Convênio", "Taxa de falta (Base)",   "Taxa de falta (Atual)", is_rate=True)
        conv_taxa["Agendamentos (Base)"]  = pd.to_numeric(conv_taxa["n_base"], errors="coerce").map(_fmt_int)
        conv_taxa["Agendamentos (Atual)"] = pd.to_numeric(conv_taxa["n_cur"],  errors="coerce").map(_fmt_int)
        setor_ag  = _prep_table_generic(setor_ag_raw, "Setor",    "Agendamentos (Base)",   "Agendamentos (Atual)")
        setor_pac = _prep_table_generic(setor_pac_raw,"Setor",    "Pacientes (Base)","Pacientes (Atual)")

        pro = w.by_professional.copy()
        rename_map = {
            "Base (Agendamentos)":                     "Agendamentos (Base)",
            "Atual (Agendamentos)":                    "Agendamentos (Atual)",
            "Variação (Δ abs) (Agendamentos)":         "Variação agendamentos (Δ abs)",
            "Variação (Δ %)":                           "Variação agendamentos (Δ %)",
            "Base (Taxa de falta)":                    "Taxa de falta (Base)",
            "Atual (Taxa de falta)":                   "Taxa de falta (Atual)",
            "Variação (Δ abs) (Taxa de falta)":        "Variação taxa (Δ p.p.)",
            "Marcado como discrepante? (Taxa de falta)":   "Taxa de falta discrepante?",
            "Marcado como discrepante? (Agendamentos)":    "Agendamentos discrepantes?",
            "Status (Agendamentos)":                   "Status agendamentos",
            "Status (Taxa de falta)":                  "Status taxa",
        }
        for k, v in rename_map.items():
            if k in pro.columns:
                pro = pro.rename(columns={k: v})

        for col in ["Agendamentos (Base)", "Agendamentos (Atual)", "Variação agendamentos (Δ abs)"]:
            if col in pro.columns:
                pro[col] = pd.to_numeric(pro[col], errors="coerce").map(_fmt_int)
        if "Variação agendamentos (Δ %)" in pro.columns:
            pro["Variação agendamentos (Δ %)"] = pd.to_numeric(
                pro["Variação agendamentos (Δ %)"], errors="coerce").map(_fmt_pct)
        for col in ["Taxa de falta (Base)", "Taxa de falta (Atual)"]:
            if col in pro.columns:
                pro[col] = pd.to_numeric(pro[col], errors="coerce").map(_fmt_pct)
        if "Variação taxa (Δ p.p.)" in pro.columns:
            pro["Variação taxa (Δ p.p.)"] = pd.to_numeric(
                pro["Variação taxa (Δ p.p.)"], errors="coerce").map(_fmt_pp)

        if "Agendamentos discrepantes?" in pro.columns:
            pro       = pro.sort_values("Agendamentos discrepantes?", ascending=False)
            highlight = "Status agendamentos"
        elif "Taxa de falta discrepante?" in pro.columns:
            pro       = pro.sort_values("Taxa de falta discrepante?", ascending=False)
            highlight = "Status taxa"
        else:
            highlight = "Status"

        pro_cols = [c for c in [
            "Profissional",
            "Turno", "Setor",
            "Agendamentos (Base)", "Agendamentos (Atual)",
            "Variação agendamentos (Δ abs)", "Variação agendamentos (Δ %)",
            "Status agendamentos",
            "Taxa de falta (Base)", "Taxa de falta (Atual)", "Variação taxa (Δ p.p.)",
            "Status taxa",
        ] if c in pro.columns]

        slug = label.replace(" ", "_")

        parts.append(f"<div class='muted'>Base: <b>{b0}</b>→<b>{b1}</b> • "
                     f"Atual: <b>{c0}</b>→<b>{c1}</b></div>")

        parts.append("<div class='section alertbox'><h4>Top 5 alertas deste mês</h4>"
                     + top5_html + "</div>")

        rankings = extract_clinical_rankings(w, top_n=5)

        for key, title_html, empty_msg in [
            ("aumento_falta",      "🔴 Top 5 — Maiores aumentos de taxa de falta",
             "Nenhum aumento relevante de taxa de falta."),
            ("queda_pacientes",    "🔵 Top 5 — Maiores quedas de pacientes únicos",
             "Nenhuma queda relevante de pacientes."),
            ("queda_agendamentos", "🟠 Top 5 — Maiores quedas de agendamentos",
             "Nenhuma queda relevante de agendamentos."),
        ]:
            parts.append("<div class='section'>")
            parts.append(f"<h4>{title_html}</h4>")
            if rankings[key]:
                parts.append("<ul>" + "".join(f"<li>{i}</li>" for i in rankings[key]) + "</ul>")
            else:
                parts.append(f"<div class='muted'>{empty_msg}</div>")
            parts.append("</div>")

        parts.append("<div class='two'>")
        parts.append(
            "<div class='section'><h3>Agendamentos por Turno</h3>" +
            df_to_html_table(
                turno[["Turno","Agendamentos (Base)","Agendamentos (Atual)",
                        "Variação (Δ abs)","Variação (Δ %)","Status"]],
                table_id=f"turno_{slug}",
                title=f"{label} — Agendamentos por Turno",
                highlight_col="Status") +
            "</div>")
        parts.append(
            "<div class='section'><h3>Convênio — Agendamentos</h3>" +
            df_to_html_table(
                conv_ag[["Convênio","Agendamentos (Base)","Agendamentos (Atual)",
                          "Variação (Δ abs)","Variação (Δ %)","Status"]],
                table_id=f"conv_ag_{slug}",
                title=f"{label} — Convênio — Agendamentos",
                highlight_col="Status") +
            "</div>")
        parts.append("</div>")

        parts.append("<div class='two'>")
        parts.append(
            "<div class='section'><h3>Setor — Agendamentos</h3>" +
            df_to_html_table(
                setor_ag[["Setor","Agendamentos (Base)","Agendamentos (Atual)",
                           "Variação (Δ abs)","Variação (Δ %)","Status"]],
                table_id=f"setor_ag_{slug}",
                title=f"{label} — Setor — Agendamentos",
                highlight_col="Status") +
            "</div>")
        parts.append(
            "<div class='section'><h3>Setor — Pacientes</h3>" +
            df_to_html_table(
                setor_pac[["Setor","Pacientes (Base)","Pacientes (Atual)",
                            "Variação (Δ abs)","Variação (Δ %)","Status"]],
                table_id=f"setor_pac_{slug}",
                title=f"{label} — Setor — Pacientes",
                highlight_col="Status") +
            "</div>")
        parts.append("</div>")

        parts.append("<div class='two'>")
        parts.append(
            "<div class='section'><h3>Convênio — Pacientes</h3>" +
            df_to_html_table(
                conv_pac[["Convênio","Pacientes (Base)","Pacientes (Atual)",
                           "Variação (Δ abs)","Variação (Δ %)","Status"]],
                table_id=f"conv_pac_{slug}",
                title=f"{label} — Convênio — Pacientes",
                highlight_col="Status") +
            "</div>")
        parts.append(
            "<div class='section'><h3>Convênio — Taxa de falta</h3>" +
            df_to_html_table(
                conv_taxa[["Convênio",
                    "Agendamentos (Base)","Agendamentos (Atual)",
                    "Taxa de falta (Base)","Taxa de falta (Atual)",
                    "Variação (Δ abs)","Status"]],
                table_id=f"conv_taxa_{slug}",
                title=f"{label} — Convênio — Taxa de falta",
                highlight_col="Status") +
            "</div>")
        parts.append("</div>")

        parts.append(
            "<div class='section'><h3>Por Profissional — Agendamentos e Taxa de falta</h3>" +
            df_to_html_table(
                pro[pro_cols],
                table_id=f"pro_{slug}",
                title=f"{label} — Por Profissional — Agendamentos e Taxa de falta",
                highlight_col=highlight) +
            "</div>")

        # Heatmap usa c1_excl (fim exclusivo) para o filtro ser correto
        heat = heatmap_faltas_turno_dia(df, c0, c1_excl)
        if heat:
            parts.append(
                "<div class='section'>"
                "<h3>Heatmap — Taxa de falta por Turno e Dia da semana (mês atual)</h3>"
                "<div class='muted'>Ajuda a identificar padrões recorrentes de falta "
                "por dia e turno.</div>" + heat + "</div>")

        return "\n".join(parts)

    for tab_id, label in tab_map:
        w = windows[label]
        html.append(f"<div class='tabpanel' id='{tab_id}'>")
        html.append(f"<h3>Detalhamento — {label}</h3>")
        html.append(_render_window_detail(df, w, label))
        html.append("</div>")

    html.append("</body></html>")
    return "\n".join(html)


# =========================
# PDF
# =========================

def html_to_pdf(html_str: str, pdf_path: str) -> None:
    try:
        from weasyprint import HTML
    except Exception as e:
        raise RuntimeError("WeasyPrint não está disponível. Rode: pip install weasyprint") from e
    HTML(string=html_str, base_url=os.getcwd()).write_pdf(pdf_path)


# =========================
# RUN
# =========================

def run_report(
    *,
    asof: date,
    pct_discrepancy_percent: float,
    abs_alert: float = np.inf,
    no_show_pp_alert: float = 0.10,
    n_calendar_months: int = 6,
    make_pdf: bool = True,
) -> Dict[str, str]:
    """
    Gera o relatório com uma aba por mês corrido, terminando no mês de `asof`.

    n_calendar_months: quantos meses corridos incluir (ex.: 6 → JAN..JUN se
    asof estiver em junho). Cada mês compara contra o mês imediatamente
    anterior (janela fixa de 1 mês).
    """
    global PCT_ALERT, ABS_ALERT, NO_SHOW_PP_ALERT

    PCT_ALERT        = pct_discrepancy_percent / 100.0
    ABS_ALERT        = abs_alert
    NO_SHOW_PP_ALERT = no_show_pp_alert

    meses = _last_n_calendar_months(asof, n_calendar_months)

    # A base do primeiro mês precisa dos dados do mês imediatamente anterior a ele.
    first_month_start = date(meses[0][1].year, meses[0][1].month, 1)
    min_date = first_month_start - relativedelta(months=1)
    df = load_data(DB_URL, TABLE_NAME, min_date=min_date)

    windows: Dict[str, WindowResult] = {}
    for label, month_asof in meses:
        windows[label] = build_window(df, month_asof, label, 1)

    html_str = render_report(
        df, windows, asof,
        pct_alert_percent=pct_discrepancy_percent,
        abs_alert=abs_alert,
        no_show_pp_alert=no_show_pp_alert,
    )

    out_dir   = os.getenv("OUT_DIR", ".")
    os.makedirs(out_dir, exist_ok=True)

    html_path = os.path.join(out_dir, f"relatorio_discrepancias_{asof.isoformat()}_acumulado.html")
    with open(html_path, "w", encoding="utf-8") as f:
        f.write(html_str)

    result = {"html": html_path}

    if make_pdf:
        pdf_path = os.path.join(out_dir, f"relatorio_discrepancias_{asof.isoformat()}_acumulado.pdf")
        html_to_pdf(html_str, pdf_path)
        result["pdf"] = pdf_path

    return result


# =========================
# ENTRY POINT
# =========================

if __name__ == "__main__":
    ASOF                = date(2026, 8, 31)
    DISCREPANCY_PERCENT = 25.0

    paths = run_report(
        asof=ASOF,
        pct_discrepancy_percent=DISCREPANCY_PERCENT,
        abs_alert=np.inf,
        no_show_pp_alert=0.10,
        n_calendar_months=6,
        make_pdf=False,
    )
    print(f"OK! HTML: {paths['html']}")
    print(f"OK! PDF:  {paths.get('pdf', '—')}")
