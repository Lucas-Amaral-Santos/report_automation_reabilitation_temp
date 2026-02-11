"""
Relatório — Mudanças discrepantes (Agendamentos) | Associação Fluminense de Reabilitação
✅ Gera HTML + PDF (WeasyPrint)

Mudança pedida:
✅ Adiciona parâmetro de mínimo de registros para evitar falso-positivo em grupos pequenos:
- Para marcar discrepância por % (Δ%): exige Base e Atual >= MIN_REGISTROS_PARA_PERCENTUAL
- Para marcar discrepância por taxa de falta (Δ p.p.): exige Base e Atual >= MIN_REGISTROS_PARA_TAXA
- A discrepância por Δ abs continua valendo mesmo com poucos registros (por padrão)

✅ Top 5 alertas também respeita esse filtro (grupos pequenos não entram por %/taxa).

Requisitos:
  pip install pandas sqlalchemy pymysql weasyprint
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Dict, Tuple, Optional, List, Any
import numpy as np
import pandas as pd
import html as _html
import json as _json
import base64 as _base64
from sqlalchemy import create_engine, text
from config_env import DB_URL, TABLE_NAME
import matplotlib.pyplot as plt
import seaborn as sns
import io
import matplotlib.pyplot as plt
import seaborn as sns
import io
import base64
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

WINDOWS_DAYS: Dict[str, int] = {"1 Mês": 30, "3 Meses": 90, "6 Meses": 180}

# ✅ NOVO: mínimos para evitar discrepância em amostras pequenas
MIN_REGISTROS_PARA_PERCENTUAL = 30   # só considera Δ% se Base e Atual >= esse valor
MIN_REGISTROS_PARA_TAXA = 30         # só considera Δ taxa (p.p.) se Base e Atual >= esse valor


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

    df["paciente_norm"] = _norm_text(df.get(PATIENT_COL, pd.Series(dtype="string")))
    df["prof_norm"] = _norm_text(df.get(PRO_COL, pd.Series(dtype="string")))
    df["setor_norm"] = _norm_text(df.get(SECTOR_COL, pd.Series(dtype="string")))
    df["convenio_norm"] = _norm_text(df.get(INSURANCE_COL, pd.Series(dtype="string")))
    df["turno_norm"] = _norm_text(df.get(SHIFT_COL, pd.Series(dtype="string")))
    df["is_falta"] = _is_falta(df.get(ABSENCE_COL, pd.Series(dtype="string")))
    return df


# =========================
# METRICS
# =========================

@dataclass
class WindowResult:
    label: str
    days: int
    base_range: Tuple[date, date]
    cur_range: Tuple[date, date]
    summary: pd.DataFrame

    by_shift_appointments: pd.DataFrame

    by_insurance_appointments: pd.DataFrame
    by_insurance_patients: pd.DataFrame
    by_insurance_no_show: pd.DataFrame

    by_sector_appointments: pd.DataFrame
    by_sector_patients: pd.DataFrame

    by_professional: pd.DataFrame

def _date_ranges(asof: date, days: int) -> Tuple[Tuple[date, date], Tuple[date, date]]:
    cur_start = asof - timedelta(days=days)
    cur_end = asof
    base_start = asof - timedelta(days=2 * days)
    base_end = asof - timedelta(days=days)
    return (base_start, base_end), (cur_start, cur_end)

def _filter_range(df: pd.DataFrame, start: date, end: date) -> pd.DataFrame:
    return df[(df[DATE_COL] >= start) & (df[DATE_COL] < end)]

def compute_summary(df: pd.DataFrame, asof: date, label: str, days: int) -> pd.DataFrame:
    (b0, b1), (c0, c1) = _date_ranges(asof, days)
    base = _filter_range(df, b0, b1)
    cur = _filter_range(df, c0, c1)

    ag_base = len(base)
    ag_cur = len(cur)

    pac_base = base["paciente_norm"].nunique(dropna=True)
    pac_cur = cur["paciente_norm"].nunique(dropna=True)

    pro_base = base["prof_norm"].nunique(dropna=True)
    pro_cur = cur["prof_norm"].nunique(dropna=True)

    falt_base = int(base["is_falta"].sum())
    falt_cur = int(cur["is_falta"].sum())

    tx_base = (falt_base / ag_base) if ag_base else None
    tx_cur = (falt_cur / ag_cur) if ag_cur else None
    delta_pp = (tx_cur - tx_base) if (tx_cur is not None and tx_base is not None) else None

    out = pd.DataFrame([{
        "Janela": label,
        "Dias": days,
        "Período Base (início)": b0,
        "Período Base (fim - exclusivo)": b1,
        "Período Atual (início)": c0,
        "Período Atual (fim - exclusivo)": c1,

        "Agendamentos (Base)": ag_base,
        "Agendamentos (Atual)": ag_cur,
        "Agendamentos (Δ abs)": ag_cur - ag_base,
        "Agendamentos (Δ %)": _safe_pct(ag_cur - ag_base, ag_base),

        "Pacientes únicos (Base) [dedup Atendido]": pac_base,
        "Pacientes únicos (Atual) [dedup Atendido]": pac_cur,
        "Pacientes únicos (Δ abs)": pac_cur - pac_base,
        "Pacientes únicos (Δ %)": _safe_pct(pac_cur - pac_base, pac_base),

        "Profissionais únicos (Base) [dedup Profissional]": pro_base,
        "Profissionais únicos (Atual) [dedup Profissional]": pro_cur,
        "Profissionais únicos (Δ abs)": pro_cur - pro_base,
        "Profissionais únicos (Δ %)": _safe_pct(pro_cur - pro_base, pro_base),

        "Faltas (Base)": falt_base,
        "Faltas (Atual)": falt_cur,
        "Faltas (Δ abs)": falt_cur - falt_base,
        "Faltas (Δ %)": _safe_pct(falt_cur - falt_base, falt_base),

        "Taxa de falta (Base)": tx_base,
        "Taxa de falta (Atual)": tx_cur,
        "Taxa de falta (Δ p.p.)": delta_pp,
    }])

    def _abs_ge(series: pd.Series, thresh: float) -> pd.Series:
        s = pd.to_numeric(series, errors="coerce")
        return s.abs().ge(thresh)

    # ✅ NOVO: exige mínimo de registros para usar Δ% e taxa
    ag_base_n = pd.to_numeric(out["Agendamentos (Base)"], errors="coerce")
    ag_cur_n = pd.to_numeric(out["Agendamentos (Atual)"], errors="coerce")
    enough_for_pct_total = (ag_base_n >= MIN_REGISTROS_PARA_PERCENTUAL) & (ag_cur_n >= MIN_REGISTROS_PARA_PERCENTUAL)
    enough_for_rate_total = (ag_base_n >= MIN_REGISTROS_PARA_TAXA) & (ag_cur_n >= MIN_REGISTROS_PARA_TAXA)

    out["Marcado como discrepante?"] = (
        # Δ abs sempre conta
        _abs_ge(out["Agendamentos (Δ abs)"], ABS_ALERT) |
        _abs_ge(out["Pacientes únicos (Δ abs)"], ABS_ALERT) |
        _abs_ge(out["Profissionais únicos (Δ abs)"], ABS_ALERT) |
        _abs_ge(out["Faltas (Δ abs)"], ABS_ALERT) |

        # Δ % só conta se tiver amostra suficiente
        (_abs_ge(out["Agendamentos (Δ %)"], PCT_ALERT) & enough_for_pct_total) |
        (_abs_ge(out["Pacientes únicos (Δ %)"], PCT_ALERT) & enough_for_pct_total) |
        (_abs_ge(out["Profissionais únicos (Δ %)"], PCT_ALERT) & enough_for_pct_total) |
        (_abs_ge(out["Faltas (Δ %)"], PCT_ALERT) & enough_for_pct_total) |

        # taxa de falta só conta se tiver amostra suficiente
        (_abs_ge(out["Taxa de falta (Δ p.p.)"], NO_SHOW_PP_ALERT) & enough_for_rate_total)
    ).fillna(False)

    return out

def compare_by_dimension(df: pd.DataFrame, asof: date, days: int, dim_col: str, metric: str) -> pd.DataFrame:
    (b0, b1), (c0, c1) = _date_ranges(asof, days)
    base = _filter_range(df, b0, b1)
    cur = _filter_range(df, c0, c1)

    def agg(d: pd.DataFrame) -> pd.DataFrame:
        g = d.groupby(dim_col, dropna=True)
        if metric == "agendamentos":
            v = g.size()
        elif metric == "pacientes_unicos":
            v = g["paciente_norm"].nunique(dropna=True)
        elif metric == "taxa_falta":
            ap = g.size()
            ft = g["is_falta"].sum()
            v = (ft / ap).replace([np.inf, -np.inf], np.nan)
        else:
            raise ValueError("Métrica desconhecida")
        return v.to_frame("valor")

    a_base = agg(base).rename(columns={"valor": "Base"})
    a_cur = agg(cur).rename(columns={"valor": "Atual"})
    out = a_base.join(a_cur, how="outer").fillna(0)

    out["Variação (Δ abs)"] = out["Atual"] - out["Base"]
    out["Variação (Δ %)"] = np.where(out["Base"] > 0, out["Variação (Δ abs)"] / out["Base"], np.nan)

    out = out.reset_index().rename(columns={dim_col: "Dimensão"})
    out["Métrica"] = metric
    out["Dias"] = days

    # ✅ NOVO: mínimos de registros por grupo
    base_n = pd.to_numeric(out["Base"], errors="coerce")
    cur_n = pd.to_numeric(out["Atual"], errors="coerce")
    enough_for_pct = (base_n >= MIN_REGISTROS_PARA_PERCENTUAL) & (cur_n >= MIN_REGISTROS_PARA_PERCENTUAL)
    enough_for_rate = (base_n >= MIN_REGISTROS_PARA_TAXA) & (cur_n >= MIN_REGISTROS_PARA_TAXA)

    if metric == "taxa_falta":
        s = pd.to_numeric(out["Variação (Δ abs)"], errors="coerce")
        out["Marcado como discrepante?"] = (s.abs().ge(NO_SHOW_PP_ALERT) & enough_for_rate).fillna(False)
    else:
        s_pct = pd.to_numeric(out["Variação (Δ %)"], errors="coerce")
        s_abs = pd.to_numeric(out["Variação (Δ abs)"], errors="coerce")
        out["Marcado como discrepante?"] = (
            (s_abs.abs().ge(ABS_ALERT)) | ((s_pct.abs().ge(PCT_ALERT)) & enough_for_pct)
        ).fillna(False)

    return out

def build_window(df: pd.DataFrame, asof: date, label: str, days: int) -> WindowResult:
    (b0, b1), (c0, c1) = _date_ranges(asof, days)
    summary = compute_summary(df, asof, label, days)

    by_shift_appointments = compare_by_dimension(df.dropna(subset=["turno_norm"]), asof, days, "turno_norm", "agendamentos")

    by_insurance_appointments = compare_by_dimension(df.dropna(subset=["convenio_norm"]), asof, days, "convenio_norm", "agendamentos")
    by_insurance_patients = compare_by_dimension(df.dropna(subset=["convenio_norm"]), asof, days, "convenio_norm", "pacientes_unicos")
    by_insurance_no_show = compare_by_dimension(df.dropna(subset=["convenio_norm"]), asof, days, "convenio_norm", "taxa_falta")

    by_sector_appointments = compare_by_dimension(df.dropna(subset=["setor_norm"]), asof, days, "setor_norm", "agendamentos")
    by_sector_patients = compare_by_dimension(df.dropna(subset=["setor_norm"]), asof, days, "setor_norm", "pacientes_unicos")

    by_prof_appt = compare_by_dimension(df.dropna(subset=["prof_norm"]), asof, days, "prof_norm", "agendamentos")
    by_prof_rate = compare_by_dimension(df.dropna(subset=["prof_norm"]), asof, days, "prof_norm", "taxa_falta")
    pro = by_prof_appt.merge(
        by_prof_rate[["Dimensão", "Base", "Atual", "Variação (Δ abs)", "Marcado como discrepante?"]],
        on="Dimensão",
        suffixes=(" (Agendamentos)", " (Taxa de falta)"),
        how="left"
    ).rename(columns={"Dimensão": "Profissional"})

    return WindowResult(
        label=label,
        days=days,
        base_range=(b0, b1),
        cur_range=(c0, c1),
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
        return abs(da) * 100.0 if not np.isnan(da) else 0.0  # p.p.

    pct_score = abs(dp) * 100.0 if not np.isnan(dp) else 0.0
    abs_score = (abs(da) / max(float(ABS_ALERT), 1.0)) * 10.0 if (not np.isnan(da) and np.isfinite(ABS_ALERT)) else 0.0
    return max(pct_score, abs_score)

def extract_top_alerts(w: WindowResult, top_n: int = 5) -> List[str]:
    alerts: List[Dict[str, Any]] = []

    def add_from(df: pd.DataFrame, dimensao_label: str, dimensao_nome: str, metric: str):
        if df is None or df.empty or "Marcado como discrepante?" not in df.columns:
            return
        d = df[df["Marcado como discrepante?"] == True].copy()
        if d.empty:
            return

        for _, r in d.iterrows():
            dim = r.get("Dimensão")
            base = r.get("Base")
            cur = r.get("Atual")
            dabs = r.get("Variação (Δ abs)")
            dpct = r.get("Variação (Δ %)")

            # ✅ NOVO: filtro por mínimo de registros no Top 5
            base_n = _to_num(base)
            cur_n = _to_num(cur)

            if metric == "taxa_falta":
                if base_n < MIN_REGISTROS_PARA_TAXA or cur_n < MIN_REGISTROS_PARA_TAXA:
                    continue
            else:
                # se a base/atual é pequena, só entra se Δ abs for grande (quando ABS_ALERT for finito)
                if base_n < MIN_REGISTROS_PARA_PERCENTUAL or cur_n < MIN_REGISTROS_PARA_PERCENTUAL:
                    if np.isfinite(ABS_ALERT) and abs(_to_num(dabs)) < float(ABS_ALERT):
                        continue
                    if not np.isfinite(ABS_ALERT):
                        # se ABS_ALERT = inf, não existe "escape" por Δ abs
                        continue

            alerts.append({
                "score": _severity(metric, dabs, dpct),
                "dimensao_label": dimensao_label,
                "dimensao_nome": dimensao_nome,
                "dim": dim,
                "metric": metric,
                "base": base,
                "cur": cur,
                "dabs": dabs,
                "dpct": dpct,
            })

    add_from(w.by_shift_appointments, "Turno", "Agendamentos", "agendamentos")
    add_from(w.by_insurance_appointments, "Convênio", "Agendamentos", "agendamentos")
    add_from(w.by_insurance_patients, "Convênio", "Pacientes únicos", "pacientes_unicos")
    add_from(w.by_insurance_no_show, "Convênio", "Taxa de falta", "taxa_falta")
    add_from(w.by_sector_appointments, "Setor", "Agendamentos", "agendamentos")
    add_from(w.by_sector_patients, "Setor", "Pacientes únicos", "pacientes_unicos")

    # Profissional (tabela mesclada)
    pro = w.by_professional.copy()
    if not pro.empty:
        if "Marcado como discrepante? (Agendamentos)" in pro.columns:
            d = pro[pro["Marcado como discrepante? (Agendamentos)"] == True].copy()
            for _, r in d.iterrows():
                base = r.get("Base (Agendamentos)")
                cur = r.get("Atual (Agendamentos)")
                base_n = _to_num(base)
                cur_n = _to_num(cur)

                # ✅ NOVO: filtro no Top 5 para profissional (agendamentos)
                if base_n < MIN_REGISTROS_PARA_PERCENTUAL or cur_n < MIN_REGISTROS_PARA_PERCENTUAL:
                    if np.isfinite(ABS_ALERT) and abs(_to_num(r.get("Variação (Δ abs) (Agendamentos)"))) < float(ABS_ALERT):
                        continue
                    if not np.isfinite(ABS_ALERT):
                        continue

                alerts.append({
                    "score": _severity("agendamentos", r.get("Variação (Δ abs) (Agendamentos)"), r.get("Variação (Δ %) (Agendamentos)")),
                    "dimensao_label": "Profissional",
                    "dimensao_nome": "Agendamentos",
                    "dim": r.get("Profissional"),
                    "metric": "agendamentos",
                    "base": base,
                    "cur": cur,
                    "dabs": r.get("Variação (Δ abs) (Agendamentos)"),
                    "dpct": r.get("Variação (Δ %) (Agendamentos)"),
                })

        if "Marcado como discrepante? (Taxa de falta)" in pro.columns:
            d = pro[pro["Marcado como discrepante? (Taxa de falta)"] == True].copy()
            for _, r in d.iterrows():
                base = r.get("Base (Taxa de falta)")
                cur = r.get("Atual (Taxa de falta)")
                base_n = _to_num(r.get("Base (Agendamentos)"))  # taxa usa tamanho do grupo (agendamentos)
                cur_n = _to_num(r.get("Atual (Agendamentos)"))

                # ✅ NOVO: filtro no Top 5 para profissional (taxa)
                if base_n < MIN_REGISTROS_PARA_TAXA or cur_n < MIN_REGISTROS_PARA_TAXA:
                    continue

                alerts.append({
                    "score": _severity("taxa_falta", r.get("Variação (Δ abs) (Taxa de falta)"), np.nan),
                    "dimensao_label": "Profissional",
                    "dimensao_nome": "Taxa de falta",
                    "dim": r.get("Profissional"),
                    "metric": "taxa_falta",
                    "base": base,
                    "cur": cur,
                    "dabs": r.get("Variação (Δ abs) (Taxa de falta)"),
                    "dpct": np.nan,
                })

    alerts = [a for a in alerts if a["score"] > 0 and a["dim"] is not None and str(a["dim"]).strip() != ""]
    alerts.sort(key=lambda x: x["score"], reverse=True)

    out: List[str] = []
    for a in alerts[:top_n]:
        dim = a["dim"]
        base = _to_num(a["base"])
        cur = _to_num(a["cur"])
        dabs = _to_num(a["dabs"])
        dpct = _to_num(a["dpct"])

        if a["metric"] == "taxa_falta":
            out.append(
                f"{a['dimensao_label']} '{dim}' — {a['dimensao_nome']} mudou de {_fmt_pct(base)} para {_fmt_pct(cur)} (Δ {_fmt_pp(dabs)})."
            )
        else:
            out.append(
                f"{a['dimensao_label']} '{dim}' — {a['dimensao_nome']}: {_fmt_int(base)} → {_fmt_int(cur)} (Δ {_fmt_int(dabs)}, {_fmt_pct(dpct)})."
            )

    if not out:
        out = ["Nenhuma discrepância relevante encontrada nesta janela com os limiares atuais (e mínimo de registros aplicado)."]

    return out

# =========================
# HTML REPORT (com abas)
# =========================


def heatmap_faltas_turno_dia(df: pd.DataFrame, start: date, end: date) -> str:
    d = df[(df[DATE_COL] >= start) & (df[DATE_COL] < end)].copy()
    d = d.dropna(subset=["turno_norm"])
    if d.empty:
        return ""

    # dia da semana (pt-BR abreviação simples)
    dow_map = {
        0: "Seg", 1: "Ter", 2: "Qua", 3: "Qui", 4: "Sex", 5: "Sáb", 6: "Dom"
    }
    d["dow"] = pd.to_datetime(d[DATE_COL]).dt.dayofweek.map(dow_map)

    pivot_total = d.pivot_table(index="turno_norm", columns="dow", values="is_falta", aggfunc="count", fill_value=0)
    pivot_falta = d.pivot_table(index="turno_norm", columns="dow", values="is_falta", aggfunc="sum", fill_value=0)

    taxa = (pivot_falta / pivot_total).replace([np.inf, -np.inf], np.nan)

    # ordena colunas Seg..Dom se existirem
    col_order = ["Seg", "Ter", "Qua", "Qui", "Sex", "Sáb", "Dom"]
    taxa = taxa[[c for c in col_order if c in taxa.columns]]

    if taxa.empty:
        return ""

    fig, ax = plt.subplots(figsize=(9, 4.5))
    im = ax.imshow(taxa.values, aspect="auto", cmap="Reds")

    ax.set_title("Heatmap — Taxa de falta (Turno × Dia da semana)")
    ax.set_xlabel("Dia da semana")
    ax.set_ylabel("Turno")

    ax.set_xticks(range(taxa.shape[1]))
    ax.set_xticklabels(taxa.columns.tolist())

    ax.set_yticks(range(taxa.shape[0]))
    ax.set_yticklabels(taxa.index.tolist())

    # anotações em %
    for i in range(taxa.shape[0]):
        for j in range(taxa.shape[1]):
            v = taxa.values[i, j]
            txt = "—" if pd.isna(v) else f"{v*100:.1f}%"
            ax.text(j, i, txt, ha="center", va="center", fontsize=9)

    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Taxa de falta")
    fig.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150)
    plt.close(fig)
    buf.seek(0)

    img_b64 = base64.b64encode(buf.read()).decode("utf-8")
    return f"<img src='data:image/png;base64,{img_b64}' style='max-width:50%; border-radius:12px; border:1px solid #eee;'/>"

# def df_to_html_table(df: pd.DataFrame, max_rows: int = 15, highlight_col: str = "Marcado como discrepante?") -> str:
#     d = df.copy()
#     if highlight_col in d.columns:
#         d[highlight_col] = d[highlight_col].astype(bool).map(_badge)
#     if len(d) > max_rows:
#         d = d.head(max_rows).copy()
#     return d.to_html(index=False, border=0, escape=False, classes="table")

# def df_to_html_table(df: pd.DataFrame, max_rows: int = 15, highlight_col: str = "Marcado como discrepante?") -> str:
#     d = df.copy()

#     # 1) badge na coluna principal (se existir)
#     if highlight_col in d.columns:
#         d[highlight_col] = d[highlight_col].astype(bool).map(_badge)

#     # 2) ✅ badge em QUALQUER coluna de "discrepante" que esteja True/False
#     #    (isso resolve 'Taxa de falta discrepante?' ficando True/False)
#     for col in d.columns:
#         if col == highlight_col:
#             continue

#         col_name = str(col).strip().lower()
#         is_discrep_col = ("discrep" in col_name) or (col_name == "marcado como discrepante?")

#         if not is_discrep_col:
#             continue

#         # tenta converter para bool (aceita True/False, 0/1, "true"/"false")
#         s = d[col]
#         if s.dtype == bool:
#             d[col] = s.map(_badge)
#         else:
#             s_norm = s.astype("string").str.strip().str.lower()
#             if s_norm.isin(["true", "false", "0", "1"]).any():
#                 d[col] = s_norm.map({
#                     "true": True, "1": True,
#                     "false": False, "0": False
#                 }).fillna(False).astype(bool).map(_badge)

#     if len(d) > max_rows:
#         d = d.head(max_rows).copy()

#     return d.to_html(index=False, border=0, escape=False, classes="table")

def df_to_html_table(df: pd.DataFrame, table_id: str, title: str, max_rows: int = 15,
                     highlight_col: str = "Marcado como discrepante?") -> str:
    d = df.copy()

    # badges
    if highlight_col in d.columns:
        d[highlight_col] = d[highlight_col].astype(bool).map(_badge)

    for col in d.columns:
        if col == highlight_col:
            continue
        col_name = str(col).strip().lower()
        if "discrep" in col_name or col_name == "marcado como discrepante?":
            s = d[col]
            if s.dtype == bool:
                d[col] = s.map(_badge)
            else:
                s_norm = s.astype("string").str.strip().str.lower()
                if s_norm.isin(["true", "false", "0", "1"]).any():
                    d[col] = s_norm.map({"true": True, "1": True, "false": False, "0": False}).fillna(False).astype(bool).map(_badge)

    # CSV (para download) - usa o DF original (sem badges), pra sair “limpo”
    csv_bytes = df.to_csv(index=False).encode("utf-8-sig")  # utf-8-sig ajuda acentos no Excel
    csv_b64 = _base64.b64encode(csv_bytes).decode("ascii")
    safe_filename = "".join([c if c.isalnum() or c in " _-." else "_" for c in title]).strip().replace(" ", "_")
    download_name = f"{safe_filename}.csv"

    # tabela (limitada visualmente)
    view = d.head(max_rows).copy() if len(d) > max_rows else d
    table_html = view.to_html(index=False, border=0, escape=False, classes="table", table_id=table_id)

    # bloco com botão + legenda
    return f"""
      <div class="tablehead">
        <div>
          <div class="tabletitle">{_html.escape(title)}</div>
          <div class="tabledesc muted">Mostrando {min(len(df), max_rows)} de {len(df)} linhas (download contém tudo).</div>
        </div>
        <a class="dlbtn" download="{_html.escape(download_name)}"
           href="data:text/csv;base64,{csv_b64}">
           Baixar Excel (CSV)
        </a>
      </div>
      {table_html}
    """

def _prep_table_generic(df: pd.DataFrame, dim_name: str, value_base: str, value_cur: str, is_rate: bool = False) -> pd.DataFrame:
    t = df.copy()
    t = t.rename(columns={"Dimensão": dim_name, "Base": value_base, "Atual": value_cur})

    if is_rate:
        t[value_base] = pd.to_numeric(t[value_base], errors="coerce").map(_fmt_pct)
        t[value_cur] = pd.to_numeric(t[value_cur], errors="coerce").map(_fmt_pct)
        t["Variação (Δ abs)"] = pd.to_numeric(t["Variação (Δ abs)"], errors="coerce").map(_fmt_pp)
        if "Variação (Δ %)" in t.columns:
            t = t.drop(columns=["Variação (Δ %)"])
    else:
        t[value_base] = pd.to_numeric(t[value_base], errors="coerce").map(_fmt_int)
        t[value_cur] = pd.to_numeric(t[value_cur], errors="coerce").map(_fmt_int)
        t["Variação (Δ abs)"] = pd.to_numeric(t["Variação (Δ abs)"], errors="coerce").map(_fmt_int)
        t["Variação (Δ %)"] = pd.to_numeric(t["Variação (Δ %)"], errors="coerce").map(_fmt_pct)

    return t

def render_report(df: pd.DataFrame, windows: Dict[str, WindowResult], asof: date, pct_alert_percent: float) -> str:
    css = f"""
    <style>
      body {{ font-family: Inter, Arial, sans-serif; margin: 26px; color: #111; line-height: 1.35; }}
      h1 {{ margin: 0 0 6px 0; font-size: 24px; }}
      h2 {{ margin-top: 28px; font-size: 18px; }}
      h3 {{ margin-top: 14px; font-size: 15px; }}
      ul {{ margin: 8px 0 0 18px; padding: 0; }}
      li {{ margin: 6px 0; }}
      .muted {{ color: #555; font-size: 13px; }}
      .note {{ background: #f7f7f9; border: 1px solid #eee; padding: 12px; border-radius: 12px; margin-top: 12px; }}
      .kpi {{ display:flex; gap: 12px; flex-wrap: wrap; margin-top: 10px; }}
      .kpi .box {{ border:1px solid #eee; border-radius: 12px; padding: 10px 12px; min-width: 260px; background: #fff; }}
      .kpi .title {{ font-size: 12px; color:#555; margin-bottom: 6px; }}
      .badge {{ display:inline-block; padding:3px 10px; border-radius:999px; font-size:12px; font-weight:700; }}
      .badge-alert {{ background:#ffe6e6; color:#8a1212; border:1px solid #ffc9c9; }}
      .badge-ok {{ background:#e8f6ea; color:#116a24; border:1px solid #ccead3; }}
      table.table {{ border-collapse: collapse; width: 100%; margin-top: 10px; }}
      table.table th, table.table td {{ border-bottom: 1px solid #eee; padding: 9px; text-align:left; font-size: 13px; vertical-align: top; }}
      table.table th {{ background: #fafafa; font-weight: 700; }}
      .section {{ border:1px solid #eee; border-radius: 14px; padding: 14px; margin-top: 12px; background:#fff; }}
      .two {{ display:grid; grid-template-columns: 1fr 1fr; gap: 14px; }}
      @media (max-width: 900px){{ .two{{ grid-template-columns: 1fr; }} }}
      .legend {{ font-size: 12px; color:#444; margin-top: 8px; }}
      .hr {{ height:1px; background:#eee; margin: 20px 0; }}
      code {{ background:#f2f2f2; padding:2px 6px; border-radius:8px; }}
      .alertbox {{ background:#fff7e6; border:1px solid #ffe1a6; border-radius: 14px; padding: 12px; }}
      .alertbox h4 {{ margin: 0 0 6px 0; font-size: 14px; }}
      .pagebreak {{ page-break-before: always; }}

      /* Abas (HTML) */
      .tabs {{ display:flex; gap: 8px; flex-wrap: wrap; margin-top: 14px; }}
      .tabbtn {{
        border: 1px solid #e6e6e6;
        background: #fafafa;
        padding: 8px 12px;
        border-radius: 12px;
        cursor: pointer;
        font-size: 13px;
        font-weight: 700;
        color: #222;
      }}
      .tabbtn.active {{
        background: #111;
        color: #fff;
        border-color: #111;
      }}
      .tabpanel {{ display: none; margin-top: 14px; }}
      .tabpanel.active {{ display: block; }}

      /* PDF: não tem JS => mostra tudo em sequência e esconde botões */
      @media print {{
        .tabs {{ display:none; }}
        .tabpanel {{ display:block; }}
      }}

      .tablehead {{ display:flex; align-items:flex-start; justify-content:space-between; gap:12px; margin-top: 10px; }}

        .tabletitle {{ font-weight: 800; font-size: 13px; margin-bottom: 2px; }}

        .dlbtn {{
        border: 1px solid #e6e6e6;
        background: #111;
        color: #fff;
        padding: 8px 12px;
        border-radius: 12px;
        text-decoration: none;
        font-size: 13px;
        font-weight: 800;
        white-space: nowrap;
        }}

        .dlbtn:hover {{ opacity: 0.9; }}

                    
    </style>
    """

    # JS só funciona no HTML (no PDF é ignorado)
    js = """
    <script>
      function openTab(tabId) {
        var panels = document.querySelectorAll('.tabpanel');
        var buttons = document.querySelectorAll('.tabbtn');
        panels.forEach(p => p.classList.remove('active'));
        buttons.forEach(b => b.classList.remove('active'));

        var panel = document.getElementById(tabId);
        if (panel) panel.classList.add('active');

        var btn = document.querySelector("[data-tab='" + tabId + "']");
        if (btn) btn.classList.add('active');
      }

      window.addEventListener('DOMContentLoaded', function() {
        // padrão: 1 mês
        openTab('tab-1-mes');
      });
    </script>
    """

    html = [f"<!doctype html><html><head><meta charset='utf-8'>{css}{js}</head><body>"]
    html.append("<h1>Relatório — Mudanças discrepantes (Agendamentos)</h1>")
    html.append(f"<div class='muted'>Data de referência (corte): <b>{asof.isoformat()}</b>.</div>")

    html.append(f"""
      <div class='note'>
        <b>Como ler este relatório</b><br/>
        • <b>Agendamentos</b>: quantidade de registros (linhas) no período.<br/>
        • <b>Pacientes únicos</b>: contagem de <code>{PATIENT_COL}</code> sem duplicatas (trim + minúsculas).<br/>
        • <b>Profissionais únicos</b>: contagem de <code>{PRO_COL}</code> sem duplicatas (trim + minúsculas).<br/>
        • <b>Faltas</b>: registros em que <code>{ABSENCE_COL}</code> = "Falta".<br/>
        • <b>Taxa de falta</b>: Faltas / Agendamentos.<br/>
        • Discrepante se: <code>Δ% ≥ {pct_alert_percent:.0f}%</code> ou <code>Δ abs ≥ {ABS_ALERT}</code> ou <code>Δ taxa de falta ≥ {int(NO_SHOW_PP_ALERT*100)} p.p.</code>.<br/>
        • <b>Mínimo de registros aplicado:</b> Δ% só conta com ≥ {MIN_REGISTROS_PARA_PERCENTUAL} (Base e Atual) e taxa só conta com ≥ {MIN_REGISTROS_PARA_TAXA}.
      </div>
    """)

    # ===== Resumo executivo =====
    html.append("<h2>Resumo executivo por janela</h2>")
    html.append("<div class='kpi'>")
    for w in windows.values():
        r = w.summary.iloc[0]
        html.append(f"""
          <div class='box'>
            <div class='title'>{r['Janela']} • {_badge(bool(r['Marcado como discrepante?']))}</div>
            <div class='muted'>Base: <b>{r['Período Base (início)']}</b>→<b>{r['Período Base (fim - exclusivo)']}</b><br/>
            Atual: <b>{r['Período Atual (início)']}</b>→<b>{r['Período Atual (fim - exclusivo)']}</b></div>
            <div class='legend'><b>Agendamentos:</b> {_fmt_int(r['Agendamentos (Base)'])} → {_fmt_int(r['Agendamentos (Atual)'])}
            (Δ {_fmt_int(r['Agendamentos (Δ abs)'])}, {_fmt_pct(r['Agendamentos (Δ %)'])})</div>
            <div class='legend'><b>Pacientes únicos:</b> {_fmt_int(r['Pacientes únicos (Base) [dedup Atendido]'])} → {_fmt_int(r['Pacientes únicos (Atual) [dedup Atendido]'])}
            (Δ {_fmt_int(r['Pacientes únicos (Δ abs)'])}, {_fmt_pct(r['Pacientes únicos (Δ %)'])})</div>
            <div class='legend'><b>Taxa de falta:</b> {_fmt_pct(r['Taxa de falta (Base)'])} → {_fmt_pct(r['Taxa de falta (Atual)'])}
            (Δ {_fmt_pp(r['Taxa de falta (Δ p.p.)'])})</div>
          </div>
        """)
    html.append("</div>")

    html.append("<div class='hr'></div>")
    html.append("<h2>Detalhamento</h2>")

    # ===== Abas do detalhamento =====
    # mapeia labels esperados
    # (se por algum motivo mudar o texto, ainda funciona usando o dicionário windows)
    tab_map = [
        ("tab-1-mes", "1 Mês"),
        ("tab-3-meses", "3 Meses"),
        ("tab-6-meses", "6 Meses"),
    ]

    html.append("<div class='tabs'>")
    for tab_id, label in tab_map:
        html.append(f"<button class='tabbtn' data-tab='{tab_id}' onclick=\"openTab('{tab_id}')\">{label}</button>")
    html.append("</div>")

    # helper interno: renderiza um painel do detalhamento (reaproveita sua lógica atual)
    def _render_window_detail(df: pd.DataFrame, w: WindowResult, label: str) -> str:
        (b0, b1) = w.base_range
        (c0, c1) = w.cur_range

        parts = []

        top5 = extract_top_alerts(w, top_n=5)

        top5_html = "<ul>" + "".join([f"<li>{item}</li>" for item in top5]) + "</ul>"

        
        turno_raw = w.by_shift_appointments.sort_values("Marcado como discrepante?", ascending=False)
        conv_ag_raw = w.by_insurance_appointments.sort_values("Marcado como discrepante?", ascending=False)
        conv_pac_raw = w.by_insurance_patients.sort_values("Marcado como discrepante?", ascending=False)
        conv_taxa_raw = w.by_insurance_no_show.sort_values("Marcado como discrepante?", ascending=False)
        setor_ag_raw = w.by_sector_appointments.sort_values("Marcado como discrepante?", ascending=False)
        setor_pac_raw = w.by_sector_patients.sort_values("Marcado como discrepante?", ascending=False)

        turno = _prep_table_generic(turno_raw, "Turno", "Agendamentos (Base)", "Agendamentos (Atual)", is_rate=False)
        conv_ag = _prep_table_generic(conv_ag_raw, "Convênio", "Agendamentos (Base)", "Agendamentos (Atual)", is_rate=False)
        conv_pac = _prep_table_generic(conv_pac_raw, "Convênio", "Pacientes únicos (Base)", "Pacientes únicos (Atual)", is_rate=False)
        conv_taxa = _prep_table_generic(conv_taxa_raw, "Convênio", "Taxa de falta (Base)", "Taxa de falta (Atual)", is_rate=True)
        setor_ag = _prep_table_generic(setor_ag_raw, "Setor", "Agendamentos (Base)", "Agendamentos (Atual)", is_rate=False)
        setor_pac = _prep_table_generic(setor_pac_raw, "Setor", "Pacientes únicos (Base)", "Pacientes únicos (Atual)", is_rate=False)

        pro = w.by_professional.copy()
        rename_map = {
            "Base (Agendamentos)": "Agendamentos (Base)",
            "Atual (Agendamentos)": "Agendamentos (Atual)",
            "Variação (Δ abs) (Agendamentos)": "Variação agendamentos (Δ abs)",
            "Variação (Δ %) (Agendamentos)": "Variação agendamentos (Δ %)",
            "Base (Taxa de falta)": "Taxa de falta (Base)",
            "Atual (Taxa de falta)": "Taxa de falta (Atual)",
            "Variação (Δ abs) (Taxa de falta)": "Variação taxa (Δ p.p.)",
            "Marcado como discrepante? (Taxa de falta)": "Taxa de falta discrepante?",
            "Marcado como discrepante? (Agendamentos)": "Agendamentos discrepantes?",
        }
        for k, v in rename_map.items():
            if k in pro.columns:
                pro = pro.rename(columns={k: v})

        for col in ["Agendamentos (Base)", "Agendamentos (Atual)", "Variação agendamentos (Δ abs)"]:
            if col in pro.columns:
                pro[col] = pd.to_numeric(pro[col], errors="coerce").map(_fmt_int)
        if "Variação agendamentos (Δ %)" in pro.columns:
            pro["Variação agendamentos (Δ %)"] = pd.to_numeric(pro["Variação agendamentos (Δ %)"], errors="coerce").map(_fmt_pct)
        for col in ["Taxa de falta (Base)", "Taxa de falta (Atual)"]:
            if col in pro.columns:
                pro[col] = pd.to_numeric(pro[col], errors="coerce").map(_fmt_pct)
        if "Variação taxa (Δ p.p.)" in pro.columns:
            pro["Variação taxa (Δ p.p.)"] = pd.to_numeric(pro["Variação taxa (Δ p.p.)"], errors="coerce").map(_fmt_pp)

        if "Agendamentos discrepantes?" in pro.columns:
            pro = pro.sort_values("Agendamentos discrepantes?", ascending=False)
            highlight = "Agendamentos discrepantes?"
        elif "Taxa de falta discrepante?" in pro.columns:
            pro = pro.sort_values("Taxa de falta discrepante?", ascending=False)
            highlight = "Taxa de falta discrepante?"
        else:
            highlight = "Marcado como discrepante?"

        pro_cols = [c for c in [
            "Profissional",
            "Agendamentos (Base)", "Agendamentos (Atual)", "Variação agendamentos (Δ abs)", "Variação agendamentos (Δ %)",
            "Taxa de falta (Base)", "Taxa de falta (Atual)", "Variação taxa (Δ p.p.)",
            "Agendamentos discrepantes?", "Taxa de falta discrepante?",
        ] if c in pro.columns]

        parts.append(f"<div class='muted'>Base: <b>{b0}</b>→<b>{b1}</b> • Atual: <b>{c0}</b>→<b>{c1}</b></div>")

        parts.append("<div class='section alertbox'>")
        parts.append("<h4>Top 5 alertas desta janela</h4>")
        parts.append(top5_html)
        parts.append("</div>")

        parts.append("<div class='two'>")
        parts.append("<div class='section'><h3>Agendamentos por Turno</h3>" +
                     df_to_html_table(turno[["Turno","Agendamentos (Base)","Agendamentos (Atual)","Variação (Δ abs)","Variação (Δ %)","Marcado como discrepante?"]], 
                                    table_id=f"turno_{label.replace(' ','_')}",
                                    title=f"{label} — Agendamentos por Turno",
                                    max_rows=15) +
                     "</div>")
        parts.append("<div class='section'><h3>Convênio — Agendamentos</h3>" +
                     df_to_html_table(conv_ag[["Convênio","Agendamentos (Base)","Agendamentos (Atual)","Variação (Δ abs)","Variação (Δ %)","Marcado como discrepante?"]], 
                                    table_id=f"conv_ag_{label.replace(' ','_')}",
                                    title=f"{label} — Convênio — Agendamentos",
                                    max_rows=15) +
                     "</div>")
        parts.append("</div>")

        parts.append("<div class='two'>")
        parts.append("<div class='section'><h3>Setor — Agendamentos</h3>" +
                     df_to_html_table(setor_ag[["Setor","Agendamentos (Base)","Agendamentos (Atual)","Variação (Δ abs)","Variação (Δ %)","Marcado como discrepante?"]], 
                                      table_id=f"setor_ag_{label.replace(' ','_')}",
                                      title=f"{label} — Setor — Agendamentos",
                                      max_rows=15) +
                     "</div>")
        parts.append("<div class='section'><h3>Setor — Pacientes únicos</h3>" +
                     df_to_html_table(setor_pac[["Setor","Pacientes únicos (Base)","Pacientes únicos (Atual)","Variação (Δ abs)","Variação (Δ %)","Marcado como discrepante?"]], 
                                      table_id=f"setor_pac_{label.replace(' ','_')}",
                                      title=f"{label} — Setor — Pacientes únicos",
                                      max_rows=15) +
                     "</div>")
        parts.append("</div>")

        parts.append("<div class='two'>")
        parts.append("<div class='section'><h3>Convênio — Pacientes únicos</h3>" +
                     df_to_html_table(conv_pac[["Convênio","Pacientes únicos (Base)","Pacientes únicos (Atual)","Variação (Δ abs)","Variação (Δ %)","Marcado como discrepante?"]], 
                                      table_id=f"conv_pac_{label.replace(' ','_')}",
                                      title=f"{label} — Convênio — Pacientes únicos",
                                      max_rows=15) +
                     "</div>")
        parts.append("<div class='section'><h3>Convênio — Taxa de falta</h3>" +
                     df_to_html_table(conv_taxa[["Convênio","Taxa de falta (Base)","Taxa de falta (Atual)","Variação (Δ abs)","Marcado como discrepante?"]], 
                                      table_id=f"conv_taxa_{label.replace(' ','_')}",
                                      title=f"{label} — Convênio — Taxa de falta",
                                      max_rows=15) +
                     "</div>")
        parts.append("</div>")

        parts.append("<div class='section'><h3>Por Profissional — Agendamentos e Taxa de falta</h3>" +
                     df_to_html_table(pro[pro_cols], 
                                      table_id=f"pro_{label.replace(' ','_')}",
                                      title=f"{label} — Por Profissional — Agendamentos e Taxa de falta",
                                      max_rows=15,
                                      highlight_col=highlight,) +
                     "</div>")
        
        # Heatmap (janela ATUAL)
        heat = heatmap_faltas_turno_dia(df, c0, c1)
        if heat:
            parts.append("<div class='section'><h3>Heatmap — Taxa de falta por Turno e Dia da semana (janela atual)</h3>")
            parts.append("<div class='muted'>Ajuda a identificar padrões recorrentes de falta por dia e turno.</div>")
            parts.append(heat)
            parts.append("</div>")

        return "\n".join(parts)





    # cria os painéis (1/3/6)
    for tab_id, label in tab_map:
        if label not in windows:
            # se não existir, cria painel vazio (evita quebrar)
            html.append(f"<div class='tabpanel' id='{tab_id}'><div class='section'>Sem dados para: {label}</div></div>")
            continue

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

def run_report(*, asof: date, pct_discrepancy_percent: float, make_pdf: bool = True) -> Dict[str, str]:
    global PCT_ALERT
    PCT_ALERT = pct_discrepancy_percent / 100.0

    min_date = asof - timedelta(days=360)
    df = load_data(DB_URL, TABLE_NAME, min_date=min_date)

    windows: Dict[str, WindowResult] = {}
    for label, days in WINDOWS_DAYS.items():
        windows[label] = build_window(df, asof, label, days)

    html = render_report(df, windows, asof, pct_alert_percent=pct_discrepancy_percent)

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

if __name__ == "__main__":
    ASOF = date(2025, 12, 31)

    # thresholds (você já estava setando aqui)
    PCT_ALERT = 0.25
    ABS_ALERT = np.inf
    NO_SHOW_PP_ALERT = 0.10
    DISCREPANCY_PERCENT = 25.0

    # ✅ você pode ajustar os mínimos aqui também, se quiser:
    MIN_REGISTROS_PARA_PERCENTUAL = 30
    MIN_REGISTROS_PARA_TAXA = 30

    

    paths = run_report(asof=ASOF, pct_discrepancy_percent=DISCREPANCY_PERCENT, make_pdf=False)
    print(f"OK! HTML: {paths['html']}")
    print(f"OK! PDF:  {paths.get('pdf', '—')}")

