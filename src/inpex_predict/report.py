"""Report: Markdown summary (Japanese), CSV tables, PNG charts and the model artifact."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .config import ANCHOR_LABELS_JA, FREQ_DEFAULTS  # noqa: E402
from .model import (  # noqa: E402
    MAX_HALF_LIFE_YEARS,
    UNIDENTIFIED_HALF_LIFE_YEARS,
    FittedModel,
    ModelSpec,
    half_life_interval,
)
from .pipeline import RunResult, scenario_grids  # noqa: E402

# chart palette (validated: two categorical slots, light surface)
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
BASELINE = "#c3c2b7"
SERIES_1 = "#2a78d6"
SERIES_2 = "#eb6834"
SERIES_3 = "#1baf7a"  # below 3:1 contrast: always paired with a legend entry and a text label

OIL_NAMES = {"brent": "Brent", "wti": "WTI"}


# ---------------------------------------------------------------------------------------------
# labels
# ---------------------------------------------------------------------------------------------
def model_label(name: str) -> str:
    if name == "rw":
        return "ランダムウォーク（基準）"
    if name == "rw+ols":
        return "ランダムウォーク＋回帰（基準）"
    spec = ModelSpec.from_name(name)
    beta = "時変弾性" if spec.tvp else "固定弾性"
    extra = "・水準一定" if spec.level == "const" else ""
    if not spec.ar:
        extra += "・乖離の平均回帰なし"
    if spec.noise:
        extra += "・観測ノイズあり"
    return f"{ANCHOR_LABELS_JA[spec.anchor]}・{beta}{extra}"


def _period_offset(freq: str, h: int):
    return {"D": pd.offsets.BDay(h), "W": pd.DateOffset(weeks=h), "M": pd.DateOffset(months=h)}[freq]


def _fmt_yen(v: float) -> str:
    return "–" if v is None or not np.isfinite(v) else f"{v:,.0f}"


def _fmt(v: float, digits: int = 3) -> str:
    return "–" if v is None or not np.isfinite(v) else f"{v:.{digits}f}"


def _md_table(frame: pd.DataFrame) -> str:
    cols = [str(c) for c in frame.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, row in frame.iterrows():
        lines.append("| " + " | ".join(str(v) for v in row.to_numpy()) + " |")
    return "\n".join(lines)


# ---------------------------------------------------------------------------------------------
# charts
# ---------------------------------------------------------------------------------------------
def _axes(ax, title: str, ylabel: str = ""):
    ax.set_facecolor(SURFACE)
    ax.set_title(title, loc="left", color=INK, fontsize=11)
    ax.set_ylabel(ylabel, color=INK_2, fontsize=9)
    ax.grid(True, axis="y", color=GRID, linewidth=0.8, linestyle="-")
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(BASELINE)
    ax.tick_params(colors=INK_2, labelsize=8)


def _figure(nrows: int = 1, height: float = 4.2):
    fig, axes = plt.subplots(nrows, 1, figsize=(10, height), sharex=True, squeeze=False)
    fig.patch.set_facecolor(SURFACE)
    return fig, axes[:, 0]


def _legend(ax):
    leg = ax.legend(loc="upper left", frameon=False, fontsize=8)
    for text in leg.get_texts():
        text.set_color(INK_2)


def chart_fair_value(fv: pd.DataFrame, path: Path, oil_name: str, longrun: pd.DataFrame | None = None,
                     longrun_name: str = ""):
    fig, (ax,) = _figure()
    ax.fill_between(fv.index, fv["fair_value_lo90"], fv["fair_value_hi90"], color=SERIES_2, alpha=0.12, linewidth=0,
                    label="Fair value 90% band")
    ax.plot(fv.index, fv["fair_value"], color=SERIES_2, linewidth=1.6, label=f"Fair value ({oil_name}, USD/JPY)")
    if longrun is not None:
        ax.plot(longrun.index, longrun["fair_value"], color=SERIES_3, linewidth=1.6,
                label=f"Long-run fair value ({longrun_name})")
        last = longrun["fair_value"].dropna()
        if len(last):
            ax.annotate(" long-run", (last.index[-1], last.iloc[-1]), color=INK_2, fontsize=8, va="center")
    ax.plot(fv.index, fv["price"], color=SERIES_1, linewidth=1.6, label="Share price")
    _axes(ax, "INPEX share price and fair value (real-time filtered estimate)", "JPY (split-adjusted)")
    _legend(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=130, facecolor=SURFACE)
    plt.close(fig)


def chart_elasticities(states: pd.DataFrame, path: Path, oil_name: str, tvp: bool):
    fig, axes = _figure(2, 6.0)
    kind = "smoothed" if tvp else "constant-elasticity model"
    for ax, col, title in (
        (axes[0], "beta_oil", f"Elasticity of fair value to {oil_name} ({kind}, 95% band)"),
        (axes[1], "beta_usdjpy", f"Elasticity of fair value to USD/JPY ({kind}, 95% band)"),
    ):
        mean, sd = states[col], states[f"{col}_sd"]
        ax.fill_between(states.index, mean - 1.96 * sd, mean + 1.96 * sd, color=SERIES_1, alpha=0.12, linewidth=0)
        ax.plot(states.index, mean, color=SERIES_1, linewidth=1.6)
        ax.axhline(0.0, color=BASELINE, linewidth=0.8)
        _axes(ax, title)
    fig.tight_layout()
    fig.savefig(path, dpi=130, facecolor=SURFACE)
    plt.close(fig)


def chart_deviation(fv: pd.DataFrame, dev_sd: float, path: Path):
    fig, (ax,) = _figure()
    pct = fv["deviation_pct"]
    if np.isfinite(dev_sd) and dev_sd > 0:
        for k, alpha in ((2, 0.06), (1, 0.10)):
            lo, hi = 100 * (np.exp(-k * dev_sd) - 1), 100 * (np.exp(k * dev_sd) - 1)
            ax.axhspan(lo, hi, color=MUTED, alpha=alpha, linewidth=0)
        ax.text(fv.index[0], 100 * (np.exp(2 * dev_sd) - 1), " ±2σ", color=INK_2, fontsize=8, va="bottom")
        ax.text(fv.index[0], 100 * (np.exp(dev_sd) - 1), " ±1σ", color=INK_2, fontsize=8, va="bottom")
    ax.axhline(0.0, color=BASELINE, linewidth=0.8)
    ax.plot(fv.index, pct, color=SERIES_1, linewidth=1.6)
    _axes(ax, "Share price minus fair value (%, real-time filtered estimate)", "%")
    fig.tight_layout()
    fig.savefig(path, dpi=130, facecolor=SURFACE)
    plt.close(fig)


def chart_forecast(fitted: FittedModel, fan: pd.DataFrame, freq: str, path: Path, history: int):
    hist = fitted.table["price"].iloc[-history:]
    last = fitted.table.index[-1]
    dates = [last + _period_offset(freq, int(h)) for h in fan["h"]]
    fig, (ax,) = _figure()
    ax.fill_between(dates, fan["expected_lo90"], fan["expected_hi90"], color=SERIES_2, alpha=0.10, linewidth=0,
                    label="90% interval")
    ax.fill_between(dates, fan["expected_lo50"], fan["expected_hi50"], color=SERIES_2, alpha=0.20, linewidth=0,
                    label="50% interval")
    ax.plot(dates, fan["expected"], color=SERIES_2, linewidth=1.6, label="Forecast (median)")
    ax.plot(hist.index, hist.to_numpy(), color=SERIES_1, linewidth=1.6, label="Share price")
    _axes(ax, "Forecast of the share price (oil and USD/JPY as random walks)", "JPY")
    _legend(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=130, facecolor=SURFACE)
    plt.close(fig)


# ---------------------------------------------------------------------------------------------
# tables
# ---------------------------------------------------------------------------------------------
def params_frame(fitted: dict[str, FittedModel]) -> pd.DataFrame:
    rows = []
    for name, f in fitted.items():
        p = f.params
        states = f.states(smoothed=False).iloc[-1]
        rows.append(
            {
                "model": name,
                "loglik": f.llf,
                "aic": f.aic,
                "sd_level": np.sqrt(p.get("sigma2.level", 0.0)),
                "sd_beta_oil": np.sqrt(p.get("sigma2.beta.0", 0.0)),
                "sd_beta_usdjpy": np.sqrt(p.get("sigma2.beta.1", 0.0)),
                "phi": f.phi if f.has_deviation else np.nan,
                "sd_dev_innovation": np.sqrt(p["sigma2.dev"]) if f.spec.ar else np.nan,
                "deviation_sd": f.deviation_sd,
                "half_life": f.half_life if f.has_deviation else np.nan,
                "beta_oil_last": states["beta_oil"],
                "beta_usdjpy_last": states["beta_usdjpy"],
                "fair_value_identified": f.fair_value_identified,
                "converged": f.converged,
            }
        )
    return pd.DataFrame(rows)


def _metrics_md(metrics: pd.DataFrame, kind: str, h: int, unit: str) -> str:
    m = metrics[(metrics["kind"] == kind) & (metrics["h"] == h)].copy()
    m = m.sort_values("lps", ascending=False)
    out = pd.DataFrame(
        {
            "モデル": [f"{model_label(x)} (`{x}`)" for x in m["model"]],
            "RMSE(%)": [_fmt(100 * v, 2) for v in m["rmse"]],
            "RMSE/RW": [_fmt(v, 3) for v in m["rmse_vs_rw"]],
            "対数予測密度": [_fmt(v, 3) for v in m["lps"]],
            "90%区間の的中率": [_fmt(100 * v, 1) + "%" for v in m["cover90"]],
            "DM検定 p値(対RW)": [_fmt(v, 3) for v in m["dm_pvalue"]],
        }
    )
    n = int(m["n"].iloc[0]) if len(m) else 0
    return f"評価件数: {n}\n\n" + _md_table(out)


def _longrun_model(result: RunResult) -> str | None:
    """Best identified constant-level model (by nowcast LPS), unless the selected model already is one."""
    if result.best.spec.level == "const":
        return None
    now = result.metrics[result.metrics["kind"] == "nowcast"].set_index("model")["lps"]
    names = [n for n, f in result.fitted.items() if f.spec.level == "const" and f.fair_value_identified]
    names = [n for n in names if n in now.index]
    return max(names, key=lambda n: now[n]) if names else None


def latest_fair_values(result: RunResult) -> pd.DataFrame:
    """Latest real-time fair value of every model whose fair value is identified."""
    now = result.metrics[result.metrics["kind"] == "nowcast"].set_index("model")["lps"]
    rows = []
    for name, f in result.fitted.items():
        if not f.fair_value_identified:
            continue
        last = f.fair_value(smoothed=False).iloc[-1]
        rows.append(
            {
                "model": name,
                "fair_value": last["fair_value"],
                "fair_value_lo90": last["fair_value_lo90"],
                "fair_value_hi90": last["fair_value_hi90"],
                "deviation_pct": last["deviation_pct"],
                "half_life": f.half_life if f.has_deviation else np.nan,
                "nowcast_lps": now.get(name, np.nan),
            }
        )
    return pd.DataFrame(rows).sort_values("nowcast_lps", ascending=False).reset_index(drop=True)


def valuation_by_year(table: pd.DataFrame) -> pd.DataFrame:
    """PBR (price / BPS) and forward PER (price / company forecast EPS) summarised per year."""
    eps = table["fwd_eps"].where(table["fwd_eps"] > 0)
    df = pd.DataFrame({"pbr": table["price"] / table["bps"], "per": table["price"] / eps}, index=table.index)
    g = df.groupby(df.index.year)
    out = pd.DataFrame(
        {
            "periods": g.size(),
            "pbr_median": g["pbr"].median(),
            "pbr_min": g["pbr"].min(),
            "pbr_max": g["pbr"].max(),
            "per_median": g["per"].median(),
            "per_min": g["per"].min(),
            "per_max": g["per"].max(),
            "per_missing": g["per"].apply(lambda v: int(v.isna().sum())),
        }
    )
    out.index.name = "year"
    return out.reset_index()


# ---------------------------------------------------------------------------------------------
# report
# ---------------------------------------------------------------------------------------------
def write_report(result: RunResult, out_dir: str | Path, *, oil_grid=None, fx_grid=None) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    best = result.best
    freq = result.freq
    fd = FREQ_DEFAULTS[freq]
    unit = fd.unit_ja
    oil_key = result.meta.get("oil", "brent")
    oil_name = OIL_NAMES.get(oil_key, oil_key)
    synthetic = bool(result.meta.get("synthetic"))

    # ---- tables
    fv_rt = best.fair_value(smoothed=False)
    fv_sm = best.fair_value(smoothed=True)
    st_rt = best.states(smoothed=False)
    st_sm = best.states(smoothed=True)
    fair = pd.DataFrame(
        {
            "price": fv_rt["price"],
            "fair_value_realtime": fv_rt["fair_value"],
            "fair_value_realtime_lo90": fv_rt["fair_value_lo90"],
            "fair_value_realtime_hi90": fv_rt["fair_value_hi90"],
            "deviation_pct_realtime": fv_rt["deviation_pct"],
            "deviation_z_realtime": fv_rt["deviation_z"],
            "fair_value_smoothed": fv_sm["fair_value"],
            "deviation_pct_smoothed": fv_sm["deviation_pct"],
            "beta_oil_realtime": st_rt["beta_oil"],
            "beta_usdjpy_realtime": st_rt["beta_usdjpy"],
            "beta_oil_smoothed": st_sm["beta_oil"],
            "beta_usdjpy_smoothed": st_sm["beta_usdjpy"],
            "oil": np.exp(best.X[:, 0]),
            "usdjpy": np.exp(best.X[:, 1]),
        },
        index=best.table.index,
    )
    fair.to_csv(out / "fair_value.csv", float_format="%.6g")
    result.table.to_csv(out / "dataset.csv", float_format="%.6g")
    result.preds.to_csv(out / "backtest_predictions.csv", index=False, float_format="%.6g")
    result.metrics.to_csv(out / "backtest_metrics.csv", index=False, float_format="%.6g")
    params = params_frame(result.fitted)
    params.to_csv(out / "model_params.csv", index=False, float_format="%.6g")
    if len(result.phi_profile):
        result.phi_profile.to_csv(out / "phi_profile.csv", index=False, float_format="%.6g")
    if len(result.fundamentals):
        result.fundamentals.to_csv(out / "fundamentals.csv", index=False, float_format="%.6g")
    latest = latest_fair_values(result)
    latest.to_csv(out / "latest_fair_values.csv", index=False, float_format="%.6g")
    valuation = valuation_by_year(result.table)
    valuation.to_csv(out / "valuation_by_year.csv", index=False, float_format="%.6g")

    horizons = list(result.cfg.horizons)
    fc = best.forecast([0, *horizons])
    fc.insert(1, "date", [best.table.index[-1] + _period_offset(freq, int(h)) for h in fc["h"]])
    fc.to_csv(out / "forecast.csv", index=False, float_format="%.6g")

    oil_grid, fx_grid = scenario_grids(best, oil_grid, fx_grid)
    grid = best.scenario_grid(oil_grid, fx_grid, horizon=0)
    grid.to_csv(out / "scenario_grid.csv", index=False, float_format="%.6g")

    artifact = best.to_artifact()
    artifact.update({"freq": freq, "oil": oil_key, "synthetic": synthetic, "created_at": datetime.now().isoformat(timespec="seconds")})
    (out / "model.json").write_text(json.dumps(artifact, ensure_ascii=False, indent=2), encoding="utf-8")

    # ---- charts
    longrun_name = _longrun_model(result)
    chart_fair_value(
        fv_rt,
        out / "fair_value.png",
        oil_name,
        longrun=result.fitted[longrun_name].fair_value(smoothed=False) if longrun_name else None,
        longrun_name=longrun_name or "",
    )
    chart_elasticities(st_sm, out / "elasticities.png", oil_name, best.spec.tvp)
    chart_deviation(fv_rt, best.deviation_sd if best.has_deviation else float("nan"), out / "deviation.png")
    fan = best.forecast(list(range(0, max(horizons) + 1)))
    history = {"D": 250, "W": 104, "M": 36}[freq]
    chart_forecast(best, fan, freq, out / "forecast.png", history=min(len(best.table), history))

    # ---- markdown
    last = fv_rt.iloc[-1]
    last_date = best.table.index[-1].date()
    st_last = st_rt.iloc[-1]
    b_oil, b_fx = float(st_last["beta_oil"]), float(st_last["beta_usdjpy"])
    lines: list[str] = []
    title = "INPEX（1605）理論株価・予測レポート"
    if synthetic:
        title += "【合成データによるデモ】"
    lines += [f"# {title}", ""]
    if synthetic:
        lines += [
            "> **注意: このレポートは動作確認用の合成データで作成しています。数値は INPEX の実際の株価・財務とは無関係です。**",
            "",
        ]
    lines += [
        f"- 作成日時: {datetime.now():%Y-%m-%d %H:%M}",
        f"- データ最終日: {last_date}（{fd.label_ja}、{len(best.table)} 期間: {best.table.index[0].date()}〜{last_date}）",
        f"- 原油: {oil_name}（{result.meta.get('sources', {}).get('oil', '')}）、ドル円: {result.meta.get('sources', {}).get('usdjpy', '')}",
        f"- 株価・財務: {result.meta.get('sources', {}).get('prices', '')}, {result.meta.get('sources', {}).get('fins', '')}",
        "",
        "## 結論",
        "",
        f"- **選択モデル**: {model_label(result.selected)}（`{result.selected}`、選定基準 `{result.select_by}`）"
        + (
            f"。乖離が平均回帰せず理論株価を識別できない {len(result.excluded)} モデル"
            f"（{', '.join(f'`{m}`' for m in result.excluded)}）は選択対象から除外"
            if result.excluded
            else ""
        ),
        f"- **最新の理論株価**: {_fmt_yen(last['fair_value'])} 円（90%区間 {_fmt_yen(last['fair_value_lo90'])}〜{_fmt_yen(last['fair_value_hi90'])} 円）"
        f"。実際の株価 {_fmt_yen(last['price'])} 円との乖離は {_fmt(last['deviation_pct'], 1)}%（{_fmt(last['deviation_z'], 2)}σ）。",
    ]
    if longrun_name:
        lr = result.fitted[longrun_name]
        lr_last = lr.fair_value(smoothed=False).iloc[-1]
        lines.append(
            f"- **長期の理論株価（参考）**: {_fmt_yen(lr_last['fair_value'])} 円"
            f"（90%区間 {_fmt_yen(lr_last['fair_value_lo90'])}〜{_fmt_yen(lr_last['fair_value_hi90'])} 円、"
            f"株価との乖離 {_fmt(lr_last['deviation_pct'], 1)}%）。{model_label(longrun_name)}（`{longrun_name}`）による、"
            f"評価水準が長期的に一定と仮定した場合の値で、乖離の半減期は {_fmt(lr.half_life, 1)} {unit}です。"
        )
    if best.has_deviation:
        low, high, low_open, high_open = half_life_interval(result.phi_profile)
        if np.isfinite(low):
            low_txt = f"{_fmt(low, 1)} {unit}" + ("以下" if low_open else "")
            high_txt = f"{_fmt(high, 1)} {unit}" + ("以上（上限は特定できず）" if high_open else "")
            ci = f"、95%信頼区間 {low_txt}〜{high_txt}（プロファイル尤度）"
        else:
            ci = ""
        lines.append(
            f"- **乖離の平均回帰**: φ = {_fmt(best.phi, 3)}、半減期 {_fmt(best.half_life, 1)} {unit}{ci}"
            f"。半減期は乖離が半分になるまでの期間の推定値です。"
        )
    elif best.spec.ar:
        lines.append(
            "- **乖離の平均回帰**: 乖離成分の大きさがほぼ 0 と推定されたため、平均回帰の速さ（φ）は識別できませんでした。"
        )
    hold = {"none": "", "bps": "BPSを一定とした場合、", "eps": "予想EPSを一定とした場合、"}[best.spec.anchor]
    lines.append(
        f"- **最新の弾性値**: 原油 {_fmt(b_oil, 2)}、ドル円 {_fmt(b_fx, 2)}"
        f"（{hold}{oil_name}が1%上昇すると理論株価は約{_fmt(b_oil, 2)}%、ドル円が1%円安になると約{_fmt(b_fx, 2)}%変化）。"
    )
    fc_h = fc[fc["h"] > 0]
    fc_desc = "、".join(
        f"{int(r.h)}{unit}先 {_fmt_yen(r.expected)} 円（90%区間 {_fmt_yen(r.expected_lo90)}〜{_fmt_yen(r.expected_hi90)}）"
        for r in fc_h.itertuples()
    )
    lines.append(f"- **予測（中央値）**: {fc_desc}。原油・ドル円は現在値からのランダムウォークと仮定。")

    nowcast = result.metrics[(result.metrics["kind"] == "nowcast")].set_index("model")
    if result.selected in nowcast.index and "rw" in nowcast.index:
        r = nowcast.loc[result.selected]
        lines.append(
            f"- **説明力（アウトオブサンプル）**: ナウキャスト誤差（RMSE）はランダムウォークの {_fmt(r['rmse_vs_rw'], 3)} 倍"
            f"（DM検定 p = {_fmt(r['dm_pvalue'], 3)}）。1未満なら当{unit}の原油・ドル円で株価の動きを説明できていることを示します。"
        )
    fcm = result.metrics[(result.metrics["kind"] == "forecast") & (result.metrics["model"] == result.selected)]
    if len(fcm):
        parts = [
            f"{int(r.h)}{unit}先 {_fmt(r.rmse_vs_rw, 3)} 倍（p = {_fmt(r.dm_pvalue, 3)}）" for r in fcm.sort_values("h").itertuples()
        ]
        wins = fcm[(fcm["rmse_vs_rw"] < 1) & (fcm["dm_pvalue"] < 0.05)]
        verdict = (
            "ランダムウォークを有意水準5%で上回った期間: " + "、".join(f"{int(h)}{unit}先" for h in wins["h"])
            if len(wins)
            else "いずれの期間でもランダムウォークを有意に上回ってはいません（乖離の平均回帰による予測力は確認できていません）"
        )
        lines.append("- **予測力（アウトオブサンプル）**: RMSE はランダムウォークの " + "、".join(parts) + f"。{verdict}。")
    lines.append("")

    lines += [
        "![fair value](fair_value.png)",
        "",
        "## 1. モデル比較（アウトオブサンプル）",
        "",
        f"最初の {result.cfg.min_train} {unit}で推定し、以後 {result.cfg.refit_every} {unit}ごとにその時点までのデータだけで"
        "パラメータを再推定しました（拡大ウィンドウ）。すべてのモデルを同じ評価対象で比較しています。",
        "",
        "- **RMSE(%)**: 対数株価の予測誤差の二乗平均平方根（×100 でおおむね%）。小さいほど良い。",
        "- **RMSE/RW**: ランダムウォーク（前期の株価をそのまま予測値とする）との比。1未満ならランダムウォークより良い。",
        "- **対数予測密度**: 予測分布の当てはまり（大きいほど良い）。点予測だけでなく予測区間の幅の妥当性も反映します。",
        "- **90%区間の的中率**: 90%予測区間に実績が入った割合。90%に近いほど区間の幅が適切。",
        "- **DM検定 p値**: ランダムウォークと二乗誤差に差がないという帰無仮説の Diebold-Mariano 検定（HLN補正）。",
        "",
        f"### 1-1. ナウキャスト（前{unit}までの情報＋当{unit}の原油・ドル円から当{unit}の株価を推定）",
        "",
        _metrics_md(result.metrics, "nowcast", 1, unit),
        "",
        f"### 1-2. 予測（原油・ドル円の将来値は未知として h {unit}先を予測）",
        "",
    ]
    for h in horizons:
        lines += [f"**h = {h} {unit}**", "", _metrics_md(result.metrics, "forecast", h, unit), ""]

    lines += ["## 2. 推定結果（全期間で推定）", ""]
    ptab = params.copy()
    ptab_md = pd.DataFrame(
        {
            "モデル": [f"`{m}`" for m in ptab["model"]],
            "対数尤度": [_fmt(v, 1) for v in ptab["loglik"]],
            "AIC": [_fmt(v, 1) for v in ptab["aic"]],
            "水準の変動(σ)": [_fmt(v, 4) for v in ptab["sd_level"]],
            "原油弾性の変動(σ)": [_fmt(v, 4) for v in ptab["sd_beta_oil"]],
            "ドル円弾性の変動(σ)": [_fmt(v, 4) for v in ptab["sd_beta_usdjpy"]],
            "φ": [_fmt(v, 3) for v in ptab["phi"]],
            f"半減期({unit})": [_fmt(v, 1) for v in ptab["half_life"]],
            "乖離の標準偏差": [_fmt(v, 3) for v in ptab["deviation_sd"]],
            "原油弾性(最新)": [_fmt(v, 2) for v in ptab["beta_oil_last"]],
            "ドル円弾性(最新)": [_fmt(v, 2) for v in ptab["beta_usdjpy_last"]],
            "理論株価": ["識別可" if v else "識別不可" for v in ptab["fair_value_identified"]],
        }
    )
    lines += [
        _md_table(ptab_md),
        "",
        "σ はいずれも1期間あたりの標準偏差（対数）。弾性の変動が 0 に近い場合、弾性はほぼ一定と推定されています。"
        "乖離の標準偏差が 0.01 未満のモデルは乖離成分がほぼ 0 と推定されたもので、φ と半減期は識別できないため「–」としています。"
        f"φ は半減期 {MAX_HALF_LIFE_YEARS:g} 年を上限に推定し、半減期が {UNIDENTIFIED_HALF_LIFE_YEARS:g} 年以上のモデルは"
        "乖離が平均回帰するとは言えないため「理論株価: 識別不可」とし、モデル選択の対象から外しています。"
        "対数尤度・AIC は同じ対数株価に対する値ですが、PERモデルは予想EPSが負の期間を欠測として扱うため厳密には比較できません。",
        "",
        "![elasticities](elasticities.png)",
        "",
        "![deviation](deviation.png)",
        "",
        "### 2-2. 最新の理論株価（理論株価を識別できたモデル別）",
        "",
        "モデルの仮定によって理論株価がどれだけ変わるかを示します（ナウキャストの対数予測密度が高い順）。"
        "評価水準がランダムウォークのモデルは水準が株価に追随するため、理論株価は株価に近くなります。"
        "水準一定のモデルは、長期的に一定の関係へ戻ると仮定した場合の理論株価です。",
        "",
        _md_table(
            pd.DataFrame(
                {
                    "モデル": [f"{model_label(m)} (`{m}`)" for m in latest["model"]],
                    "理論株価(円)": [_fmt_yen(v) for v in latest["fair_value"]],
                    "90%区間(円)": [
                        f"{_fmt_yen(a)}〜{_fmt_yen(b)}" for a, b in zip(latest["fair_value_lo90"], latest["fair_value_hi90"])
                    ],
                    "株価との乖離(%)": [_fmt(v, 1) for v in latest["deviation_pct"]],
                    f"半減期({unit})": [_fmt(v, 1) for v in latest["half_life"]],
                }
            )
        )
        if len(latest)
        else "（識別できたモデルがありません）",
        "",
        f"## 3. 予測（{model_label(result.selected)}）",
        "",
    ]
    fc_md = pd.DataFrame(
        {
            "h": [f"{int(h)}{unit}" for h in fc["h"]],
            "日付(目安)": [pd.Timestamp(d).date() for d in fc["date"]],
            "中央値(円)": [_fmt_yen(v) for v in fc["expected"]],
            "50%区間(円)": [f"{_fmt_yen(a)}〜{_fmt_yen(b)}" for a, b in zip(fc["expected_lo50"], fc["expected_hi50"])],
            "90%区間(円)": [f"{_fmt_yen(a)}〜{_fmt_yen(b)}" for a, b in zip(fc["expected_lo90"], fc["expected_hi90"])],
            "理論株価(円)": [_fmt_yen(v) for v in fc["fair_value"]],
        }
    )
    lines += [
        "h=0 はデータ最終日の推定値です。中央値は「理論株価＋乖離×φ^h」で、乖離が平均回帰する分だけ理論株価に近づきます。"
        "区間には原油・ドル円の変動、弾性・水準の変化、乖離の変動の不確実性を含みます（パラメータ推定誤差は含みません）。",
        "",
        _md_table(fc_md),
        "",
        "![forecast](forecast.png)",
        "",
        f"## 4. シナリオ分析（理論株価、円。行: {oil_name} ドル/バレル、列: ドル円）",
        "",
        "データ最終日の状態（水準・弾性・アンカー）で、原油とドル円だけを変えた場合の理論株価です（乖離は含みません）。"
        "任意の値は `inpex-predict scenario --oil 80 --usdjpy 150` で計算できます。",
        "",
    ]
    pivot = grid.pivot(index="oil", columns="usdjpy", values="fair_value")
    grid_md = pd.DataFrame({f"{oil_name}＼ドル円": [f"{v:g}" for v in pivot.index]})
    for c in pivot.columns:
        grid_md[f"{c:g}円"] = [_fmt_yen(v) for v in pivot[c]]
    lines += [_md_table(grid_md), ""]

    anchor_line = {
        "none": "a_t = 0（株価そのものを説明）",
        "bps": "a_t = log BPS（左辺は log PBR を説明）",
        "eps": "a_t = log 予想EPS（左辺は log 予想PER を説明）",
    }
    val_md = pd.DataFrame(
        {
            "年": [str(y) for y in valuation["year"]],
            "PBR 中央値": [_fmt(v, 2) for v in valuation["pbr_median"]],
            "PBR 範囲": [f"{_fmt(a, 2)}〜{_fmt(b, 2)}" for a, b in zip(valuation["pbr_min"], valuation["pbr_max"])],
            "予想PER 中央値": [_fmt(v, 1) for v in valuation["per_median"]],
            "予想PER 範囲": [f"{_fmt(a, 1)}〜{_fmt(b, 1)}" for a, b in zip(valuation["per_min"], valuation["per_max"])],
            "予想EPSが負・未開示の期間数": [str(v) for v in valuation["per_missing"]],
        }
    )
    lines += [
        "## 5. バリュエーションの推移（年ごと）",
        "",
        "PBR = 株価 ÷ BPS、予想PER = 株価 ÷ 会社予想EPS（予想EPSが負または未開示の期間は除外）。"
        "いずれも開示日の翌営業日以降に使える値で計算しています。",
        "",
        _md_table(val_md) if len(val_md) else "（財務データがありません）",
        "",
    ]
    lines += [
        "## 6. モデルの定義",
        "",
        "```",
        "log 株価_t = a_t + μ_t + β_oil,t (log 原油_t − 平均) + β_fx,t (log ドル円_t − 平均) + c_t",
        "μ_t      = μ_{t−1} + η_t                 （評価水準: ランダムウォーク）",
        "β_t      = β_{t−1} + ζ_t                 （時変弾性。固定弾性モデルでは ζ = 0）",
        "c_t      = φ c_{t−1} + κ_t               （理論株価からの乖離: AR(1)）",
        "理論株価 = exp(a_t + μ_t + β_t'(x_t − 平均))",
        "```",
        "",
        *[f"- `{k}`: {v}" for k, v in anchor_line.items()],
        "",
        "パラメータ（各ノイズの分散と φ）はカルマンフィルタによる最尤法で推定しています。"
        "μ と β の初期値は散漫事前分布（exact diffuse）、c は定常分布で初期化しています。",
        "",
        "## 7. データの時点と注意事項",
        "",
        "- 東京の終値（15:30）には、その日より前の日付のニューヨーク時間の原油・ドル円の値を対応させています（先読みなし）。",
        "- BPS・予想EPSは決算短信の開示日の翌営業日から使用し、株式分割は J-Quants の調整係数（AdjFactor）で株価と同じ基準にそろえています。",
        "- FRED の原油・ドル円は週1回程度の更新のため、直近1〜2週間が欠けることがあります。最新の原油・ドル円での理論株価は `scenario` コマンドで計算できます。",
        "- 株価は配当落ちを調整していない終値（分割のみ調整）です。",
        "- 推定値はモデルの前提（線形・正規分布・ランダムウォークの水準と弾性）に依存します。投資判断はご自身の責任で行ってください。",
        "",
        "## 出力ファイル",
        "",
        "`fair_value.csv`（理論株価・乖離・弾性の時系列）、`forecast.csv`、`scenario_grid.csv`、`backtest_metrics.csv`、"
        "`backtest_predictions.csv`、`model_params.csv`、`phi_profile.csv`（φ のプロファイル尤度）、"
        "`fundamentals.csv`（開示ごとの BPS・予想EPS と使用値）、`latest_fair_values.csv`、`valuation_by_year.csv`、`dataset.csv`、"
        "`model.json`（scenario コマンド用）",
        "",
    ]
    report_path = out / "report.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    return report_path
