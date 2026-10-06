"""Command line interface: ``inpex-predict {fetch,run,scenario,demo}``."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import date
from pathlib import Path

from .backtest import SELECT_CRITERIA
from .config import ANCHORS, INPEX_CODE

log = logging.getLogger("inpex_predict")


def _date(value: str | None) -> date | None:
    return None if value is None else date.fromisoformat(value)


def _floats(value: str | None):
    return None if not value else [float(v) for v in value.split(",") if v.strip()]


def _ints(value: str | None):
    return None if not value else [int(v) for v in value.split(",") if v.strip()]


def _anchors(value: str):
    anchors = [a.strip() for a in value.split(",") if a.strip()]
    bad = [a for a in anchors if a not in ANCHORS]
    if bad:
        raise argparse.ArgumentTypeError(f"unknown anchor(s): {bad}; choose from {ANCHORS}")
    return anchors


def _add_model_options(p: argparse.ArgumentParser):
    p.add_argument("--freq", choices=("D", "W", "M"), default="W", help="データ頻度（既定: W=週次）")
    p.add_argument("--anchors", type=_anchors, default=list(ANCHORS), help="比較するアンカー（既定: none,bps,eps）")
    p.add_argument("--beta", choices=("both", "tvp", "static"), default="both", help="弾性を時変/固定/両方で推定")
    p.add_argument(
        "--level", choices=("both", "rw", "const"), default="both", help="評価水準をランダムウォーク/一定/両方で推定"
    )
    p.add_argument("--no-ar", action="store_true", help="乖離の平均回帰(AR(1))を入れない")
    p.add_argument("--noise", action="store_true", help="観測ノイズを追加する")
    p.add_argument("--horizons", type=_ints, default=None, help="予測期間（期数, カンマ区切り）")
    p.add_argument("--min-train", type=int, default=None, help="最初の推定期間（期数）")
    p.add_argument("--refit-every", type=int, default=None, help="再推定の間隔（期数）")
    p.add_argument("--select-by", choices=SELECT_CRITERIA, default="nowcast_lps", help="モデル選択の基準")
    p.add_argument("--start", default=None, help="分析開始日 YYYY-MM-DD")
    p.add_argument("--end", default=None, help="分析終了日 YYYY-MM-DD")
    p.add_argument("--no-reversion", action="store_true", help="日次の乖離修正の検証を行わない")
    p.add_argument("--oil-grid", type=_floats, default=None, help="シナリオ表の原油価格（カンマ区切り）")
    p.add_argument("--fx-grid", type=_floats, default=None, help="シナリオ表のドル円（カンマ区切り）")


def _run_and_report(raw, args, out: Path):
    from .dashboard import write_dashboard_data
    from .pipeline import run_pipeline
    from .report import write_report

    result = run_pipeline(
        raw,
        freq=args.freq,
        anchors=args.anchors,
        beta=args.beta,
        level=args.level,
        ar=not args.no_ar,
        noise=args.noise,
        horizons=args.horizons,
        min_train=args.min_train,
        refit_every=args.refit_every,
        select_by=args.select_by,
        start=args.start,
        end=args.end,
        reversion=not args.no_reversion,
    )
    path = write_report(result, out, oil_grid=args.oil_grid, fx_grid=args.fx_grid)
    write_dashboard_data(result, out)
    best = result.best
    fv = best.fair_value(smoothed=False).iloc[-1]
    print(f"選択モデル: {result.selected}")
    print(
        f"{best.table.index[-1].date()} 株価 {fv['price']:,.0f} 円 / 理論株価 {fv['fair_value']:,.0f} 円 "
        f"(90%区間 {fv['fair_value_lo90']:,.0f}〜{fv['fair_value_hi90']:,.0f}) / 乖離 {fv['deviation_pct']:+.1f}%"
    )
    print(f"レポート: {path}")
    return result


def cmd_fetch(args) -> int:
    from .data.store import fetch_all

    raw = fetch_all(args.data_dir, code=args.code, start=_date(args.start), end=_date(args.end), oil=args.oil)
    p = raw.prices
    print(f"株価: {len(p)} 日 ({p['Date'].min().date()}〜{p['Date'].max().date()})")
    print(f"財務情報サマリー: {0 if raw.fins is None else len(raw.fins)} 件")
    print(f"原油: {raw.oil.index.min().date()}〜{raw.oil.index.max().date()}, ドル円: {raw.usdjpy.index.min().date()}〜{raw.usdjpy.index.max().date()}")
    print(f"保存先: {Path(args.data_dir).resolve()}")
    return 0


def cmd_run(args) -> int:
    from .data.store import load_all

    raw = load_all(args.data_dir)
    _run_and_report(raw, args, Path(args.out))
    return 0


def cmd_demo(args) -> int:
    from .data.store import save_raw
    from .data.synthetic import generate

    out = Path(args.out)
    raw = generate(seed=args.seed, years=args.years)
    save_raw(raw, out / "data")
    _run_and_report(raw, args, out)
    return 0


def cmd_scenario(args) -> int:
    from .model import scenario_from_artifact

    artifact = json.loads(Path(args.model).read_text(encoding="utf-8"))
    row = scenario_from_artifact(
        artifact, oil=args.oil, usdjpy=args.usdjpy, horizon=args.horizon, anchor_value=args.anchor_value
    )
    unit = {"D": "営業日", "W": "週", "M": "か月"}.get(artifact.get("freq", "W"), "期")
    if artifact.get("synthetic"):
        print("注意: 合成データで推定したモデルです")
    print(f"モデル: {artifact['spec']}（データ最終日 {artifact['last_date']}、株価 {artifact['last_price']:,.0f} 円）")
    print(f"前提: 原油 {args.oil:g} ドル/バレル, ドル円 {args.usdjpy:g} 円, {args.horizon}{unit}後")
    print(
        f"理論株価: {row['fair_value']:,.0f} 円 (50%区間 {row['fair_value_lo50']:,.0f}〜{row['fair_value_hi50']:,.0f}, "
        f"90%区間 {row['fair_value_lo90']:,.0f}〜{row['fair_value_hi90']:,.0f})"
    )
    print(
        f"乖離の平均回帰を含む予想株価: {row['expected']:,.0f} 円 (90%区間 {row['expected_lo90']:,.0f}〜{row['expected_hi90']:,.0f})"
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="inpex-predict", description="原油価格とドル円から INPEX(1605) の理論株価を状態空間モデルで推定します"
    )
    parser.add_argument("-v", "--verbose", action="store_true")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("fetch", help="J-Quants（株価・財務）と FRED（原油・ドル円）からデータを取得")
    p.add_argument("--data-dir", default="data")
    p.add_argument("--code", default=INPEX_CODE)
    p.add_argument("--start", default=None, help="取得開始日 YYYY-MM-DD（省略時は契約プランで取得できる最長期間）")
    p.add_argument("--end", default=None, help="取得終了日 YYYY-MM-DD（省略時は今日）")
    p.add_argument("--oil", choices=("brent", "wti"), default="brent", help="原油の指標（既定: brent）")
    p.set_defaults(func=cmd_fetch)

    p = sub.add_parser("run", help="推定・バックテスト・レポート作成")
    p.add_argument("--data-dir", default="data")
    p.add_argument("--out", default="reports/latest")
    _add_model_options(p)
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("scenario", help="原油・ドル円の値を指定して理論株価を計算")
    p.add_argument("--oil", type=float, required=True, help="原油価格（ドル/バレル）")
    p.add_argument("--usdjpy", type=float, required=True, help="ドル円（円/ドル）")
    p.add_argument("--horizon", type=int, default=0, help="データ最終日から何期先か（既定: 0）")
    p.add_argument("--anchor-value", type=float, default=None, help="BPS または予想EPS を上書き（円/株）")
    p.add_argument("--model", default="reports/latest/model.json")
    p.set_defaults(func=cmd_scenario)

    p = sub.add_parser("demo", help="合成データで一連の処理を実行（APIキー不要）")
    p.add_argument("--out", default="reports/demo")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--years", type=float, default=9.0)
    _add_model_options(p)
    p.set_defaults(func=cmd_demo)
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    try:
        return args.func(args)
    except Exception as err:  # noqa: BLE001 - print a readable message for CLI users
        if args.verbose:
            raise
        log.error("%s", err)
        return 1


if __name__ == "__main__":
    sys.exit(main())
