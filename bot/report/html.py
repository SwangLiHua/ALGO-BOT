"""One-page HTML report: opens in any browser, works offline, no extra packages."""

from __future__ import annotations

import json
from html import escape

import pandas as pd

from bot.backtest import BacktestResult, report_rows


def monthly_returns(equity: pd.Series) -> pd.DataFrame:
    """Return per calendar month; rows are years, columns are months 1-12."""
    month_end = equity.groupby([equity.index.year, equity.index.month]).last()
    previous = month_end.shift(1)
    previous.iloc[0] = equity.iloc[0]
    table = (month_end / previous - 1).unstack()
    return table.reindex(columns=range(1, 13))


def _month_table(equity: pd.Series) -> str:
    names = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()
    rows = []
    for year, row in monthly_returns(equity).iterrows():
        cells = ""
        for value in row:
            if value != value:
                cells += "<td></td>"
                continue
            strength = min(abs(value) / 0.08, 1) * 45                # full color at 8% a month
            pole = "var(--up)" if value > 0 else "var(--down)"
            cells += (f'<td style="background:color-mix(in srgb,{pole} {strength:.0f}%,transparent)">'
                      f"{round(value * 100, 1) + 0.0:+.1f}</td>")
        rows.append(f"<tr><th>{year}</th>{cells}</tr>")
    head = "".join(f"<th>{n}</th>" for n in names)
    return f"<table><thead><tr><th></th>{head}</tr></thead><tbody>{''.join(rows)}</tbody></table>"


def _trade_table(result: BacktestResult) -> str:
    if not result.closed_trades:
        return "<p class=note>No closed trades.</p>"
    rows = "".join(
        f"<tr><td>{escape(t.symbol)}</td><td>{t.entry_time.date()}</td><td>{t.exit_time.date()}</td><td>{t.qty}</td>"
        f"<td>{t.entry_price:.2f}</td><td>{t.exit_price:.2f}</td><td>{t.pnl:+,.2f}</td>"
        f"<td>{t.return_pct * 100:+.2f}%</td><td>{escape(t.exit_reason)}</td></tr>"
        for t in result.closed_trades)
    head = "".join(f"<th>{h}</th>" for h in
                   ["Symbol", "Bought", "Sold", "Shares", "Paid", "Sold at", "Profit $", "Profit %", "Why it sold"])
    return f"<table><thead><tr>{head}</tr></thead><tbody>{rows}</tbody></table>"


def build_html(result: BacktestResult, fake_data: bool = False) -> str:
    equity, bench = result.equity_curve, result.benchmark_curve
    data = json.dumps({
        "dates": [d.date().isoformat() for d in equity.index],
        "bot": [round(v, 2) for v in equity],
        "hold": [round(v, 2) for v in bench],
        "botDd": [round(v, 5) for v in (equity / equity.cummax() - 1)],
        "holdDd": [round(v, 5) for v in (bench / bench.cummax() - 1)],
    })
    rows = report_rows(result.metrics)
    headline = {"Total return", "Buy & hold return", "Max drawdown", "Sharpe ratio"}
    tiles = "".join(f"<div class=tile><span>{escape(k)}</span><b>{escape(v)}</b></div>" for k, v in rows if k in headline)
    details = "".join(f"<tr><th>{escape(k)}</th><td>{escape(v)}</td></tr>" for k, v in rows if k not in headline)
    title = f"{result.symbol}: {result.strategy_name}"
    span = f"{equity.index[0].date()} to {equity.index[-1].date()}"
    fake = ("<p class=warn>These prices are randomly generated demo data. "
            "The results say nothing about real markets.</p>") if fake_data else ""
    return (_PAGE.replace("@@TITLE@@", escape(title)).replace("@@SPAN@@", f"{escape(', '.join(result.symbols))} | {span}")
            .replace("@@FAKE@@", fake).replace("@@TILES@@", tiles).replace("@@DETAILS@@", details)
            .replace("@@MONTHS@@", _month_table(equity)).replace("@@TRADES@@", _trade_table(result))
            .replace("@@DATA@@", data.replace("<", "\\u003c")))


_PAGE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>@@TITLE@@</title>
<style>
:root{color-scheme:light;--bg:#fff;--ink:#191919;--ink2:#666;--grid:#e6e6e6;--bot:#257de0;--hold:#f47230;--up:#257de0;--down:#dc3c3d}
@media(prefers-color-scheme:dark){:root{color-scheme:dark;--bg:#191919;--ink:#efefef;--ink2:#9c9c9c;--grid:#333;--bot:#338ced;--hold:#e76624;--up:#338ced;--down:#eb6263}}
*{box-sizing:border-box}body{margin:0 auto;max-width:1000px;padding:28px 20px 60px;background:var(--bg);color:var(--ink);font:15px/1.5 system-ui,sans-serif}
h1{font-size:24px;margin:0}h2{font-size:17px;margin:36px 0 8px}.note{color:var(--ink2);margin:2px 0}
.warn{border:1px solid var(--grid);border-radius:6px;padding:10px 12px;margin:14px 0}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:16px;margin:22px 0}
.tile span{display:block;color:var(--ink2);font-size:13px}.tile b{font-size:26px;font-weight:600}
.legend{display:flex;gap:18px;font-size:13px;color:var(--ink2)}.legend i{display:inline-block;width:16px;height:3px;border-radius:2px;margin-right:6px;vertical-align:middle}
.chart{position:relative}.chart svg{display:block;width:100%;height:auto;touch-action:pan-y}.chart text{fill:var(--ink2);font-size:12px}
.tip{position:absolute;top:0;pointer-events:none;background:var(--bg);border:1px solid var(--grid);border-radius:6px;padding:6px 10px;font-size:13px;white-space:nowrap;display:none}
.scroll{overflow-x:auto}table{border-collapse:collapse;font-size:13px;font-variant-numeric:tabular-nums}
th,td{padding:5px 10px;text-align:right;white-space:nowrap}th{font-weight:500;color:var(--ink2)}tbody tr{border-top:1px solid var(--grid)}
.details th{text-align:left}
</style></head><body>
<h1>@@TITLE@@</h1><p class="note">@@SPAN@@</p>@@FAKE@@
<div class="tiles">@@TILES@@</div>
<h2>Account value</h2>
<div class="legend"><span><i style="background:var(--bot)"></i>Bot</span><span><i style="background:var(--hold)"></i>Buy &amp; hold</span></div>
<div class="chart" id="equity"></div>
<h2>Drawdown: how far below its previous high</h2><div class="chart" id="drawdown"></div>
<h2>Monthly returns (%)</h2><div class="scroll">@@MONTHS@@</div>
<h2>More statistics</h2><div class="scroll"><table class="details"><tbody>@@DETAILS@@</tbody></table></div>
<h2>Closed trades</h2><div class="scroll">@@TRADES@@</div>
<script>
const D=@@DATA@@,W=Math.max(320,document.getElementById("equity").clientWidth),L=64,R=12,T=12,B=26,n=D.dates.length;
const usd=v=>"$"+v.toLocaleString("en-US",{maximumFractionDigits:0}),pct=v=>(v*100).toFixed(1)+"%";
function ticks(lo,hi){const raw=(hi-lo)/5||1,p=10**Math.floor(Math.log10(raw)),s=[1,2,2.5,5,10].map(k=>k*p).find(k=>k>=raw);
  const out=[];for(let v=Math.ceil(lo/s-1e-9)*s;v<=hi+s*1e-9;v+=s)out.push(Math.abs(v)<s*1e-9?0:v);return out}
function draw(id,H,a,b,fmt){const el=document.getElementById(id),all=a.concat(b);
  let lo=Math.min(...all),hi=Math.max(...all);const pad=(hi-lo)*.04||1;lo-=pad;if(hi!==0)hi+=pad;
  const x=i=>L+i/(n-1)*(W-L-R),y=v=>T+(hi-v)/(hi-lo)*(H-T-B),line=s=>"M"+s.map((v,i)=>x(i).toFixed(1)+" "+y(v).toFixed(1)).join("L");
  let g="";for(const t of ticks(lo,hi))g+=`<line x1="${L}" x2="${W-R}" y1="${y(t)}" y2="${y(t)}" stroke="var(--grid)"/><text x="${L-8}" y="${y(t)+4}" text-anchor="end">${fmt(t)}</text>`;
  const step=Math.ceil(n/Math.max(3,Math.floor(W/120)));for(let i=Math.floor(step/2);i<n;i+=step)g+=`<text x="${x(i)}" y="${H-6}" text-anchor="middle">${D.dates[i].slice(0,7)}</text>`;
  el.innerHTML=`<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Bot compared with buy and hold">${g}
   <path d="${line(b)}" fill="none" stroke="var(--hold)" stroke-width="2" stroke-linejoin="round"/><path d="${line(a)}" fill="none" stroke="var(--bot)" stroke-width="2" stroke-linejoin="round"/>
   <line class="cross" y1="${T}" y2="${H-B}" stroke="var(--ink2)" visibility="hidden"/></svg><div class="tip"></div>`;
  const svg=el.querySelector("svg"),tip=el.querySelector(".tip"),cross=el.querySelector(".cross");
  svg.addEventListener("pointermove",e=>{const r=svg.getBoundingClientRect(),i=Math.max(0,Math.min(n-1,Math.round(((e.clientX-r.left)/r.width*W-L)/(W-L-R)*(n-1))));
   cross.setAttribute("x1",x(i));cross.setAttribute("x2",x(i));cross.setAttribute("visibility","visible");
   tip.innerHTML=`<b>${D.dates[i]}</b><br>Bot ${fmt(a[i])}<br>Buy &amp; hold ${fmt(b[i])}`;tip.style.display="block";
   const px=x(i)/W*r.width;tip.style.left=(px>r.width/2?px-tip.offsetWidth-10:px+10)+"px"});
  svg.addEventListener("pointerleave",()=>{tip.style.display="none";cross.setAttribute("visibility","hidden")})}
draw("equity",340,D.bot,D.hold,usd);draw("drawdown",200,D.botDd,D.holdDd,pct);
</script></body></html>
"""
