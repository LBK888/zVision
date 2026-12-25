"""The report of a training: one HTML file that can be passed on, and the numbers as Excel."""
from __future__ import annotations

import base64
import html
import json
from pathlib import Path

import cv2

from .i18n import tr
from .storage import read_image
from .training import best_epoch, family_name, parse

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
PARTS = {"box": ("B", "part_box"), "seg": ("M", "part_seg"), "pose": ("P", "part_pose")}


def curves(record: dict) -> list[tuple[str, list[tuple[str, str, list[tuple[int, float]]]]]]:
    """(title key, [(name key, color, points)]) of every chart. Loss parts are added up."""
    epochs = record["epochs"]
    letter = next((x for x in "PMB" if any(f"metrics/mAP50({x})" in e["values"] for e in epochs)), "B")

    def line(key):
        return [(e["epoch"], e["values"][key]) for e in epochs if e["values"].get(key) is not None]

    def total(start):
        found = [(e["epoch"], [v for k, v in e["values"].items() if k.startswith(start) and "loss" in k]) for e in epochs]
        return [(n, sum(v)) for n, v in found if v and None not in v]
    return [("chart_map", [("map50", BLUE, line(f"metrics/mAP50({letter})")), ("map50_95", ORANGE, line(f"metrics/mAP50-95({letter})"))]),
            ("chart_pr", [("precision", BLUE, line(f"metrics/precision({letter})")), ("recall", ORANGE, line(f"metrics/recall({letter})"))]),
            ("chart_loss", [("loss_train", BLUE, total("train/")), ("loss_val", ORANGE, total("val/"))])]


def nice_step(high: float) -> float:
    if high <= 0:
        return 1.
    power = 10.**len(str(int(high))) if high >= 1 else 1.
    while power > high:
        power /= 10
    return next(power*f for f in (.2, .5, 1, 2, 5) if high/(power*f) <= 5)


def chart(title: str, lines, best: int | None, t) -> str:
    """A small line chart as SVG. Every point carries its values as a tooltip."""
    lines = [(t(name), color, points) for name, color, points in lines if points]
    if not lines:
        return ""
    w, h, left, right, top, bottom = 520, 240, 44, 14, 14, 30
    first, last = min(p[0][0] for *_, p in lines), max(p[-1][0] for *_, p in lines)
    values = sorted(v for *_, p in lines for _, v in p)
    high = max(values[-1], 1e-9)
    if high > 1 and high > 4*values[len(values)//2] > 0:    # one wild epoch of the loss must not flatten the rest; scores never exceed 1
        high = 4*values[len(values)//2]
    step = nice_step(high)
    high = step*-(-high//step)

    def x(n):
        return left+(w-left-right)*(n-first)/max(1, last-first)

    def y(v):
        return h-bottom-(h-top-bottom)*min(1, v/high)
    parts = [f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="{html.escape(title)}">']
    k = 0
    while k*step <= high*1.001:
        parts.append(f'<line x1="{left}" x2="{w-right}" y1="{y(k*step):.1f}" y2="{y(k*step):.1f}" class="grid"/>'
                     f'<text x="{left-6}" y="{y(k*step)+4:.1f}" text-anchor="end">{k*step:g}</text>')
        k += 1
    for n in sorted({first, (first+last)//2, last}):
        parts.append(f'<text x="{x(n):.1f}" y="{h-10}" text-anchor="middle">{n}</text>')
    if best is not None:
        parts.append(f'<line x1="{x(best):.1f}" x2="{x(best):.1f}" y1="{top}" y2="{h-bottom}" class="best"/>')
    for name, color, points in lines:
        parts.append(f'<polyline fill="none" stroke="{color}" stroke-width="2" stroke-linejoin="round" stroke-linecap="round" points="{" ".join(f"{x(n):.1f},{y(v):.1f}" for n, v in points)}"/>')
    width = (w-left-right)/max(1, last-first+1)
    table = {n: [] for n in range(first, last+1)}
    for name, _, points in lines:
        for n, v in points:
            table.setdefault(n, []).append(f"{name}: {v:.4g}")
    for n, texts in table.items():
        if texts:
            tip = html.escape(t("epoch_n", n=n)+"\n"+"\n".join(texts))
            parts.append(f'<rect x="{x(n)-width/2:.1f}" y="{top}" width="{max(width, 3):.1f}" height="{h-top-bottom}" class="hit"><title>{tip}</title></rect>')
    legend = "".join(f'<span><i style="background:{c}"></i>{html.escape(n)}</span>' for n, c, _ in lines)
    return f"<figure><figcaption>{html.escape(title)}</figcaption><div class=legend>{legend}</div>{''.join(parts)}</svg></figure>"


def embedded(path: Path, side=1400) -> str:
    if not path.is_file():                      # newer versions of Ultralytics draw curves as SVG
        path = path.with_suffix(".svg")
        return "data:image/svg+xml;base64,"+base64.b64encode(path.read_bytes()).decode() if path.is_file() else ""
    image = read_image(path)
    if max(image.shape[:2]) > side:
        image = cv2.resize(image, None, fx=side/max(image.shape[:2]), fy=side/max(image.shape[:2]), interpolation=cv2.INTER_AREA)
    ok, data = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 88])
    return "data:image/jpeg;base64,"+base64.b64encode(data).decode() if ok else ""


def percent(value) -> str:
    return "–" if value is None else f"{100*value:.1f} %"


def duration(seconds) -> str:
    seconds = round(seconds or 0)
    return f"{seconds//3600}:{seconds//60 % 60:02d}:{seconds % 60:02d}"


STYLE = """body{font:15px/1.6 'Microsoft JhengHei UI','Yu Gothic UI','Segoe UI',sans-serif;color:#191919;background:#fff;max-width:1120px;margin:32px auto;padding:0 24px}
h1{font-size:26px;margin:0 0 4px}h2{font-size:18px;margin:36px 0 10px}p{max-width:75ch}.quiet{color:#666}
.tiles{display:flex;flex-wrap:wrap;gap:14px;margin:20px 0}.tiles div{border:1px solid #dce3de;border-radius:8px;padding:12px 18px;min-width:130px}.tiles b{display:block;font-size:24px}
.charts{display:grid;grid-template-columns:repeat(auto-fit,minmax(400px,1fr));gap:18px}figure{margin:0}figcaption{font-weight:600}
.legend{font-size:13px;color:#666}.legend span{margin-right:16px}.legend i{display:inline-block;width:16px;height:3px;border-radius:2px;margin-right:6px;vertical-align:middle}
svg{width:100%;height:auto}svg text{font-size:11px;fill:#666}.grid{stroke:#e6e6e6}.best{stroke:#666;stroke-width:1.5;stroke-dasharray:6 4}.hit{fill:transparent}.hit:hover{fill:rgba(0,0,0,.06)}
table{border-collapse:collapse;font-size:14px}td,th{border-bottom:1px solid #e3e9e4;padding:6px 14px 6px 0;text-align:left;vertical-align:top}td.n,th.n{text-align:right}
.images{display:grid;grid-template-columns:repeat(auto-fit,minmax(460px,1fr));gap:18px}img{max-width:100%;border:1px solid #dce3de}.note{background:#fbf0dc;border-radius:6px;padding:10px 14px}
@media print{.images,.charts{grid-template-columns:1fr 1fr}}"""


def write_report(folder: Path, language: str) -> Path:
    """report.html and report.xlsx of a training."""
    folder = Path(folder)
    r = json.loads((folder/"training.json").read_text(encoding="utf-8"))

    def t(key, **values):
        text = tr(key, language)
        return text.format(**values) if values else text

    def table(head, rows, numbers=()):
        def line(row, tag):
            return "<tr>"+"".join(f"<{tag}{' class=n' if i in numbers else ''}>{html.escape(str(c))}</{tag}>" for i, c in enumerate(row))+"</tr>"
        return "<table>"+(line(head, "th") if head else "")+"".join(line(row, "td") for row in rows)+"</table>"
    data, result, best = r["dataset"], r.get("result") or {}, best_epoch(r)
    letter = {"detect": "B", "segment": "M", "pose": "P"}[r["task"]]
    scores = result.get("all", {})
    tiles = [(t("map50"), percent(scores.get(f"metrics/mAP50({letter})"))), (t("map50_95"), percent(scores.get(f"metrics/mAP50-95({letter})"))),
             (t("precision"), percent(scores.get(f"metrics/precision({letter})"))), (t("recall"), percent(scores.get(f"metrics/recall({letter})")))]
    warnings = []
    if r["test_split"] != "test":
        warnings.append(t("report_no_test"))
    if data["images"]["val"] < 30:
        warnings.append(t("report_few", n=data["images"]["val"]))
    if r.get("stopped_early"):
        warnings.append(t("report_stopped"))
    parts = parse(r["base"])
    base = f"{family_name(parts[0])} {parts[1]} ({r['base']})" if parts else r["base"]
    facts = [(t("report_date"), (r.get("finished") or r["created"]).replace("T", " ")), (t("base_model"), base+(f" → {r['plan']}" if r["plan"] else "")), (t("task"), t("task_"+r["task"])),
             (t("dataset"), data["name"]), (t("report_epochs"), f"{len(r['epochs'])} / {r['args']['epochs']}"+(f" · {t('best_epoch', n=best['epoch'])}" if best else "")),
             (t("report_time"), duration(r.get("seconds"))), ("Ultralytics", (r.get("environment") or {}).get("ultralytics", "–")), ("PyTorch", (r.get("environment") or {}).get("torch", "–")),
             (t("device"), (r.get("environment") or {}).get("device") or r.get("device", "–"))]
    speed = (result.get("speed") or {}).get("inference")
    if speed:
        facts.append((t("report_speed"), f"{speed:.1f} ms"))
    names = data["classes"]
    split_rows = [[t("split_"+s), data["images"][s], data["unlabeled"][s], *data["objects"][s]] for s in ("train", "val", "test")]
    class_rows = [[t(PARTS[c["part"]][1]), c["name"], *(percent(c[k]) for k in ("precision", "recall", "map50", "map"))] for c in result.get("classes", [])]
    body = [f"<h1>{html.escape(r['name'])}</h1><p class=quiet>{html.escape(t('report_title'))} · zVision Lab</p>",
            "<div class=tiles>"+"".join(f"<div><span class=quiet>{html.escape(k)}</span><b>{v}</b></div>" for k, v in tiles)+"</div>",
            f"<p>{html.escape(t('report_measured_test' if r['test_split'] == 'test' else 'report_measured_val', n=data['images'][r['test_split']]))}</p>",
            "".join(f"<p class=note>{html.escape(x)}</p>" for x in warnings), table([], facts),
            f"<h2>{html.escape(t('report_progress'))}</h2><div class=charts>"+"".join(chart(t(title), lines, best and best["epoch"], t) for title, lines in curves(r))+"</div>",
            f"<p class=quiet>{html.escape(t('report_best_line'))}</p>" if best else ""]
    if class_rows:
        body += [f"<h2>{html.escape(t('report_classes'))}</h2>", table(["", t("class"), t("precision"), t("recall"), t("map50"), t("map50_95")], class_rows, (2, 3, 4, 5))]
    body += [f"<h2>{html.escape(t('dataset'))}</h2>", table(["", t("images"), t("unlabeled"), *names], split_rows, range(1, 3+len(names)))]
    pictures = []
    for file, key in [("val_batch0_labels.jpg", "report_truth"), ("val_batch0_pred.jpg", "report_found"), ("confusion_matrix_normalized.png", "report_confusion"),
                      ({"detect": "Box", "segment": "Mask", "pose": "Pose"}[r["task"]]+"PR_curve.png", "report_pr")]:
        if source := embedded(folder/"test"/file):
            pictures.append(f'<figure><figcaption>{html.escape(t(key))}</figcaption><img src="{source}" alt="{html.escape(t(key))}"></figure>')
    if source := embedded(folder/"run/train_batch0.jpg"):
        pictures.append(f'<figure><figcaption>{html.escape(t("report_augmented"))}</figcaption><img src="{source}" alt="{html.escape(t("report_augmented"))}"></figure>')
    if pictures:
        body += [f"<h2>{html.escape(t('report_pictures'))}</h2><div class=images>{''.join(pictures)}</div>"]
    settings = [(k, v) for k, v in {**r["args"], **r["quality"]}.items()]
    body += [f"<h2>{html.escape(t('parameters'))}</h2>", table([], settings)]
    target = folder/"report.html"
    target.write_text(f"<!DOCTYPE html><html lang='{language.replace('_', '-')}'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width'>"
                      f"<title>{html.escape(r['name'])}</title><style>{STYLE}</style></head><body>{''.join(body)}</body></html>", encoding="utf-8")
    write_numbers(folder, r, facts, tiles, split_rows, class_rows, settings, names, t)
    return target


def write_numbers(folder, r, facts, tiles, split_rows, class_rows, settings, names, t) -> None:
    from openpyxl import Workbook
    from openpyxl.styles import Font
    book = Workbook()
    sheets = [("Summary", None, [*facts, *tiles]), ("Epochs", ["epoch", "seconds", *(r["epochs"][0]["values"] if r["epochs"] else [])],
                                                   [[e["epoch"], e["seconds"], *e["values"].values()] for e in r["epochs"]]),
              ("Classes", ["part", "class", "precision", "recall", "mAP50", "mAP50-95"],
               [[c["part"], c["name"], c["precision"], c["recall"], c["map50"], c["map"]] for c in (r.get("result") or {}).get("classes", [])]),
              ("Dataset", ["split", "images", "unlabeled", *names], split_rows), ("Settings", ["name", "value"], [[k, str(v)] for k, v in settings])]
    for number, (title, head, rows) in enumerate(sheets):
        sheet = book.active if not number else book.create_sheet()
        sheet.title = title
        for row in ([head] if head else [])+[list(x) for x in rows]:
            # Names come from other people's files; text must never be read as a formula.
            sheet.append(["'"+c if isinstance(c, str) and c[:1] in "=+-@" and len(c) > 1 else c for c in row])
        if head:
            sheet.freeze_panes = "A2"
            for cell in sheet[1]:
                cell.font = Font(bold=True)
        for column in sheet.columns:
            sheet.column_dimensions[column[0].column_letter].width = min(48, 3+max(len(str(c.value or "")) for c in column[:60]))
    book.save(folder/"report.xlsx")
