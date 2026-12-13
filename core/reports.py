"""PDF / CSV report helpers (PDF needs the optional `reportlab` package)."""
import io
from datetime import datetime

import pandas as pd

from .config import APP_NAME, MACHINES, PLANT_NAME


def alerts_dataframe(sim):
    rows = []
    for a in sim.alerts:
        rows.append({
            "ID": a["id"], "Machine": a["machine"], "Level": a["level"].title(), "Status": a["status"].title(),
            "Opened": a["opened"].strftime("%H:%M:%S"),
            "Closed": a["closed"].strftime("%H:%M:%S") if a["closed"] else "-",
            "Probable Cause": a.get("cause", "-"),
            "Match %": round(100 * a.get("confidence", 0), 1),
            "Evidence": a.get("evidence", "-"),
            "Peak Score": round(a["peak_score"], 2),
            "Detection Delay (Readings)": a["delay"] if a["delay"] is not None else "-",
            "Recommendation": a.get("action", "-"),
        })
    return pd.DataFrame(rows)


def build_pdf(sim, metrics, stats):
    """Return PDF bytes, or None if reportlab is not installed."""
    try:
        from reportlab.lib import colors
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.styles import getSampleStyleSheet
        from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
    except ImportError:
        return None

    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=36, rightMargin=36, topMargin=36, bottomMargin=36)
    st = getSampleStyleSheet()
    els = [Paragraph(f"{APP_NAME} - Plant Health Report", st["Title"]),
           Paragraph(f"{PLANT_NAME} | Generated {datetime.now():%Y-%m-%d %H:%M}", st["Normal"]),
           Spacer(1, 12)]

    def table(data, widths=None):
        t = Table(data, colWidths=widths, repeatRows=1)
        t.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0f766e")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTSIZE", (0, 0), (-1, -1), 8),
            ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.whitesmoke, colors.white]),
        ]))
        return t

    els.append(Paragraph("1. Summary", st["Heading2"]))
    rate = f"{100 * stats['detection_rate']:.0f}%" if stats["detection_rate"] is not None else "n/a"
    delay = f"{stats['avg_delay']:.1f} readings" if stats["avg_delay"] is not None else "n/a"
    els.append(table([
        ["Metric", "Value"],
        ["Average Plant Health", f"{stats['avg_health']:.0f}%"],
        ["Alerts Raised", str(stats["total_alerts"])],
        ["Faults Injected / Detected", f"{stats['injected']} / {stats['detected']}"],
        ["Detection Rate", rate],
        ["Average Detection Delay", delay],
        ["False Alarms", str(stats["false_alarms"])],
        ["Estimated Downtime Avoided (Illustrative)", f"{stats['hours_saved']} h"],
    ], [250, 250]))
    els.append(Spacer(1, 10))

    els.append(Paragraph("2. Machine Status", st["Heading2"]))
    data = [["Machine", "Type", "Health", "Status"]]
    for m, info in MACHINES.items():
        s = sim.machine_state(m)
        data.append([m, info["type"], f"{s['health']:.0f}%", s["status"].title()])
    els.append(table(data, [90, 170, 80, 100]))
    els.append(Spacer(1, 10))

    els.append(Paragraph("3. Model Comparison (Offline Test Set)", st["Heading2"]))
    data = [["Model", "Precision", "Recall", "F1", "ROC-AUC"]]
    for name, r in metrics.items():
        data.append([name, f"{r['precision']:.3f}", f"{r['recall']:.3f}", f"{r['f1']:.3f}", f"{r['auc']:.3f}"])
    els.append(table(data, [150, 80, 80, 80, 80]))
    els.append(Spacer(1, 10))

    els.append(Paragraph("4. Alert Log (Latest 25)", st["Heading2"]))
    df = alerts_dataframe(sim).tail(25)
    if df.empty:
        els.append(Paragraph("No alerts in this session.", st["Normal"]))
    else:
        data = [["ID", "Machine", "Level", "Status", "Opened", "Probable Cause"]]
        for _, r in df.iterrows():
            data.append([r["ID"], r["Machine"], r["Level"], r["Status"], r["Opened"], r["Probable Cause"]])
        els.append(table(data, [30, 60, 70, 70, 60, 200]))
    els.append(Spacer(1, 8))
    els.append(Paragraph("Note: all data in this project is simulated for educational purposes.", st["Italic"]))
    doc.build(els)
    return buf.getvalue()
