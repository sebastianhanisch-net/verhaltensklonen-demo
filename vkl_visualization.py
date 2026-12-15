"""Plotly-Abbildungen. Alle Achsen sind gesperrt (fixedrange), damit Touch-Geräte beim Scrollen nicht am Diagramm hängen bleiben."""

import numpy as np
import plotly.graph_objects as go

import bewertung as B
import vkl_constants as C
from labyrinth import AKTION_NAMEN, AKTION_PFEILE

_FELDER = [[0.0, C.COLOR_FREI], [0.25, C.COLOR_FREI], [0.25, C.COLOR_REGAL], [0.5, C.COLOR_REGAL],
           [0.5, C.COLOR_UNERREICHBAR], [0.75, C.COLOR_UNERREICHBAR], [0.75, C.COLOR_PFAD], [1.0, C.COLOR_PFAD]]


def lock_axes(fig):
    fig.update_xaxes(fixedrange=True)
    fig.update_yaxes(fixedrange=True)
    return fig


def _base(fig, height=360):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=10, b=10), legend=dict(orientation="h", y=-0.2), plot_bgcolor="rgba(0,0,0,0)")
    return lock_axes(fig)


def _felder(lab, pfad) -> np.ndarray:
    """0 frei, 1 Regal, 2 freie Zelle, die der Roboter nie erreichen kann, 3 Pfad des Experten."""
    z = np.where(lab.wand, 1.0, 2.0)
    for r, c in lab.zellen:
        z[r, c] = 0.0
    for s in pfad:
        r, c = lab.zellen[s]
        z[r, c] = 3.0
    return z


def _schriftgroesse(lab) -> int:
    return 22 if lab.zeilen <= 8 else 18 if lab.zeilen <= 10 else 15


def build_karte(lab, pfad, aktion, pfeil_farben=None, unbekannt=None, spur=None, schlagworte=None, key_hover="Zustand"):
    """Karte des Labyrinths. `aktion`: Aktionsindex je Zustand; `pfeil_farben`: Farbe je Zustand (None: Expertenfarbe); `unbekannt`: bool je Zustand, dort „?“ statt Pfeil;
    `spur`: Zustände eines Laufs (orange Linie); Start und Ziel sind umrandet."""
    S = lab.n_zustaende
    xs = [c for _r, c in lab.zellen]
    ys = [r for r, _c in lab.zellen]
    farben = pfeil_farben or [C.COLOR_EXPERTE] * S
    texte = []
    hover = []
    for s in range(S):
        if s == lab.ziel:
            texte.append("Z")
            hover.append("Ziel (Packstation)")
        elif unbekannt is not None and unbekannt[s]:
            texte.append("?")
            hover.append(f"Zelle ({ys[s] + 1}, {xs[s] + 1}): nie gesehen, wählt zufällig")
        else:
            texte.append(AKTION_PFEILE[int(aktion[s])])
            hover.append(f"Zelle ({ys[s] + 1}, {xs[s] + 1}): {AKTION_NAMEN[int(aktion[s])]}")
    fig = go.Figure()
    fig.add_trace(go.Heatmap(z=_felder(lab, pfad), x=list(range(lab.spalten)), y=list(range(lab.zeilen)), zmin=-0.5, zmax=3.5, colorscale=_FELDER,
                             showscale=False, hoverinfo="skip", xgap=2, ygap=2))
    if spur is not None and len(spur) > 1:
        fig.add_trace(go.Scatter(x=[xs[s] for s in spur], y=[ys[s] for s in spur], mode="lines", line=dict(color=C.COLOR_SPUR, width=4),
                                 opacity=0.55, name="Lauf des Lerners", hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=[xs[spur[-1]]], y=[ys[spur[-1]]], mode="markers", marker=dict(symbol="x", size=14, color=C.COLOR_SPUR, line=dict(width=3)),
                                 name="Ende des Laufs", hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=xs, y=ys, mode="text", text=texte, textfont=dict(size=_schriftgroesse(lab), color=farben), hovertext=hover,
                             hoverinfo="text", showlegend=False))
    for s, farbe, name in ((lab.start, "#2c5aa0", "Start"), (lab.ziel, "#2F6B65", "Ziel")):
        fig.add_trace(go.Scatter(x=[xs[s]], y=[ys[s]], mode="markers", marker=dict(symbol="square-open", size=34 if lab.zeilen <= 10 else 28,
                                 color=farbe, line=dict(width=3)), name=name, hoverinfo="skip"))
    # Rand: zwei unsichtbare Marker an den Ecken, damit der Maßstab beider Achsen gleich bleibt (scaleanchor nur mit autorange)
    fig.add_trace(go.Scatter(x=[-0.5, lab.spalten - 0.5], y=[-0.5, lab.zeilen - 0.5], mode="markers", marker=dict(opacity=0), showlegend=False, hoverinfo="skip"))
    fig.update_layout(height=470, margin=dict(l=10, r=10, t=10, b=10), legend=dict(orientation="h", y=-0.05), plot_bgcolor="rgba(0,0,0,0)")
    fig.update_xaxes(showgrid=False, zeroline=False, showticklabels=False, constrain="domain", fixedrange=True)
    fig.update_yaxes(showgrid=False, zeroline=False, showticklabels=False, autorange="reversed", scaleanchor="x", fixedrange=True)
    return fig


def build_streuung(zeilen):
    """Pfadtrefferquote gegen Regret je festem Labyrinth; Ausfälle rot; die gestrichelte Linie ist die Ausfallschwelle."""
    fig = go.Figure()
    for ausfall, farbe, name in ((False, C.COLOR_RICHTIG, "kein Ausfall"), (True, C.COLOR_FALSCH, "Ausfall")):
        gruppen = {}                                                    # Punkte mit gleicher Lage überdecken sich: eine Marke, die Zahl der Labyrinthe steht daneben
        for z in (z for z in zeilen if z["ausfall"] == ausfall):
            gruppen.setdefault((round(100 * z["treffer"], 1), round(z["regret"], 2)), []).append(z["seed"])
        xs, ys = [k[0] for k in gruppen], [k[1] for k in gruppen]
        anzahl = [len(v) for v in gruppen.values()]
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="markers+text", name=name, text=[str(n) if n > 1 else "" for n in anzahl], textposition="top center",
                                 marker=dict(color=farbe, size=[min(9 + 2 * n, 30) for n in anzahl], opacity=0.75),
                                 customdata=[[n, ", ".join(str(s) for s in v[:6]) + (" …" if len(v) > 6 else "")] for n, v in zip(anzahl, gruppen.values())],
                                 hovertemplate="%{customdata[0]} Labyrinth(e), Seeds %{customdata[1]}<br>Pfadtrefferquote %{x:.1f} %<br>Regret %{y:.2f}<extra></extra>"))
    fig.add_hline(y=B.AUSFALL_SCHWELLE, line_dash="dot", line_color="rgba(120,120,120,0.8)")
    fig.update_xaxes(title_text="Pfadtrefferquote (%) – Zahl neben dem Punkt: so viele Labyrinthe an derselben Stelle", range=[40, 103])
    fig.update_yaxes(title_text="Regret")
    return _base(fig, 380)


def build_laeufe(rows):
    """Ausfälle (Balken) und Median des Regrets (Linie) je Zahl der Experten-Läufe."""
    xs = [str(r["laeufe"]) for r in rows]
    fig = go.Figure()
    fig.add_trace(go.Bar(x=xs, y=[r["ausfaelle"] for r in rows], name="Ausfälle (von 40)", marker_color="rgba(192,57,43,0.55)",
                         hovertemplate="%{x} Läufe: %{y} Ausfälle<extra></extra>"))
    fig.add_trace(go.Scatter(x=xs, y=[r["median"] for r in rows], name="Median des Regrets", mode="lines+markers", yaxis="y2",
                             line=dict(color=C.COLOR_LINE, width=3), hovertemplate="%{x} Läufe: Median %{y:.2f}<extra></extra>"))
    fig.update_xaxes(title_text="Läufe des Experten (Daten des Lerners)", type="category")
    fig.update_layout(yaxis=dict(title="Ausfälle (von 40 Labyrinthen)", range=[0, 40], fixedrange=True),
                      yaxis2=dict(overlaying="y", side="right", title="Median des Regrets", fixedrange=True, rangemode="tozero", showgrid=False))
    return _base(fig, 380)
