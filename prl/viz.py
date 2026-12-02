"""Wizualizacje: interaktywna mapa (Leaflet, HTML), wykres PNG (matplotlib) i wycinki detekcji."""
from __future__ import annotations

import json
import math
import os

import cv2
import numpy as np

from . import logger

log = logger.get("viz")

_COL = {"tent": "#1f6feb", "person": "#d62728"}
_PL = {"tent": "namiot", "person": "człowiek"}


def map_html(path, title, zone_ll, end_ll, track_ll, dets, targets, all_clusters, plan, fallback=None, overlays=None):
    data = dict(
        zone=[list(p) for p in zone_ll], end=list(end_ll), track=[list(p) for p in track_ll],
        dets=[dict(c=d.cls, lat=d.lat, lon=d.lon, conf=round(d.conf, 2), f=d.frame) for d in dets],
        targets=[dict(c=t.cls, lat=t.lat, lon=t.lon, r95=round(t.r95_m, 2), conf=round(t.confidence, 3),
                      n=t.n_obs, src=t.source) for t in targets.values()],
        clusters=[dict(c=t.cls, lat=t.lat, lon=t.lon, n=t.n_obs, conf=round(t.confidence, 3)) for t in all_clusters],
        drops=plan["drops"] if plan else [], fallback=fallback or [], overlays=overlays or [],
    )
    html = _HTML.replace("__TITLE__", title).replace("__DATA__", json.dumps(data))
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(html)
    log.info("Zapisano mapę %s", path)


_HTML = r"""<!DOCTYPE html>
<html lang="pl"><head><meta charset="utf-8"><title>__TITLE__</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css">
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<style>html,body,#m{height:100%;margin:0;font-family:system-ui,sans-serif}
.box{background:#fff;padding:8px 10px;border-radius:6px;box-shadow:0 1px 4px #0004;font-size:13px;line-height:1.45}
.box b{font-size:14px}</style></head><body><div id="m"></div><script>
const D=__DATA__;
const m=L.map('m');
const sat=L.tileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}',{maxZoom:21,maxNativeZoom:19,attribution:'Esri World Imagery'});
const osm=L.tileLayer('https://tile.openstreetmap.org/{z}/{x}/{y}.png',{maxZoom:21,maxNativeZoom:19,attribution:'© OpenStreetMap'});
sat.addTo(m);
// --- zdjęcia z drona zrzutowane na ziemię (pod znacznikami)
const pane=m.createPane('photos'); pane.style.zIndex=350;
const G={}, imgs=[];
D.overlays.forEach(o=>{const im=L.imageOverlay(o.src,o.bounds,{pane:'photos',opacity:0.9,interactive:true})
 .bindTooltip(o.name+'<br>AGL '+o.agl+' m, kurs '+o.yaw+'°',{sticky:true}); imgs.push(im);
 (G[o.group]=G[o.group]||L.layerGroup()).addLayer(im);});
const ovl={}; Object.keys(G).forEach(k=>{ovl[k]=G[k]; if(!k.startsWith('Wszystkie')) G[k].addTo(m);});
L.control.layers({'Satelita':sat,'OSM':osm},ovl,{collapsed:false}).addTo(m);
if(imgs.length){const oc=L.control({position:'topleft'}); oc.onAdd=()=>{const e=L.DomUtil.create('div','box');
 e.innerHTML='Przezroczystość zdjęć<br><input type="range" min="0" max="100" value="90" style="width:130px">';
 L.DomEvent.disableClickPropagation(e); e.querySelector('input').oninput=ev=>imgs.forEach(i=>i.setOpacity(ev.target.value/100)); return e}; oc.addTo(m);}
const col={tent:'#2f81f7',person:'#ff4d4f'}, pl={tent:'namiot',person:'człowiek'};
const zone=L.polygon(D.zone,{color:'#ffd33d',weight:2,fillOpacity:0.05}).addTo(m).bindTooltip('Strefa przeszukiwania');
if(D.track.length) L.polyline(D.track,{color:'#ffffff',weight:1,opacity:0.6,dashArray:'3 4'}).addTo(m).bindTooltip('Trasa przelotu (zdjęcia)');
L.circleMarker(D.end,{radius:7,color:'#000',fillColor:'#ffd33d',fillOpacity:1}).addTo(m).bindTooltip('Koniec przeszukiwania',{permanent:true,direction:'right'});
D.dets.forEach(d=>L.circleMarker([d.lat,d.lon],{radius:3,color:col[d.c],weight:1,fillOpacity:0.6}).addTo(m).bindTooltip(pl[d.c]+' '+d.conf+'<br>'+d.f));
D.targets.forEach(t=>{L.circle([t.lat,t.lon],{radius:t.r95,color:col[t.c],weight:2,fillOpacity:0.15}).addTo(m);
 L.circleMarker([t.lat,t.lon],{radius:6,color:'#fff',weight:2,fillColor:col[t.c],fillOpacity:1}).addTo(m)
 .bindTooltip('<b>'+pl[t.c]+'</b> ('+t.src+')<br>'+t.lat.toFixed(7)+', '+t.lon.toFixed(7)+'<br>pewność '+t.conf+', n='+t.n+'<br>r95 = '+t.r95+' m',{permanent:true,direction:'left'});});
D.fallback.forEach((p,i)=>L.marker([p[0],p[1]],{opacity:0.6}).addTo(m).bindTooltip('Punkt zapasowy '+(i+1)));
D.drops.forEach((d,i)=>{const c=col[d.target];
 L.polyline([d.iap_ll,d.drop_ll],{color:c,weight:3,dashArray:'6 6'}).addTo(m);
 L.polyline([d.drop_ll,d.exit_ll],{color:c,weight:3}).addTo(m);
 L.polyline([d.drop_ll,d.target_ll],{color:'#fff',weight:1,dashArray:'2 4'}).addTo(m);
 L.circleMarker(d.iap_ll,{radius:4,color:c}).addTo(m).bindTooltip('IAP '+(i+1));
 L.circleMarker(d.drop_ll,{radius:8,color:'#000',weight:2,fillColor:c,fillOpacity:1}).addTo(m)
 .bindTooltip('<b>Zrzut '+(i+1)+': '+pl[d.target]+'</b><br>'+d.drop_ll[0].toFixed(7)+', '+d.drop_ll[1].toFixed(7)+
 '<br>kurs '+d.course_deg+'°, V='+d.airspeed_ms+' m/s, h='+d.alt_agl_m+' m AGL<br>rzut '+d.throw_along_m+' m, t='+d.t_fall_s+' s',{permanent:true,direction:'right'});});
const b=zone.getBounds(); D.drops.forEach(d=>{b.extend(d.iap_ll);b.extend(d.exit_ll)}); b.extend(D.end); D.overlays.forEach(o=>{if(!o.group.startsWith('Wszystkie')) b.extend(o.bounds)}); m.fitBounds(b.pad(0.15));
const lg=L.control({position:'bottomleft'}); lg.onAdd=()=>{const e=L.DomUtil.create('div','box');
e.innerHTML='<b>__TITLE__</b><br><span style="color:#2f81f7">●</span> namiot &nbsp; <span style="color:#ff4d4f">●</span> człowiek<br>małe kropki: pojedyncze detekcje<br>okrąg: obszar 95 % pozycji celu<br>linia przerywana: prosta podejścia (IAP → zrzut)<br>zdjęcia z drona: warstwy w prawym górnym rogu';return e}; lg.addTo(m);
</script></body></html>"""


def map_png(path, title, lf, zone_ll, end_ll, track_ll, dets, targets, plan, fallback=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def en(ll):
        a = np.asarray(ll, float).reshape(-1, 2)
        e, n = lf.to_en(a[:, 0], a[:, 1])
        return np.stack([e, n], 1)

    fig, ax = plt.subplots(figsize=(9, 8), dpi=130)
    z = en(zone_ll)
    ax.fill(z[:, 0], z[:, 1], color="#ffd33d", alpha=0.12, label="strefa przeszukiwania")
    ax.plot(*np.vstack([z, z[:1]]).T, color="#b08800", lw=1.5)
    if len(track_ll):
        t = en(track_ll)
        ax.plot(t[:, 0], t[:, 1], color="0.6", lw=0.8, ls=":", label="trasa (pozycje zdjęć)")
    e = en([end_ll])[0]
    ax.plot(*e, marker="*", ms=16, color="#b08800", mec="k", label="koniec przeszukiwania")
    for cls in ("tent", "person"):
        pts = np.array([[d.e, d.n] for d in dets if d.cls == cls])
        if len(pts):
            ax.scatter(pts[:, 0], pts[:, 1], s=10, color=_COL[cls], alpha=0.45, label=f"detekcje: {_PL[cls]}")
    for t in targets.values():
        ax.add_patch(plt.Circle((t.e, t.n), t.r95_m, color=_COL[t.cls], alpha=0.18))
        ax.plot(t.e, t.n, "o", ms=9, color=_COL[t.cls], mec="w", mew=1.5)
        off = (10, 10) if t.cls == "person" else (-10, -34)
        ax.annotate(f"{_PL[t.cls]}\n{t.lat:.7f}, {t.lon:.7f}\nr95={t.r95_m:.1f} m", (t.e, t.n), xytext=off,
                    textcoords="offset points", fontsize=7.5, ha="left" if off[0] > 0 else "right",
                    bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.75))
    if fallback:
        f = en(fallback)
        ax.plot(f[:, 0], f[:, 1], "x", color="k", ms=8, label="punkty zapasowe")
    if plan:
        for i, d in enumerate(plan["drops"], 1):
            c = _COL[d["target"]]
            iap, dp, ex, tg = en([d["iap_ll"]])[0], en([d["drop_ll"]])[0], en([d["exit_ll"]])[0], en([d["target_ll"]])[0]
            ax.plot([iap[0], dp[0]], [iap[1], dp[1]], ls="--", color=c, lw=2)
            ax.plot([dp[0], ex[0]], [dp[1], ex[1]], color=c, lw=2)
            ax.annotate("", xy=ex, xytext=dp, arrowprops=dict(arrowstyle="->", color=c, lw=2))
            ax.plot([dp[0], tg[0]], [dp[1], tg[1]], ls=":", color="k", lw=0.8)
            ax.plot(*dp, "s", ms=9, color=c, mec="k")
            ax.annotate(f"zrzut {i}\nkurs {d['course_deg']:.0f}°", dp, xytext=(-10, -22), textcoords="offset points",
                        fontsize=7.5, ha="right")
    ax.set_aspect("equal")
    ax.grid(alpha=0.3)
    ax.set_xlabel("E [m]")
    ax.set_ylabel("N [m]")
    ax.set_title(title)
    ax.legend(fontsize=7.5, loc="best")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    log.info("Zapisano wykres %s", path)


def save_crop(img, det, path, pad=60):
    H, W = img.shape[:2]
    x0, y0 = max(0, det.x - pad), max(0, det.y - pad)
    x1, y1 = min(W, det.x + det.w + pad), min(H, det.y + det.h + pad)
    c = cv2.convertScaleAbs(img[y0:y1, x0:x1].copy(), alpha=1.8)
    col = (255, 120, 30) if det.cls == "tent" else (60, 60, 255)
    cv2.rectangle(c, (det.x - x0, det.y - y0), (det.x - x0 + det.w, det.y - y0 + det.h), col, 2)
    cv2.putText(c, f"{det.cls} {det.conf:.2f}", (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
    cv2.imwrite(path, c, [cv2.IMWRITE_JPEG_QUALITY, 85])
