import json, math
import numpy as np, pandas as pd, altair as alt

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

SRC = BASE_DIR / "data" / "Missing_Migrants_Global_Figures_allData.csv"
alt.data_transformers.disable_max_rows()
raw = pd.read_csv(SRC)

# clean data
df = pd.DataFrame()
xy = raw["Coordinates"].str.split(",", expand=True).astype(float)
df["lat"] = xy[0].round(3)
df["lon"] = xy[1].round(3)
df["date"] = pd.to_datetime(raw["Incident Date"])
df["month"] = df["date"].dt.to_period("M").dt.to_timestamp().dt.strftime("%Y-%m-%d")
df["dm"] = raw["Total Number of Dead and Missing"].astype(int)
df["d"] = raw["Number of Dead"].fillna(0).astype(int)
df["m"] = (df["dm"] - df["d"]).clip(lower=0)
CAUSE = {
    "Drowning": "Drowning",
    "Violence": "Violence",
    "Harsh environmental conditions / lack of adequate shelter, food, water": "Harsh environment",
    "Vehicle accident / death linked to hazardous transport": "Hazardous transport",
    "Sickness / lack of access to adequate healthcare": "Sickness / no healthcare",
    "Accidental death": "Accidental death",
    "Multiple or Unknown": "Multiple / Unknown",
}
df["cause"] = (
    raw["Cause of Death"].map(CAUSE).fillna("Multiple / Unknown")
)  
df["q"] = (
    raw["Source Quality"]
    .astype(str)
    .str.split(",")
    .apply(lambda l: min(int(x) for x in l))
)  
df["route"] = raw["Migration Route"].fillna("Not specified")
df["country"] = raw["Country of Incident"].fillna("Unknown")
df["when"] = df["date"].dt.strftime("%d %b %Y")
df["partial"] = df["date"].dt.year == 2026
df = df.dropna(subset=["lat", "lon"])
df = df[(df.lat.abs() <= 85) & (df.lon.abs() <= 180)]

# make hexagon grid on map
S = 2.6

def to_hex(lon, lat):
    q = (math.sqrt(3) / 3 * lon - 1 / 3 * lat) / S
    r = (2 / 3 * lat) / S
    x, z = q, r
    y = -x - z
    rx, ry, rz = round(x), round(y), round(z)
    dx, dy, dz = abs(rx - x), abs(ry - y), abs(rz - z)
    if dx > dy and dx > dz:
        rx = -ry - rz
    elif dy > dz:
        ry = -rx - rz
    return rx, rz


hx = [to_hex(a, b) for a, b in zip(df.lon, df.lat)]
df["hex"] = [f"{q}_{r}" for q, r in hx]


def corners(q, r):
    cx = S * math.sqrt(3) * (q + r / 2)
    cy = S * 1.5 * r
    return [
        [
            round(cx + S * math.cos(math.radians(60 * i - 30)), 3),
            round(cy + S * math.sin(math.radians(60 * i - 30)), 3),
        ]
        for i in range(6)
    ]


feats = []
for h in df["hex"].unique():
    q, r = map(int, h.split("_"))
    c = corners(q, r)[::-1]
    c.append(c[0])
    feats.append(
        {
            "type": "Feature",
            "properties": {"hex": h},
            "geometry": {"type": "Polygon", "coordinates": [c]},
        }
    )
hexdata = alt.Data(values=feats)
print("rows", len(df), "hexes", len(feats))

df = df.drop(columns=["date"])
land_path = BASE_DIR / "data" / "countries-50m.json"

with open(land_path, "r", encoding="utf-8") as f:
    land = json.load(f)

landdata = alt.Data(
    values=land, format=alt.DataFormat(type="topojson", feature="countries")
)

# parameters
brush = alt.selection_interval(encodings=["x"], name="brush")
causesel = alt.selection_point(fields=["cause"], name="causesel")
minq = alt.param(
    name="minq",
    value=1,
    bind=alt.binding_range(min=1, max=5, step=1, name="Source quality"),
)
measure = alt.param(
    name="measure",
    value="Dead + missing",
    bind=alt.binding_radio(
        options=["Dead + missing", "Dead only", "Missing only"], name="Count: "
    ),
)
NCALC = (
    "measure == 'Dead only' ? datum.d : measure == 'Missing only' ? datum.m : datum.dm"
)

causes = [
    "Drowning",
    "Hazardous transport",
    "Sickness / no healthcare",
    "Harsh environment",
    "Violence",
    "Accidental death",
    "Multiple / Unknown",
]
cols = ["#0072B2", "#140A0F", "#009E25", "#8B5A2B", "#6A3D9A", "#E956E7", "#9a9a9a"]
cscale = alt.Scale(domain=causes, range=cols)

SIZESCALE = alt.Scale(type="sqrt", domain=[100, 1100], range=[45, 750])


def base():
    return alt.Chart(df)


# map: hexagons and cirlces
sea = alt.Chart(landdata).mark_geoshape(
    fill="#cbfac8", stroke="#0b0b0b", strokeWidth=0.4
)
hexes = (
    base()
    .transform_calculate(n=NCALC, m="toDate(datum.month)")
    .transform_filter("datum.q >= minq")
    .transform_filter(brush)
    .transform_filter(causesel)
    .transform_aggregate(total="sum(n)", incidents="count()", groupby=["hex"])
    .transform_filter("datum.total > 0")
    .transform_lookup(
        lookup="hex", from_=alt.LookupData(hexdata, "properties.hex"), as_="geo"
    )
    .mark_geoshape(stroke="#ffffff", strokeWidth=0.3, opacity=0.92)
    .encode(
        shape="geo:G",
        color=alt.Color(
            "total:Q",
            scale=alt.Scale(
                type="sqrt", range=["#ffe45e", "#f9a03f", "#e03a1e", "#8b0000"]
            ),
            legend=alt.Legend(
                title="No. of deaths and/or missing people per hexagon",
                orient="none",
                legendX=12,
                legendY=292,
                direction="horizontal",
                gradientLength=170,
                titleLimit=260,
                titleFontSize=10,
                labelFontSize=9,
                fillColor="white",
                padding=6,
                cornerRadius=4,
            ),
        ),
        tooltip=[
            alt.Tooltip("total:Q", title="No. of deaths and/or missing"),
            alt.Tooltip("incidents:Q", title="Incidents"),
        ],
    )
)
dots = (
    base()
    .transform_calculate(n=NCALC, m="toDate(datum.month)")
    .transform_filter("datum.q >= minq")
    .transform_filter(brush)
    .transform_filter(causesel)
    .transform_filter("datum.n >= 100")
    .mark_circle(opacity=0.9, stroke="#ffffff", strokeWidth=0.8)
    .encode(
        longitude="lon:Q",
        latitude="lat:Q",
        size=alt.Size("n:Q", scale=SIZESCALE, legend=None),
        color=alt.Color("cause:N", scale=cscale, legend=None),
        tooltip=[
            alt.Tooltip("when:N", title="Date"),
            alt.Tooltip("n:Q", title="No. of deaths and/or missing"),
            alt.Tooltip("cause:N", title="Cause"),
            alt.Tooltip("route:N", title="Route"),
            alt.Tooltip("country:N", title="Country"),
        ],
    )
)
themap = (
    alt.layer(sea, hexes, dots)
    .resolve_scale(color="independent", size="independent")
    .project(type="equalEarth", scale=150, translate=[400, 240])
    .properties(width=800, height=360)
)

# cause of death bar chart and filter
bars = (
    base()
    .transform_calculate(n=NCALC, m="toDate(datum.month)")
    .transform_filter("datum.q >= minq")
    .transform_filter(brush)
    .transform_aggregate(total="sum(n)", groupby=["cause"])
    .mark_bar()
    .encode(
        y=alt.Y(
            "cause:N",
            sort=causes,
            title="Cause of death",
            axis=alt.Axis(
                labelFontSize=11,
                labelLimit=150,
                minExtent=180,
                maxExtent=180,
                ticks=False,
                domain=False,
            ),
        ),
        x=alt.X(
            "total:Q",
            title="Number of deaths and/or missing",
            axis=alt.Axis(grid=False, format="~s", tickCount=4),
        ),
        color=alt.Color("cause:N", scale=cscale, legend=None),
        opacity=alt.condition(causesel, alt.value(1), alt.value(0.3)),
        tooltip=[
            alt.Tooltip("cause:N"),
            alt.Tooltip("total:Q", title="No. of deaths and/or missing", format=","),
        ],
    )
    .add_params(causesel)
    .properties(
        width=230,
        height=240,
        title=alt.TitleParams(
            "Number of deaths and/or missing by cause",
            subtitle="(click on bar to filter map)",
            fontSize=12,
            subtitleFontSize=10,
            anchor="start",
            color="#8b0000",
            subtitleColor="#4b4a4a",
            offset = 0.05,
        ),
    )
)

# timeline bar chart
tl = (
    base()
    .transform_calculate(n=NCALC)
    .transform_filter("datum.q >= minq")
    .transform_filter(causesel)
    .transform_aggregate(total="sum(n)", partial="max(partial)", groupby=["month"])
    .transform_calculate(m="toDate(datum.month)")
    .mark_bar(size=3)
    .encode(
        x=alt.X(
            "m:T",
            title="Year",
            axis=alt.Axis(format="%Y", tickCount="year", labelFontSize=10),
        ),
        y=alt.Y(
            "total:Q",
            title="No. of deaths and/or missing",
            axis=alt.Axis(grid=True, tickCount=3),
        ),
        color=alt.condition(
            "datum.partial", alt.value("#c9b98d"), alt.value("#5d6b78")
        ),
        tooltip=[
            alt.Tooltip("month:N", title="Month"),
            alt.Tooltip("total:Q", title="No. of deaths and/or missing"),
        ],
    )
)
tl = tl.transform_calculate(m="toDate(datum.month)")
note = (
    alt.Chart(
        pd.DataFrame(
            {
                "m": ["2026-01-01"],
                "t": ["2026 is a partial year"],
            }
        )
    )
    .transform_calculate(mm="toDate(datum.m)")
    .mark_text(align="right", baseline="top", dx=-2, fontSize=10, color="#7a6a3a")
    .encode(x=alt.X("mm:T", title="Year"), y=alt.value(2), text="t:N")
)
timeline = alt.layer(tl.add_params(brush), note).properties(
    width=700,
    height=110,
    title=alt.TitleParams(
        "Number of deaths over time",
        subtitle="Click and drag to select a period. Click outside the selected period to clear.",
        fontSize=12,
        subtitleFontSize=10,
        anchor="start",
        color="#8b0000",
        subtitleColor="#4b4a4a",
        offset=0.05,
    ),
)

# incident circle legend
sizeleg = (
    alt.Chart(pd.DataFrame({"n": [100, 500, 1000]}))
    .mark_point(opacity=0)
    .encode(
        size=alt.Size(
            "n:Q",
            scale=SIZESCALE,
            legend=alt.Legend(
                title="Incidents with 100+ deaths and missing ",
                titleColor="#8b0000",
                orient="none",
                legendX=-80,
                legendY=4,
                direction="horizontal",
                values=[100, 500, 1000],
                symbolType="circle",
                symbolFillColor="#333333",
                symbolStrokeColor="#999999",
                symbolOpacity=1,
                titleFontSize=11,
                labelFontSize=10,
                columnPadding=24,
                titleLimit=280,
            ),
        )
    )
    .properties(width=230, height=70)
)

# live summary
readout = (
    base()
    .transform_calculate(n=NCALC, m="toDate(datum.month)")
    .transform_filter("datum.q >= minq")
    .transform_filter(brush)
    .transform_filter(causesel)
    .transform_aggregate(
        total="sum(n)",
        inc="count()",
        t0="min(m)",
        t1="max(m)",
        cmin="min(cause)",
        cdist="distinct(cause)",
    )
    .transform_calculate(
        txt="'Currently showing: ' + timeFormat(datum.t0,'%b %Y') + ' to ' + timeFormat(datum.t1,'%b %Y') + '   |   ' + format(datum.total,',') + (measure == 'Dead only' ? ' dead' : measure == 'Missing only' ? ' missing' : ' dead or missing') + ' in ' + format(datum.inc,',') + ' incidents   |   ' + (datum.cdist == 1 ? datum.cmin : 'All causes of death')"
    )
    .mark_text(
        align="left", baseline="middle", fontSize=20, fontWeight="bold", color="#8b0000"
    )
    .encode(text="txt:N", x=alt.value(0), y=alt.value(35))
    .properties(width=1000, height=22)
)


right = (
    alt.vconcat(bars, sizeleg, spacing=30)
    .resolve_scale(size="independent")
    .resolve_legend(size="independent")
)
top = (
    alt.hconcat(themap, right, spacing=20)
    .resolve_scale(size="independent")
    .resolve_legend(size="independent", color="independent")
)
final = (
    alt.vconcat(readout, top, timeline, spacing=5)
    .resolve_scale(size="independent")
    .resolve_legend(size="independent", color="independent")
    .add_params(minq, measure)
    .properties(
        title=alt.TitleParams(
            "Where, when and how do people die on migration routes?",
            fontSize=40,
            anchor="start",
            offset=0,
        )
    )
    .configure_view(stroke=None)
    .configure(background="white")
)

# map zoom and reset
import vl_convert as vlc, copy

spec = final.to_dict()
vg = vlc.vegalite_to_vega(spec)
if isinstance(vg, str):
    vg = json.loads(vg)
INIT = {"s": 150, "tx": 400, "ty": 240}


def groups(m):
    for g in m:
        if g.get("type") == "group":
            yield g
            yield from groups(g.get("marks", []))


allg = list(groups(vg["marks"]))
mapg = [
    g
    for g in allg
    if any(x.get("type") == "shape" for x in g.get("marks", []))
    and any(x.get("type") == "symbol" for x in g.get("marks", []))
][0]

MAPBOX_DEFAULT = [0, 80, 800, 360]
INMAP = "x() >= mapBox[0] && x() <= mapBox[0] + mapBox[2] && y() >= mapBox[1] && y() <= mapBox[1] + mapBox[3]"
newS = "clamp(mapView.s*pow(1.0015, -event.deltaY*pow(16, event.deltaMode)), 150, 9000)"
cx = "(x() - mapBox[0])"
cy = "(y() - mapBox[1])"
wheel = (
    "{s: %s, tx: (%s) <= 150 ? 400 : %s - (%s - mapView.tx) * (%s) / mapView.s, "
    "ty: (%s) <= 150 ? 240 : %s - (%s - mapView.ty) * (%s) / mapView.s}"
) % (newS, newS, cx, cx, newS, newS, cy, cy, newS)
wheel = "(%s) ? %s : mapView" % (INMAP, wheel)
vg["signals"] += [
    {"name": "mapBox", "value": MAPBOX_DEFAULT},
    {"name": "resetTick", "value": 0},
    {
        "name": "dragOK",
        "value": False,
        "on": [{"events": {"source": "view", "type": "pointerdown"}, "update": INMAP}],
    },
    {
        "name": "mapView",
        "value": INIT,
        "on": [
            {
                "events": {"source": "view", "type": "wheel"},
                "update": wheel,
            },
            {
                "events": {
                    "source": "window",
                    "type": "pointermove",
                    "between": [
                        {"source": "view", "type": "pointerdown"},
                        {"source": "window", "type": "pointerup"},
                    ],
                },
                "update": "dragOK ? {s: mapView.s, tx: mapView.tx + event.movementX, ty: mapView.ty + event.movementY} : mapView",
            },
            {"events": {"signal": "resetTick"}, "update": "{s: 150, tx: 400, ty: 240}"},
        ],
    },
]
vg["projections"][0]["scale"] = {"signal": "mapView.s"}
vg["projections"][0]["translate"] = {"signal": "[mapView.tx, mapView.ty]"}
for mk in mapg["marks"]:
    mk["clip"] = True
mapg["encode"]["update"]["fill"] = {"value": "#abdafb"}
mapg["encode"]["update"]["cursor"] = {"value": "grab"}
vg["marks"][0].setdefault("encode", {}).setdefault("update", {})["stroke"] = {
    "value": None
}
for g in allg:
    for lg in g.get("legends", []):
        if "Incidents with 100+" in str(lg.get("title", "")):
            lg.setdefault("encode", {})["symbols"] = {
                "update": {
                    "fill": {"value": "#333333"},
                    "fillOpacity": {"value": 0.9},
                    "stroke": {"value": "#ffffff"},
                    "opacity": {"value": 1},
                }
            }

#hexagon legend
mapg["marks"].append(
    {
        "type": "group",
        "name": "map_hex_legend",
        "encode": {
            "update": {
                "x": {"value": 15},
                "y": {"value": 15},
                "width": {"value": 200},
                "height": {"value": 42},
            }
        },
        "marks": [
            {
                "type": "rect",
                "encode": {
                    "update": {
                        "width": {"value": 190},
                        "height": {"value": 42},
                        "fill": {"value": "#FEFDFD"},
                        "cornerRadius": {"value": 5},
                    }
                },
            },
            {
                "type": "path",
                "encode": {
                    "update": {
                        "path": {
                            "value": "M 21 10 L 32 16 L 32 26 L 21 32 L 10 26 L 10 16 Z"
                        },
                        "stroke": {"value": "#0f0e0e"},
                        "strokeWidth": {"value": 0.5},
                        "fill": {"value": "transparent"},
                    }
                },
            },
            {
                "type": "text",
                "encode": {
                    "update": {
                        "x": {"value": 38},
                        "y": {"value": 17},
                        "text": {"value": "Areas where deaths and missing"},
                        "fill": {"value": "#070707"},
                        "fontSize": {"value": 9.5},
                        "fontWeight": {"value": "bold"},
                        "baseline": {"value": "middle"},
                    }
                },
            },
            {
                "type": "text",
                "encode": {
                    "update": {
                        "x": {"value": 45},
                        "y": {"value": 28},
                        "text": {"value": "people have been recorded"},
                        "fill": {"value": "#0d0d0d"},
                        "fontSize": {"value": 9.5},
                        "fontWeight": {"value": "bold"},
                        "baseline": {"value": "middle"},
                    }
                },
            },
        ],
    }
)


# reset button
def add_reset_handlers(signals):
    for sg in signals:
        extra = []
        for o in sg.get("on", []):
            ev = o.get("events")
            evs = ev if isinstance(ev, list) else [ev]
            if any(isinstance(e, dict) and e.get("type") == "dblclick" for e in evs):
                c = copy.deepcopy(o)
                c["events"] = [{"source": "window", "type": "mmreset"}]
                extra.append(c)
        sg["on"] = sg.get("on", []) + extra


add_reset_handlers(vg["signals"])
for g in allg:
    add_reset_handlers(g.get("signals", []))

# create boxes around legends
BOX_FILL, BOX_LINE, BOX_WIDTH, BOX_ROUND = (
    "#fafafa",
    "#888888",
    1,
    8,
)  
PANEL_X, PANEL_W = -206, 453 
BOXES = [
    ("box_cause", -36, 317), 
    ("box_circle", 295, 68),
]  
rightcol = [
    g
    for g in allg
    if any(
        "Incidents with 100+" in str(lg.get("title", ""))
        for c in g.get("marks", [])
        if c.get("type") == "group"
        for lg in c.get("legends", [])
    )
][0]
for i, (name, top, height) in enumerate(BOXES):
    rightcol["marks"].insert(
        i,
        {
            "type": "rect",
            "name": name,
            "encode": {
                "update": {
                    "x": {"value": PANEL_X},
                    "y": {"value": top},
                    "width": {"value": PANEL_W},
                    "height": {"value": height},
                    "fill": {"value": BOX_FILL},
                    "stroke": {"value": BOX_LINE},
                    "strokeWidth": {"value": BOX_WIDTH},
                    "cornerRadius": {"value": BOX_ROUND},
                }
            },
        },
    )

# html
html = """<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>Missing Migrants: where and how people die on migration routes</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<script src="https://cdn.jsdelivr.net/npm/vega@6.2.0"></script>
<script src="https://cdn.jsdelivr.net/npm/vega-lite@6.4.1"></script>
<script src="https://cdn.jsdelivr.net/npm/vega-embed@7.0.2"></script>
<style>body{font-family:Helvetica,Arial,sans-serif;margin:4px 14px;color:#222}
#vis{user-select:none}
#bar{display:flex;justify-content:flex-end;;align-items:center;margin-bottom:6px;font-size:13px}
button{padding:6px 14px;font-size:13px;border:1px solid #888;border-radius:5px;background:#f4f4f4;cursor:pointer}button:hover{background:#e6e6e6}
.vega-bindings{font-size:13px;margin-top:10px;display:flex;flex-direction:column;align-items:flex-start;gap:12px;max-width:480px}
.vega-bindings .vega-bind-name{
    color:#8b0000; font-weight:bold;
}
.vega-bind{display:block;border:1px solid #888;border-radius:8px;padding:8px 14px;background:#fafafa}


.srcq label{display:block}
.srcq .vega-bind-name{display:block;font-weight:bold;margin-bottom:2px; font-size: 12px; color:#8b0000}
.srcq label > span:not(.vega-bind-name){display:none}       /* hide the little number next to the slider */
.srcq input[type=range]{-webkit-appearance:none;appearance:none;display:block;width:230px;height:6px;margin:12px 0 0;padding:0;background:#b9b9b9;border-radius:3px;outline:none;cursor:pointer}
.srcq input[type=range]::-webkit-slider-thumb{-webkit-appearance:none;appearance:none;box-sizing:border-box;width:18px;height:18px;border-radius:50%;background:#0072B2;border:2px solid #fff;box-shadow:0 0 0 1px #777;cursor:pointer}
.srcq input[type=range]::-moz-range-thumb{box-sizing:border-box;width:18px;height:18px;border-radius:50%;background:#f4f4f4;border:2px solid #fff;box-shadow:0 0 0 1px #777;cursor:pointer}
.srcq .ticks{position:relative;width:230px;height:18px;margin-top:6px;font-size:12px}
.srcq .ticks span{position:absolute;top:0;transform:translateX(-50%)}
</style></head><body>
<div id="bar"><button id="reset">Reset view</button></div>
<div id="vis"></div>
<script>
const spec=__SPEC__;
const NAMES=__NAMES__;
let view;


function boxOf(name){
  let hit=null;
  function walk(mark,ax,ay){
    for(const item of mark.items){
      const x=ax+(item.x||0), y=ay+(item.y||0);
      if(mark.marktype==='group'){
        if(mark.name===name) hit={x:x,y:y,w:item.width,h:item.height};
        for(const m of (item.items||[])) walk(m,x,y);
      }
    }
  }
  for(const m of view.scenegraph().root.items[0].items) walk(m,0,0);
  return hit;
}


function decorateSlider(){
  const range=document.querySelector('#vis .vega-bind input[type=range]');
  if(!range) return;
  const box=range.closest('.vega-bind');
  if(box.classList.contains('srcq')) return;
  box.classList.add('srcq');
  const lo=+range.min, hi=+range.max, step=+range.step||1;
  const ticks=document.createElement('div'); ticks.className='ticks';
  for(let v=lo; v<=hi; v+=step){
    const s=document.createElement('span'); s.textContent=v;
    s.style.left='calc(9px + (100% - 18px) * '+((v-lo)/(hi-lo))+')';   // 9px = half of the 18px handle
    ticks.appendChild(s);
  }
  box.appendChild(ticks);
}


function layout(){
  const m=boxOf(NAMES.map), t=boxOf(NAMES.timeline);
  if(m) view.signal('mapBox',[m.x,m.y,m.w,m.h]).run();
  const b=document.querySelector('#vis .vega-bindings');
  if(t && b){
    const o=view.origin(), p=view.padding();
    b.style.position='absolute';
    b.style.left=(p.left+o[0]+t.x+t.w+40)+'px';
    b.style.top=(p.top+o[1]+t.y-8)+'px';
  }
}


document.getElementById('vis').addEventListener('wheel', e => {
  if(!view) return;
  const c=document.querySelector('#vis canvas'); if(!c) return;
  const r=c.getBoundingClientRect(), o=view.origin(), p=view.padding(), b=view.signal('mapBox');
  const x=e.clientX-r.left-p.left-o[0], y=e.clientY-r.top-p.top-o[1];
  if(x>=b[0] && x<=b[0]+b[2] && y>=b[1] && y<=b[1]+b[3]) e.preventDefault();
}, {passive:false});

vegaEmbed('#vis', spec, {
    mode: 'vega',
    actions: false
}).then(r => {
    view = r.view;
    decorateSlider();
    layout();
});
document.getElementById('reset').onclick=()=>{
  if(!view) return;
  view.signal('resetTick',view.signal('resetTick')+1).runAsync();            
  window.dispatchEvent(new Event('mmreset'));                                   
};
</script></body></html>"""
output_path = BASE_DIR / "index.html"

tlg = [g for g in allg if any(sg["name"] == "brush_x" for sg in g.get("signals", []))][
    0
]
NAMES = json.dumps({"map": mapg["name"], "timeline": tlg["name"]})
output_path.write_text(
    html.replace("__SPEC__", json.dumps(vg, separators=(",", ":"))).replace(
        "__NAMES__", NAMES
    ),
    encoding="utf-8",
)
    

print("Visualisation generated")
print(f"HTML file: {output_path}")
