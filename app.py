from pathlib import Path
import html
import os
import time
import gradio as gr
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import StratifiedGroupKFold
import joblib
import pandas as pd
import plotly.express as px
ROOT = Path(__file__).parent
model = joblib.load(ROOT / "models" / "medallist_model.joblib")
df = pd.read_csv(ROOT / "data" / "processed" / "athletes_clean.csv")

genders = sorted(df["gender"].unique())
countries = sorted(zip(df["country"], df["country_code"]))
countries = list(dict.fromkeys(countries))  # remove repeats
disciplines = sorted(set(
    df["disciplines"].str.strip("[]").str.split(",")
    .str[0].str.strip(" '\"")))

medallists = pd.read_csv(ROOT / "data" / "processed" / "medallists_clean.csv")
df["age"] = (pd.Timestamp("2024-07-26") - pd.to_datetime(df["birth_date"])).dt.days // 365.25

# Calibrate the tuned model so its output can be read as a probability
X = df[["age", "gender", "country_code"]].assign(main_discipline=(
    df["disciplines"].str.strip("[]").str.split(",").str[0].str.strip(" '\"")))
y = df["code"].isin(medallists["code_athlete"])
groups = X["country_code"] + "|" + X["main_discipline"] + "|" + X["gender"]
folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=42).split(X, y, groups))
calibrated = CalibratedClassifierCV(clone(model), method="sigmoid", cv=folds).fit(X, y)

# Monitoring is on when WANDB_API_KEY is set (a Space secret on Hugging Face)
run = None
if os.getenv("WANDB_API_KEY"):
    try:
        import wandb
        run = wandb.init(project="paris2024-medallists", job_type="inference")
    except Exception as err:
        print("W&B logging is off:", err)

def log(data):
    if run:
        run.log(data)

def predict(age, gender, country_code, discipline):
    start = time.perf_counter()
    row = pd.DataFrame([{"age": age, "gender": gender,
                         "country_code": country_code,
                         "main_discipline": discipline}])
    prob = float(calibrated.predict_proba(row)[0, 1])
    x = model[:-1].transform(row)
    x = x.toarray() if hasattr(x, "toarray") else x
    parts = x[0] * model[-1].coef_[0]
    feature_names = model[:-1].get_feature_names_out()
    effects = [{"Feature": label, "Effect on log-odds": round(float(sum(
                    v for n, v in zip(feature_names, parts) if key in n)), 2)}
               for label, key in [("Age", "__age"), ("Gender", "__gender_"),
                                  ("Country", "__country_code_"),
                                  ("Discipline", "__main_discipline_")]]
    log({"age": age, "gender": gender, "country": country_code,
         "discipline": discipline, "probability": prob,
         "shift_from_base_rate": prob - float(y.mean()),
         "latency_ms": (time.perf_counter() - start) * 1000})
    return f"Estimated medal probability: {prob:.0%}", pd.DataFrame(effects)

def feedback(value):
    log({"feedback": value})
    gr.Info("Feedback recorded" if run else "W&B logging is off, so feedback was not saved")

events = pd.read_csv(ROOT / "data" / "raw" / "events.csv")
medals = pd.read_csv(ROOT / "data" / "processed" / "medals_clean.csv")
medal_cols = ["Gold Medal", "Silver Medal", "Bronze Medal"]
colors = ["#D4AF37", "#A8A9AD", "#CD7F32"]

# Global filters: an empty country or sport list means "all"
def split_list(text):
    return {p.strip(" '\"") for p in text.strip("[]").split(",")}

athlete_sports = df["disciplines"].apply(split_list)
all_sports = sorted(set().union(*athlete_sports))
country_choices = [(f"{n} ({c})", c) for n, c in countries]
names = {c: n for n, c in countries}

def filter_athletes(codes, sports):
    keep = pd.Series(True, index=df.index)
    if codes:
        keep &= df["country_code"].isin(codes)
    if sports:
        keep &= athlete_sports.apply(lambda s: bool(s & set(sports)))
    return df[keep]

def filter_medals(data, codes, sports, types):
    data = data[data["medal_type"].isin(types)]
    if codes:
        data = data[data["country_code"].isin(codes)]
    if sports:
        data = data[data["discipline"].isin(sports)]
    return data

def standings(m):
    t = (m.groupby(["country_code", "medal_type"]).size().unstack(fill_value=0)
         .reindex(columns=medal_cols, fill_value=0))
    t["Total"] = t.sum(axis=1)
    t = t.reset_index()
    t["country"] = t["country_code"].map(names).fillna(t["country_code"])
    return t.sort_values(["Total"] + medal_cols, ascending=False)

def overview(codes, sports, types):
    a = filter_athletes(codes, sports)
    m = filter_medals(medals, codes, sports, types)
    if codes or len(types) < 3:
        n_events = len(m.drop_duplicates(["discipline", "event"]))
    else:
        n_events = len(events[events["sport"].isin(sports)]) if sports else len(events)
    sport_set = set().union(*filter_athletes(codes, sports)["disciplines"].apply(split_list))
    if sports:
        sport_set &= set(sports)
    chart = donut = None
    if not m.empty:
        counts = m["medal_type"].value_counts().reindex(medal_cols, fill_value=0)
        donut = px.pie(names=counts.index, values=counts.values, hole=0.55,
                       color=counts.index, title="Medal distribution",
                       color_discrete_map=dict(zip(medal_cols, colors)))
        chart = px.bar(standings(m).head(10), x=medal_cols, y="country",
                       orientation="h", color_discrete_sequence=colors,
                       title="Top 10 by total medals",
                       labels={"value": "Medals", "variable": "Type", "country": ""})
        chart.update_yaxes(autorange="reversed")
    return (f"{len(a):,}", str(a["country_code"].nunique()), str(len(sport_set)),
            f"{len(m):,}", str(n_events), str(m["country_code"].nunique()),
            donut, chart)

def find_athletes(name, codes, sports, types):
    pool = filter_athletes(codes, sports)
    if len(types) < 3:
        won = filter_medals(medallists, codes, sports, types)
        pool = pool[pool["code"].isin(won["code_athlete"])]
    name = name.strip()
    if len(name) < 3:
        return gr.update(choices=[], value=None)
    found = pool[pool["name"].str.contains(name, case=False, regex=False, na=False)].head(50)
    choices = [(f"{a['name']} ({a['country_code']})", str(a["code"])) for _, a in found.iterrows()]
    return gr.update(choices=choices, value=choices[0][1] if choices else None)

def profile_card(code):
    if not code:
        return "<p>Type at least 3 letters of a name, then search.</p>"
    a = df[df["code"].astype(str) == code].iloc[0]
    def show(value, unit=""):
        if pd.isna(value) or value == 0:
            return "Not recorded"
        return html.escape(str(value).replace("<br>", "; ")) + unit
    won = medallists[medallists["code_athlete"].astype(str) == code]
    fields = {"NOC": f"{a['country']} ({a['country_code']})",
              "Height": show(a["height"], " cm"), "Weight": show(a["weight"], " kg"),
              "Coach": show(a["coach"]),
              "Disciplines": ", ".join(sorted(split_list(a["disciplines"]))),
              "Medals": "; ".join(won["medal_type"] + " - " + won["event"]) or "None"}
    rows = "".join(f"<p><b>{k}:</b> {v}</p>" for k, v in fields.items())
    return (f"<div style='display:flex;gap:24px;flex-wrap:wrap'>"
            f"<div style='font-size:96px' title='No photo in the dataset'>\U0001F464</div>"
            f"<div><h3>{html.escape(a['name'])}</h3>{rows}</div></div>")

def athlete_charts(codes, sports, types):
    a = filter_athletes(codes, sports)
    if len(types) < 3:
        won = filter_medals(medallists, codes, sports, types)
        a = a[a["code"].isin(won["code_athlete"])]
    if a.empty:
        return None, None
    ages = px.violin(a, x="gender", y="age", color="gender", box=True,
                     title="Age distribution")
    genders_pie = px.pie(a, names="gender", title="Gender distribution")
    return ages, genders_pie

continents = {
    "Africa": "ALG BOT CIV CPV EGY ETH KEN MAR RSA TUN UGA ZAM",
    "Americas": "ARG BRA CAN CHI COL CUB DMA DOM ECU GRN GUA JAM LCA MEX PAN PER PUR USA",
    "Asia": "BRN CHN HKG INA IND IRI JOR JPN KAZ KGZ KOR MAS MGL PAK PHI PRK QAT SGP THA TJK TPE UZB",
    "Europe": "ALB ARM AUT AZE BEL BUL CRO CYP CZE DEN ESP FRA GBR GEO GER GRE HUN IRL ISR ITA KOS LTU MDA NED NOR POL POR ROU SLO SRB SUI SVK SWE TUR UKR",
    "Oceania": "AUS FIJ NZL",
}
continent_of = {c: k for k, v in continents.items() for c in v.split()}

schedule = pd.read_csv(ROOT / "data" / "raw" / "schedules.csv")
days = sorted(schedule["day"].unique())
schedule["start"] = pd.to_datetime(schedule["start_date"].str[:19])
schedule["end"] = pd.to_datetime(schedule["end_date"].str[:19])

def show_schedule(day, medals_only, sports):
    s = schedule[schedule["day"] == day]
    if sports:
        s = s[s["discipline"].isin(sports)]
    if medals_only:
        s = s[s["event_medal"] > 0]
    s = s.sort_values("start")
    gantt = None
    if not s.empty:
        gantt = px.timeline(s, x_start="start", x_end="end", y="discipline",
                            color="discipline", hover_data=["event", "phase", "venue"],
                            title="Sessions (Paris time)")
        gantt.update_layout(showlegend=False, height=max(350, 24 * s["discipline"].nunique()))
        gantt.update_yaxes(autorange="reversed")
    table = pd.DataFrame({"Time (Paris)": s["start_date"].str[11:16],
                          "Discipline": s["discipline"], "Event": s["event"],
                          "Phase": s["phase"], "Venue": s["venue"]})
    return gantt, table

# Approximate coordinates of the venues in and around Paris
paris = pd.DataFrame([
    ("Aquatics Centre", 48.924, 2.355), ("Bercy Arena", 48.839, 2.379),
    ("Champ de Mars Arena", 48.853, 2.302), ("Château de Versailles", 48.805, 2.120),
    ("Eiffel Tower Stadium", 48.856, 2.297), ("Elancourt Hill", 48.791, 1.960),
    ("Grand Palais", 48.866, 2.312), ("Hôtel de Ville", 48.856, 2.352),
    ("Invalides", 48.861, 2.313), ("La Concorde", 48.866, 2.321),
    ("Le Bourget Sport Climbing Venue", 48.935, 2.425), ("Golf National", 48.754, 2.076),
    ("North Paris Arena", 48.971, 2.517), ("Parc des Princes", 48.841, 2.253),
    ("Paris La Defense Arena", 48.896, 2.230), ("Pont Alexandre III", 48.864, 2.314),
    ("Porte de La Chapelle Arena", 48.899, 2.360), ("Stade Roland-Garros", 48.847, 2.249),
    ("Saint-Quentin-en-Yvelines Velodrome", 48.788, 2.035), ("South Paris Arena", 48.830, 2.288),
    ("Stade de France", 48.924, 2.360), ("Trocadéro", 48.862, 2.288),
    ("Vaires-sur-Marne Nautical Stadium", 48.862, 2.634), ("Yves-du-Manoir Stadium", 48.929, 2.248),
], columns=["venue", "lat", "lon"])

def venue_map():
    fig = px.scatter_map(paris, lat="lat", lon="lon", hover_name="venue", zoom=9,
                         height=550, title="Venues in the Paris region")
    fig.update_traces(marker_size=12)
    return fig

# Olympic codes that differ from the ISO codes used by the map
iso = dict(pair.split(":") for pair in (
    "NED:NLD GER:DEU IRI:IRN BUL:BGR DEN:DNK CRO:HRV BRN:BHR SLO:SVN TPE:TWN "
    "PHI:PHL ALG:DZA INA:IDN RSA:ZAF SUI:CHE POR:PRT GRE:GRC BOT:BWA CHI:CHL "
    "GUA:GTM KOS:XKX MGL:MNG GRN:GRD MAS:MYS PUR:PRI ZAM:ZMB FIJ:FJI").split())

def global_analysis(codes, sports, types):
    m = filter_medals(medals, codes, sports, types)
    if m.empty:
        return None, None, None
    t = standings(m)
    world = px.choropleth(t.assign(iso3=t["country_code"].replace(iso)),
                          locations="iso3", color="Total", hover_name="country",
                          hover_data={"iso3": False, **{c: True for c in medal_cols}},
                          color_continuous_scale="YlOrRd", title="Total medals")
    top = t if codes else t.head(5)  # no country chosen: show the top 5
    bars = px.bar(top, x="country", y=medal_cols, barmode="group",
                  color_discrete_sequence=colors,
                  labels={"value": "Medals", "variable": "Type", "country": ""})
    m = m[m["country_code"].isin(top["country_code"])]
    m = m.assign(country=m["country_code"].map(names).fillna(m["country_code"]))
    m = m.assign(continent=m["country_code"].map(continent_of).fillna("Other (AIN, EOR)"))
    tree = px.treemap(m, path=["continent", "country", "discipline", "medal_type"],
                      title="Medals by continent, country, sport and type")
    return world, bars, tree

with gr.Blocks(title="Paris 2024 Analytics") as app:
    gr.Markdown("# Paris 2024 Olympics")
    with gr.Row():
        f_country = gr.Dropdown(country_choices, value=[], multiselect=True,
                                label="Country (empty = all)")
        f_sport = gr.Dropdown(all_sports, value=[], multiselect=True,
                              label="Sport (empty = all)")
        f_medal = gr.CheckboxGroup(medal_cols, value=medal_cols, label="Medal type")
    filters = [f_country, f_sport, f_medal]

    with gr.Tab("Overview"):
        with gr.Row():
            kpis = [gr.Textbox(label=x) for x in
                    ["Athletes", "Delegations", "Sports", "Medals", "Events",
                     "Medal-winning delegations"]]
        with gr.Row():
            donut_plot = gr.Plot()
            top_plot = gr.Plot()
    with gr.Tab("Global Analysis"):
        world_plot = gr.Plot()
        bar_plot = gr.Plot()
        tree_plot = gr.Plot()
    with gr.Tab("Athlete Profiles"):
        query = gr.Textbox(label="Athlete name", placeholder="e.g. Biles")
        button = gr.Button("Search")
        match = gr.Dropdown([], label="Matching athletes", interactive=True)
        card = gr.HTML(profile_card(None))
        with gr.Row():
            age_plot = gr.Plot()
            gender_plot = gr.Plot()
    with gr.Tab("Schedule"):
        gr.Markdown("Only the sport filter applies to the schedule.")
        with gr.Row():
            day = gr.Dropdown(days, value="2024-07-27", label="Day")
            medals_only = gr.Checkbox(label="Medal sessions only")
        gantt_plot = gr.Plot()
        schedule_table = gr.Dataframe(wrap=True)
        gr.Plot(venue_map())

    search_inputs = [query] + filters
    button.click(find_athletes, search_inputs, match)
    query.submit(find_athletes, search_inputs, match)
    match.change(profile_card, match, card)

    schedule_inputs = [day, medals_only, f_sport]
    for control in schedule_inputs:
        control.change(show_schedule, schedule_inputs, [gantt_plot, schedule_table])
    app.load(show_schedule, schedule_inputs, [gantt_plot, schedule_table])

    for event in [app.load] + [f.change for f in filters]:
        event(overview, filters, kpis + [donut_plot, top_plot])
        event(global_analysis, filters, [world_plot, bar_plot, tree_plot])
        event(athlete_charts, filters, [age_plot, gender_plot])
    for f in filters:
        f.change(find_athletes, search_inputs, match)

    with gr.Tab("Prediction"):
        gr.Markdown("Tuned logistic regression, calibrated. Ranking quality before "
                    "calibration: grouped cross-validation PR-AUC 0.288. "
                    "Positive effects raise the estimate.")
        inputs = [gr.Slider(11, 70, value=26, step=1, label="Age"),
                  gr.Dropdown(genders, value=genders[0], label="Gender"),
                  gr.Dropdown(country_choices, value="ALG", label="Country"),
                  gr.Dropdown(disciplines, value="Athletics", label="Discipline")]
        go = gr.Button("Predict")
        result = gr.Textbox(label="Result")
        why = gr.Dataframe(label="Why this estimate")
        go.click(predict, inputs, [result, why])
        with gr.Row():
            for text in ["Helpful", "Not helpful"]:
                gr.Button(text).click(lambda v=text: feedback(v))

if __name__ == "__main__":
    app.launch()
