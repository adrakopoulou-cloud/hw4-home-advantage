import streamlit as st
import pandas as pd
import numpy as np
import altair as alt

st.set_page_config(page_title="Is Home Advantage Real?", layout="wide")
alt.data_transformers.disable_max_rows()

@st.cache_data
def load_data():
    df_2324 = pd.read_csv("PL-season-2324.csv")
    df_2425 = pd.read_csv("PL-season-2425.csv")
    df_2324["Season"] = "2023-24"
    df_2425["Season"] = "2024-25"
    df = pd.concat([df_2324, df_2425], ignore_index=True)

    df["Date"] = pd.to_datetime(df["Date"], format="%d/%m/%y", errors="coerce")
    df = df.sort_values(["Season", "Date"]).reset_index(drop=True)
    df["Matchweek"] = df.groupby("Season").cumcount() + 1
    return df

df = load_data()

# ============================================================
# PASTE YOUR WORKING HW3 DATA-WRANGLING CODE HERE
# Must create: team_season, attack, league_avg, home_adv
# ============================================================

def pick_col(df, candidates):
    for c in candidates:
        if c in df.columns:
            return c
    return None

# Identify columns (your PL CSV format)
col_date = pick_col(df, ["Date", "date", "MatchDate", "match_date"])
col_home = pick_col(df, ["HomeTeam", "home_team", "Home", "TeamH"])
col_away = pick_col(df, ["AwayTeam", "away_team", "Away", "TeamA"])
col_hg   = pick_col(df, ["FTHG", "HomeGoals", "home_goals", "HG"])
col_ag   = pick_col(df, ["FTAG", "AwayGoals", "away_goals", "AG"])

needed = {"home": col_home, "away": col_away, "home_goals": col_hg, "away_goals": col_ag, "date": col_date}
missing = [k for k, v in needed.items() if v is None]
if missing:
    raise ValueError(f"Missing required fields {missing}. Columns are:\n{list(df.columns)}")

# Ensure datetime and matchweek exist
df[col_date] = pd.to_datetime(df[col_date], errors="coerce")

col_mw = pick_col(df, ["Matchweek", "MW", "Week", "Round"])
if col_mw is None:
    df = df.sort_values(["Season", col_date]).reset_index(drop=True)
    df["Matchweek"] = df.groupby("Season").cumcount() + 1
    col_mw = "Matchweek"

home = col_home
away = col_away
hg = col_hg
ag = col_ag

# Basic derived stats
df["HomePoints"] = np.select([df[hg] > df[ag], df[hg] == df[ag], df[hg] < df[ag]], [3, 1, 0], default=np.nan)
df["AwayPoints"] = np.select([df[ag] > df[hg], df[hg] == df[ag], df[ag] < df[hg]], [3, 1, 0], default=np.nan)
df["GoalDiffHome"] = df[hg] - df[ag]  # home perspective

# Long format (home + away rows)
home_long = df[["Season", col_mw, home, hg, ag, "HomePoints", "GoalDiffHome"]].copy()
home_long.rename(columns={home: "Team", hg: "GF", ag: "GA", "HomePoints": "Points", "GoalDiffHome": "GD"}, inplace=True)
home_long["Venue"] = "Home"
home_long["Win"] = (home_long["Points"] == 3).astype(int)

away_long = df[["Season", col_mw, away, ag, hg, "AwayPoints", "GoalDiffHome"]].copy()
away_long.rename(columns={away: "Team", ag: "GF", hg: "GA", "AwayPoints": "Points"}, inplace=True)
away_long["GD"] = away_long["GF"] - away_long["GA"]
away_long["Venue"] = "Away"
away_long["Win"] = (away_long["Points"] == 3).astype(int)

long = pd.concat([home_long, away_long], ignore_index=True)

# Season table (Q1)
team_season = (
    long.groupby(["Season", "Team"], as_index=False)
        .agg(
            Points=("Points", "sum"),
            Wins=("Win", "sum"),
            GD=("GD", "sum"),
            GF=("GF", "sum"),
            GA=("GA", "sum"),
            Matches=("Points", "count")
        )
)

team_season["Position"] = (
    team_season.groupby("Season")["Points"]
              .rank(method="first", ascending=False)
              .astype(int)
)

# Q2 data: rolling goals by team, by venue
WINDOW = 5

attack = long[["Season", "Team", "Venue", col_mw, "GF"]].copy()
attack = attack.sort_values(["Season", "Team", col_mw]).reset_index(drop=True)
attack["TeamMatchweek"] = attack.groupby(["Season", "Team"]).cumcount() + 1

attack["RollingGF"] = (
    attack.groupby(["Season", "Team", "Venue"])["GF"]
          .rolling(WINDOW, min_periods=1)
          .mean()
          .reset_index(level=[0, 1, 2], drop=True)
)

# League average rolling goals (Home vs Away)
league_avg = (
    attack.groupby(["Season", "Venue", "TeamMatchweek"], as_index=False)
          .agg(RollingGF=("RollingGF", "mean"))
)

# Q3 data: home vs away points + GD by team
home_away = (
    long.groupby(["Season", "Team", "Venue"], as_index=False)
        .agg(
            Points=("Points", "sum"),
            Wins=("Win", "sum"),
            GD=("GD", "sum"),
            GF=("GF", "sum"),
            GA=("GA", "sum"),
            Matches=("Points", "count")
        )
)

team_home = home_away[home_away["Venue"] == "Home"].copy()
team_away = home_away[home_away["Venue"] == "Away"].copy()

team_home = team_home.rename(columns={
    "Points": "HomePoints", "Wins": "HomeWins", "GD": "HomeGD",
    "GF": "HomeGF", "GA": "HomeGA", "Matches": "HomeMatches"
}).drop(columns=["Venue"])

team_away = team_away.rename(columns={
    "Points": "AwayPoints", "Wins": "AwayWins", "GD": "AwayGD",
    "GF": "AwayGF", "GA": "AwayGA", "Matches": "AwayMatches"
}).drop(columns=["Venue"])

home_adv = pd.merge(team_home, team_away, on=["Season", "Team"], how="inner")


WINDOW = 5

season_select = alt.selection_point(
    fields=["Season"],
    bind=alt.binding_radio(options=["2023-24", "2024-25"]),
    value="2023-24"
)

team_click = alt.selection_point(fields=["Team"], empty="all")

q1 = (
    alt.Chart(team_season)
    .add_params(season_select, team_click)
    .transform_filter(season_select)
    .mark_circle(size=110)
    .encode(
        y=alt.Y("Team:N", sort="-x", title=None),
        x=alt.X("Points:Q", title="Points"),
        color=alt.condition(team_click, alt.value("crimson"), alt.value("lightgray")),
        tooltip=["Team", "Points", "Wins", "GD", "Position"]
    )
    .properties(width=380, height=600, title="Q1. Team performance by season")
)

q2_dash = (
    alt.Chart(league_avg)
    .add_params(season_select)
    .transform_filter(season_select)
    .mark_line(point=False)
    .encode(
        x=alt.X("TeamMatchweek:Q", title="Match number (1–38)", scale=alt.Scale(domain=[1, 38])),
        y=alt.Y("RollingGF:Q", title=f"League avg rolling goals (window={WINDOW})"),
        color=alt.Color("Venue:N", title="Venue"),
        tooltip=[
            "Season:N", "Venue:N",
            alt.Tooltip("TeamMatchweek:Q", title="Match"),
            alt.Tooltip("RollingGF:Q", title="League avg", format=".2f"),
        ],
    )
    .properties(width=650, height=260, title="Q2. League attacking consistency: Home vs Away")
)

q2_team = (
    alt.Chart(attack)
    .add_params(season_select, team_click)
    .transform_filter(season_select)
    .transform_filter(team_click)
    .mark_line(point=True)
    .encode(
        x=alt.X("TeamMatchweek:Q", title="Match number (1–38)", scale=alt.Scale(domain=[1, 38])),
        y=alt.Y("RollingGF:Q", title=f"Team rolling goals (window={WINDOW})"),
        color=alt.Color("Venue:N", title="Venue"),
        tooltip=[
            "Team:N", "Season:N", "Venue:N",
            alt.Tooltip("TeamMatchweek:Q", title="Match"),
            alt.Tooltip("RollingGF:Q", title="Rolling GF", format=".2f"),
        ],
    )
    .properties(width=650, height=260, title="Q2b. Selected team: rolling goals Home vs Away")
)

q3 = (
    alt.Chart(home_adv)
    .add_params(season_select, team_click)
    .transform_filter(season_select)
    .mark_circle(size=120)
    .encode(
        x=alt.X("HomePoints:Q", title="Home points"),
        y=alt.Y("AwayPoints:Q", title="Away points"),
        color=alt.condition(team_click, alt.value("crimson"), alt.value("steelblue")),
        tooltip=["Team", "HomePoints", "AwayPoints", "HomeGD", "AwayGD"]
    )
    .properties(width=650, height=360, title="Q3. Home vs Away points by team")
)

dashboard = (q1 | (q2_dash & q2_team & q3)).configure_title(fontSize=14)

st.title("Is home advantage real in the Premier League—and who benefits the most?")

st.markdown(
    """
Home advantage is one of the most repeated ideas in soccer: familiar stadiums, supportive crowds,
less travel, and comfort with the pitch are supposed to translate into more goals and more points.

But is it actually visible in the data—and is it the same for every team?

Use the season toggle to compare years. Click a team in **Q1** to see that team’s home vs away attacking trend in **Q2b**
and how their home and away points compare in **Q3**.
"""
)

st.subheader("Key takeaways")

st.info(
    "**Key takeaways (what to look for):**\n"
    "- Do home teams score more than away teams overall?\n"
    "- Which teams deviate most from that league pattern?\n"
    "- Who depends heavily on home points to finish higher in the table?"
)

st.caption("Tip: Use the season toggle and click a team in Q1 to update Q2b and highlight it in Q3.")


st.altair_chart(dashboard, width="stretch")

st.subheader("What we learn from the charts")

st.markdown(
    """
- At the league level (**Q2**), home teams generally score more than away teams, but the size of the gap varies across matchweeks.
- Team-level patterns (**Q2b**) differ: some teams track the league’s home/away gap closely, while others are unusually strong (or weak) away from home.
- The results view (**Q3**) helps spot which teams rely disproportionately on home points versus those that earn points more evenly home and away.
"""
)

st.markdown(
    """
### How to read this
- **Q2** shows the league baseline: do home teams score more than away teams over the season?
- **Q2b** shows the selected team’s attacking trend: do they match the league pattern?
- **Q3** shows results: who relies more heavily on home points vs away points?
"""
)

st.caption("Built with Streamlit + Altair. Data: Premier League match results (two seasons).")
