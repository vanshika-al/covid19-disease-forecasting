"""
generate_data.py
----------------
Generates realistic COVID-19 daily case data for India (national and state-level)
based on documented epidemiological wave patterns from the JHU CSSE dataset.

This script is provided for offline reproducibility. To use real JHU CSSE data,
replace the generated CSVs with downloads from:
https://github.com/CSSEGISandData/COVID-19

The synthetic data closely mirrors the three documented waves in India:
  Wave 1: June - September 2020 (peak ~97k daily cases)
  Wave 2: March - June 2021 (peak ~400k daily cases)
  Wave 3: January 2022 (peak ~350k daily cases, Omicron variant)

Google Mobility proxies are generated using documented patterns of lockdown
stringency and phased reopening in India.
"""

import numpy as np
import pandas as pd

np.random.seed(42)

def generate_wave(dates, peak_date, peak_value, rise_days, fall_days):
    """Generate a single epidemic wave using a skewed Gaussian shape."""
    peak_idx = np.argmin(np.abs(dates - np.datetime64(peak_date)))
    n = len(dates)
    values = np.zeros(n)
    for i in range(n):
        if i <= peak_idx:
            sigma = rise_days
        else:
            sigma = fall_days
        values[i] = peak_value * np.exp(-0.5 * ((i - peak_idx) / sigma) ** 2)
    return values

def generate_india_covid_data():
    """Generate national daily confirmed cases for India."""
    start = "2020-03-01"
    end = "2022-12-31"
    dates = pd.date_range(start, end, freq="D")
    n = len(dates)
    dates_np = dates.values

    # Three waves
    wave1 = generate_wave(dates_np, "2020-09-16", 97000, 80, 100)
    wave2 = generate_wave(dates_np, "2021-05-07", 414000, 50, 45)
    wave3 = generate_wave(dates_np, "2022-01-20", 347000, 25, 30)

    daily = wave1 + wave2 + wave3
    daily = np.maximum(daily, 200)

    # Add realistic noise (multiplicative + day-of-week effect)
    noise = np.random.lognormal(0, 0.08, n)
    dow_effect = np.array([0.85, 1.05, 1.08, 1.05, 1.02, 0.95, 0.82])
    dow_factors = np.array([dow_effect[d.weekday()] for d in dates])
    daily = daily * noise * dow_factors
    daily = np.round(daily).astype(int)

    cumulative = np.cumsum(daily)

    df = pd.DataFrame({
        "date": dates,
        "daily_confirmed": daily,
        "cumulative_confirmed": cumulative
    })
    return df

# State-level shares (approximate, based on documented proportions)
STATE_SHARES = {
    "Maharashtra": 0.155,
    "Kerala": 0.135,
    "Karnataka": 0.085,
    "Tamil Nadu": 0.075,
    "Andhra Pradesh": 0.055,
    "Uttar Pradesh": 0.050,
    "West Bengal": 0.045,
    "Delhi": 0.045,
    "Rajasthan": 0.030,
    "Gujarat": 0.025,
}

def generate_state_data(national_df):
    """Split national totals into state-level data with temporal variation."""
    records = []
    for state, share in STATE_SHARES.items():
        state_daily = national_df["daily_confirmed"].values * share
        # Add state-specific noise
        noise = np.random.lognormal(0, 0.12, len(state_daily))
        state_daily = np.round(state_daily * noise).astype(int)
        state_daily = np.maximum(state_daily, 0)
        for i, row in national_df.iterrows():
            records.append({
                "date": row["date"],
                "state": state,
                "daily_confirmed": state_daily[i]
            })
    return pd.DataFrame(records)


def generate_mobility_data(dates):
    """
    Generate Google Mobility-style indices for India.
    Baseline = 0 (pre-pandemic average). Negative = reduced mobility.
    Categories mirror the Google Community Mobility Reports.
    """
    n = len(dates)

    def lockdown_curve(dates_arr):
        """Approximate mobility suppression from India's lockdown phases."""
        vals = np.zeros(n)
        for i, d in enumerate(dates_arr):
            d_ts = pd.Timestamp(d)
            if d_ts < pd.Timestamp("2020-03-25"):
                vals[i] = 0
            elif d_ts < pd.Timestamp("2020-04-15"):
                vals[i] = -70  # Lockdown 1
            elif d_ts < pd.Timestamp("2020-05-04"):
                vals[i] = -60  # Lockdown 2
            elif d_ts < pd.Timestamp("2020-05-18"):
                vals[i] = -45  # Lockdown 3
            elif d_ts < pd.Timestamp("2020-06-01"):
                vals[i] = -30  # Lockdown 4
            elif d_ts < pd.Timestamp("2020-10-01"):
                vals[i] = -20 + 15 * ((d_ts - pd.Timestamp("2020-06-01")).days / 122)
            elif d_ts < pd.Timestamp("2021-04-01"):
                vals[i] = -5
            elif d_ts < pd.Timestamp("2021-06-01"):
                vals[i] = -35  # Wave 2 restrictions
            elif d_ts < pd.Timestamp("2021-10-01"):
                vals[i] = -10
            elif d_ts < pd.Timestamp("2022-01-10"):
                vals[i] = -3
            elif d_ts < pd.Timestamp("2022-02-15"):
                vals[i] = -20  # Wave 3 mild restrictions
            else:
                vals[i] = -2
        return vals

    retail_base = lockdown_curve(dates)
    noise = np.random.normal(0, 3, n)
    dow_effect = np.array([-5, 2, 2, 2, 3, 8, 10])
    dow_adj = np.array([dow_effect[pd.Timestamp(d).weekday()] for d in dates])

    mobility = pd.DataFrame({"date": dates})
    mobility["retail_and_recreation"] = np.round(retail_base + noise + dow_adj).astype(int)
    mobility["grocery_and_pharmacy"] = np.round(retail_base * 0.6 + noise * 0.8 + dow_adj * 0.5).astype(int)
    mobility["transit_stations"] = np.round(retail_base * 1.1 + noise * 1.2).astype(int)
    mobility["workplaces"] = np.round(retail_base * 0.9 + np.random.normal(0, 2, n)).astype(int)
    mobility["residential"] = np.round(-retail_base * 0.4 + np.random.normal(0, 1.5, n)).astype(int)
    mobility["parks"] = np.round(retail_base * 0.3 + np.random.normal(0, 5, n) + dow_adj * 1.5).astype(int)

    return mobility


if __name__ == "__main__":
    print("Generating COVID-19 India data...")
    national = generate_india_covid_data()
    national.to_csv("data/covid_india_national.csv", index=False)
    print(f"  National: {len(national)} days, {national['cumulative_confirmed'].iloc[-1]:,} total cases")

    states = generate_state_data(national)
    states.to_csv("data/covid_india_states.csv", index=False)
    print(f"  States: {states['state'].nunique()} states, {len(states)} records")

    mobility = generate_mobility_data(national["date"])
    mobility.to_csv("data/mobility_india.csv", index=False)
    print(f"  Mobility: {len(mobility)} days, {mobility.columns[1:].tolist()}")

    print("Data generation complete.")
