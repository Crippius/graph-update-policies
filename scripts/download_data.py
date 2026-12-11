"""Fetch the PeakWeather files needed for hourly wind, before any job runs."""

import os

from peakweather import PeakWeatherDataset

root = os.path.join(os.environ.get("DATA_DIR", "data"), "v020")
ds = PeakWeatherDataset(root=root, freq="h", station_type="meteo_station", compute_uv=True)
print(f"{ds.num_stations} stations, {ds.num_time_steps} hourly steps in {root}")
