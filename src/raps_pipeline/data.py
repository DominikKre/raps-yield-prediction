"""Build sample-to-weather mappings from the annual RAPS datasets."""

import argparse
import json
import logging
import pickle
from pathlib import Path

import numpy as np
import pandas as pd


WEATHER_FEATURES = (
    "temp_mean", "temp_min", "temp_max", "GDD",
    "pressure_mean", "pressure_min", "pressure_max",
    "humidity_mean", "humidity_min", "humidity_max",
    "wind_speed_mean", "wind_speed_min", "wind_speed_max",
    "clouds_all_mean", "clouds_all_min", "clouds_all_max",
    "rain_1h_sum", "rain_3h_sum", "snow_1h_sum", "snow_3h_sum",
    "Water_all", "Water_3h", "Water_1h",
)

LOGGER = logging.getLogger(__name__)


def load_annual_data(path):
    """Load a trusted, locally supplied annual pickle."""
    with path.open("rb") as stream:
        data = pickle.load(stream)
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a mapping of site to DataFrame")
    return data


def weather_sequence(frame, year, site):
    """Validate and order one calendar year's 365 daily observations."""
    if not isinstance(frame, pd.DataFrame):
        raise ValueError(f"{year}-{site}: weather data is not a DataFrame")
    required = {"Date", *WEATHER_FEATURES}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"{year}-{site}: missing weather columns: {sorted(missing)}")
    if "YearSite" in frame:
        labels = frame["YearSite"]
        site_labels = labels.astype(str).str.rsplit("-", n=1).str[-1]
        if labels.isna().any() or not (site_labels == site).all():
            raise ValueError(f"{year}-{site}: weather site labels do not match the site key")
    dates = pd.to_datetime(frame["Date"], errors="raise")
    if dates.isna().any() or dates.duplicated().any():
        raise ValueError(f"{year}-{site}: missing or duplicate weather dates")
    if not (dates.dt.year == year).all():
        raise ValueError(f"{year}-{site}: weather dates do not match the file year")
    daily = frame.assign(Date=dates).set_index("Date").sort_index()
    expected = pd.date_range(f"{year}-01-01", f"{year}-12-31", freq="D")
    if not daily.index.equals(expected):
        raise ValueError(f"{year}-{site}: weather must cover every day of the year")
    daily = daily.loc[~((daily.index.month == 2) & (daily.index.day == 29))]
    values = daily.loc[:, WEATHER_FEATURES].apply(pd.to_numeric, errors="raise")
    result = values.to_numpy(dtype=np.float32)
    if result.shape != (365, len(WEATHER_FEATURES)) or not np.isfinite(result).all():
        raise ValueError(f"{year}-{site}: weather contains missing or non-finite values")
    return result


def prepare_dataset(dataset_dir, output_dir):
    """Create one weather tensor per site-year and a separate sample mapping."""
    dataset_dir, output_dir = Path(dataset_dir), Path(output_dir)
    phenotype_files = sorted(dataset_dir.glob("phenotype [0-9][0-9][0-9][0-9].pkl"))
    if not phenotype_files:
        raise FileNotFoundError(f"No annual phenotype files found in {dataset_dir}")

    sequences, group_names, frames = [], [], []
    skipped_sites, missing_yield = [], 0
    for phenotype_file in phenotype_files:
        year = int(phenotype_file.stem.split()[-1])
        weather_file = dataset_dir / f"environmental {year}.pkl"
        if not weather_file.is_file():
            raise FileNotFoundError(f"Missing matching weather file: {weather_file}")
        phenotypes = load_annual_data(phenotype_file)
        weather = load_annual_data(weather_file)
        for site in sorted(phenotypes):
            phenotype = phenotypes[site]
            if not isinstance(phenotype, pd.DataFrame) or "yld_ha" not in phenotype:
                raise ValueError(f"{year}-{site}: missing phenotype DataFrame or yld_ha")
            targets = pd.to_numeric(phenotype["yld_ha"], errors="raise")
            finite = np.isfinite(targets.to_numpy(dtype=float))
            missing_yield += int((~finite).sum())
            if not finite.any():
                LOGGER.warning("No finite yield values for %s-%s", year, site)
                continue
            if site not in weather or weather[site].empty:
                skipped_sites.append(f"{year}-{site}")
                LOGGER.warning("No weather for %s-%s; skipping site", year, site)
                continue
            sequence = weather_sequence(weather[site], year, site)
            group_index = len(group_names)
            group_names.append(f"{year}-{site}")
            sequences.append(sequence)
            frames.append(pd.DataFrame({
                "group_index": group_index,
                "yield": targets.to_numpy(dtype=float)[finite],
            }))
    if not frames:
        raise ValueError("No samples with finite yield and matching weather were found")
    output_dir.mkdir(parents=True, exist_ok=True)
    samples = pd.concat(frames, ignore_index=True)
    np.savez_compressed(
        output_dir / "dataset.npz",
        weather=np.stack(sequences),
        groups=np.asarray(group_names, dtype=str),
        group_index=samples["group_index"].to_numpy(dtype=np.int32),
        yield_values=samples["yield"].to_numpy(dtype=np.float64),
        features=np.asarray(WEATHER_FEATURES, dtype=str),
    )
    report = {
        "samples": len(samples),
        "site_years": len(group_names),
        "weather_shape": [len(group_names), 365, len(WEATHER_FEATURES)],
        "missing_or_nonfinite_yield": missing_yield,
        "sites_without_weather": skipped_sites,
        "weather_window": "full calendar year, excluding February 29",
        "purpose": "retrospective comparison, not an in-season forecast",
    }
    with (output_dir / "data_report.json").open("w") as stream:
        json.dump(report, stream, indent=2)
    LOGGER.info("Prepared %s samples across %s site-years", len(samples), len(group_names))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    prepare_dataset(args.dataset_dir, args.output_dir)


if __name__ == "__main__":
    main()
