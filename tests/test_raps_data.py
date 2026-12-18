import json
import pickle
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.raps_pipeline.data import WEATHER_FEATURES, prepare_dataset, weather_sequence


def weather(year):
    dates = pd.date_range(f"{year}-01-01", f"{year}-12-31")
    result = pd.DataFrame({"Date": dates})
    for index, name in enumerate(WEATHER_FEATURES):
        result[name] = index + np.arange(len(dates))
    return result


class PrepareDataTests(unittest.TestCase):
    def test_leap_year_and_sample_mapping(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name, value in {
                "phenotype 2020.pkl": {
                    "AAA": pd.DataFrame({"yld_ha": [1.0, np.nan, 2.0]}),
                    "MISSING": pd.DataFrame({"yld_ha": [3.0]}),
                },
                "environmental 2020.pkl": {"AAA": weather(2020)},
            }.items():
                with (root / name).open("wb") as stream:
                    pickle.dump(value, stream)
            result = prepare_dataset(root, root / "output")
            with np.load(root / "output" / "dataset.npz", allow_pickle=False) as dataset:
                self.assertEqual(dataset["weather"].shape, (1, 365, 23))
                np.testing.assert_array_equal(dataset["yield_values"], [1, 2])
                np.testing.assert_array_equal(dataset["group_index"], [0, 0])
                self.assertEqual(dataset["weather"][0, 59, 0], 60)
            self.assertEqual(result["sites_without_weather"], ["2020-MISSING"])
            self.assertEqual(result["missing_or_nonfinite_yield"], 1)
            self.assertEqual(json.loads((root / "output" / "data_report.json").read_text()), result)

    def test_incomplete_or_duplicate_weather_fails(self):
        frame = weather(2021)
        with self.assertRaisesRegex(ValueError, "every day"):
            weather_sequence(frame.iloc[:-1], 2021, "AAA")
        with self.assertRaisesRegex(ValueError, "duplicate"):
            weather_sequence(pd.concat([frame, frame.iloc[:1]]), 2021, "AAA")

    def test_weather_must_match_site_but_may_have_different_season_labels(self):
        frame = weather(2021)
        frame["YearSite"] = "2022-AAA"
        self.assertEqual(weather_sequence(frame, 2021, "AAA").shape, (365, 23))
        frame.loc[0, "YearSite"] = "2021-BBB"
        with self.assertRaisesRegex(ValueError, "site labels"):
            weather_sequence(frame, 2021, "AAA")


if __name__ == "__main__":
    unittest.main()
