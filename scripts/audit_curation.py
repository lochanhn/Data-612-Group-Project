"""Count raw measurements and verify the retained hourly model inputs."""
import air_quality_project as aq


def main():
    raw = aq.load_raw_data()
    data = aq.prepare_data(raw)
    columns = [*aq.NUMERIC_FEATURES, "wd"]
    rows = []
    for split, windows in (("train", 26209), ("validation", 4321), ("test", 4249)):
        times = data[f"{split}_times"]
        values = raw.loc[raw["timestamp"].isin(times), columns]
        assert len(values) == len(times) * len(data["stations"])
        assert len(times) - aq.TOTAL_WINDOW + 1 == windows
        assert aq.np.isfinite(data[split]).all()
        rows.append(dict(split=split, station_hours=len(values),
                         complete_rows=int(values.notna().all(axis=1).sum()),
                         missing_numeric=int(values[aq.NUMERIC_FEATURES].isna().sum().sum()),
                         missing_wind=int(values.wd.isna().sum()),
                         measured_pm25=int(values["PM2.5"].notna().sum()),
                         filled_pm25=int(values["PM2.5"].isna().sum())))
    counts = aq.pd.DataFrame(rows).set_index("split")
    counts.loc["total"] = counts.sum()
    assert counts.loc["total"].tolist() == [420768, 382168, 72205, 1822, 412029, 8739]
    counts.to_csv(aq.HERE / "results/eda/curation_counts.csv")
    print(counts.to_string())


if __name__ == "__main__":
    main()
