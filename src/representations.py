
import pandas as pd


def build_representations(csv_path):

    # 1. Load the dataset
    df = pd.read_csv(csv_path, header=1)

    # 2. Separate acoustic features from metadata
    acoustic_features = df.columns.drop(
        ["id", "gender", "class"]
    )

    # 3. Group recordings by participant
    grouped = df.groupby("id")

    # 4. Verify the required dataset structure
    assert len(acoustic_features) == 752
    assert grouped.size().eq(3).all()
    assert grouped["class"].nunique().eq(1).all()

    # 5. Calculate participant-level acoustic mean
    mean_only = grouped[acoustic_features].mean()
    mean_only = mean_only.add_suffix("_mean")

    # 6. Calculate sample standard deviation
    sd_only = grouped[acoustic_features].std(ddof=1)
    sd_only = sd_only.add_suffix("_sd")

    # 7. Combine mean and SD representations
    mean_sd = pd.concat([mean_only, sd_only], axis=1)

    # 8. Keep target labels separate
    y = grouped["class"].first()

    X = {
        "mean_only": mean_only,
        "sd_only": sd_only,
        "mean_sd": mean_sd
    }

    return X, y
