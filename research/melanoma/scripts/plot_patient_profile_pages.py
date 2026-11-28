"""Plot one signed stacked bar per patient using the saved risk profiles."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot_profiles(folder):
    figures = folder / "fig" / "individual_patient_pages"
    figures.mkdir(parents=True, exist_ok=True)
    with np.load(folder / "patient_risk_profiles.npz", allow_pickle=False) as profiles:
        patients = profiles["patient_ids"]
        states = profiles["state_ids"]
        contributions = profiles["contribution"]
    saved = pd.read_json(folder / "patient_predictions.json", orient="table")
    assert saved.index.is_unique and np.array_equal(saved.index, patients)
    assert contributions.shape == (len(patients), len(states)) and np.isfinite(contributions).all()
    np.testing.assert_allclose(contributions.sum(axis=1), saved.risk_full_reference, atol=1e-9, rtol=0)

    positive = np.maximum(contributions, 0).sum(axis=1)
    negative = np.minimum(contributions, 0).sum(axis=1)
    limits = (1.05 * negative.min(), 1.05 * positive.max())
    order = np.lexsort((patients, saved.risk_full_reference.to_numpy(), saved.document_subtype.to_numpy()))
    page_size = 30
    palette = (*plt.get_cmap("tab20").colors, *plt.get_cmap("Dark2").colors)
    index = []
    for first in range(0, len(order), page_size):
        selected = order[first:first + page_size]
        page = first // page_size + 1
        rows = np.arange(len(selected))
        left_positive = np.zeros(len(selected))
        left_negative = np.zeros(len(selected))
        fig, ax = plt.subplots(figsize=(16, 10), layout="constrained")
        for number, vals in enumerate(contributions[selected].T):
            ax.barh(rows, vals, left=np.where(vals >= 0, left_positive, left_negative), height=.78,
                    color=palette[number % len(palette)], label=f"S{number + 1:02}")
            left_positive += np.maximum(vals, 0)
            left_negative += np.minimum(vals, 0)
        np.testing.assert_allclose(left_positive, positive[selected], atol=1e-12, rtol=0)
        np.testing.assert_allclose(left_negative, negative[selected], atol=1e-12, rtol=0)
        ax.axvline(0, color="#333333", lw=.8)
        ax.set_yticks(rows, [f"{patient}  {saved.loc[patient, 'document_subtype']}" for patient in patients[selected]], fontsize=8)
        ax.invert_yaxis()
        ax.set(xlim=limits, xlabel="Contribution to the Cox linear predictor", title=f"Individual risk profiles   |   Page {page}")
        ax.legend(ncols=min(11, len(states)), loc="upper center", bbox_to_anchor=(.5, -.06), fontsize=8)
        name = f"patient_profiles_{page:02}.png"
        fig.savefig(figures / name, dpi=145)
        plt.close(fig)
        index.extend({"sample_id": patients[i], "subtype": saved.iloc[i].document_subtype, "figure": name} for i in selected)
    table = pd.DataFrame(index)
    assert table.sample_id.is_unique and set(table.sample_id) == set(patients)
    table.to_csv(figures / "patient_figure_index.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame({"plot_code": [f"S{i + 1:02}" for i in range(len(states))], "state_id": states}).to_csv(
        figures / "state_codes.csv", index=False, encoding="utf-8-sig")
    print(f"{len(table)} patients plotted on {table.figure.nunique()} pages in {figures}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    plot_profiles(parser.parse_args().folder)
