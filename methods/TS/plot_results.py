import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

if not __package__:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from witness_data import baseline_output_dir

DATASETS = ["iperf", "tcpdump", "warning", "fusion_iperf_tcpdump", "fusion_all"]
TASKS = ["fault_diagnosis", "fault_classification", "fault_localization"]
TASK_DISPLAY = {
    "fault_diagnosis": "Diagnosis",
    "fault_classification": "Classification",
    "fault_localization": "Localization",
}
METRICS = ["precision", "recall", "f1"]
METRIC_DISPLAY = {
    "precision": "Precision",
    "recall": "Recall",
    "f1": "F1",
}
CSV_DIR = baseline_output_dir("TS") / "csv"
PNG_DIR = CSV_DIR.with_name("png")
FONT_SIZE = 9
FONT_TICK = FONT_SIZE
FONT_YTICK = FONT_SIZE
FONT_ANNOTATION = FONT_SIZE
FONT_COLORBAR = FONT_SIZE
FONT_AXIS_LABEL = FONT_SIZE
FONT_LEGEND = FONT_SIZE
MODEL_DISPLAY = {
    "Convolutional Neural Network": "CNN",
    "CNN": "CNN",
    "Gated Recurrent Unit": "GRU",
    "GRU": "GRU",
    "Long Short-Term Memory": "LSTM",
    "LSTM": "LSTM",
}


def ensure(condition, message):
    if not condition:
        raise ValueError(message)


def ensure_output_dirs():
    CSV_DIR.mkdir(parents=True, exist_ok=True)
    PNG_DIR.mkdir(parents=True, exist_ok=True)


def available_datasets(df):
    present = set(df["Dataset"].unique())
    return [dataset for dataset in DATASETS if dataset in present]


def parse_results_file(filepath):
    records = []
    current_dataset = None
    current_task = None

    with open(filepath, "r", encoding="utf-8") as f:
        lines = [line.strip() for line in f if line.strip()]

    i = 0
    while i < len(lines):
        line = lines[i]

        if line.startswith("#"):
            tag = line[1:].strip()
            if tag in DATASETS:
                current_dataset = tag
                current_task = None
            elif tag in TASKS:
                ensure(
                    current_dataset is not None,
                    f"{filepath}: task section '{tag}' appears before dataset section.",
                )
                current_task = tag
            else:
                raise ValueError(f"{filepath}: unknown section header '# {tag}'.")
            i += 1
            continue

        if line == "label,precision,recall,f1":
            ensure(
                current_dataset is not None and current_task is not None,
                f"{filepath}: CSV header appears before dataset/task headers.",
            )
            i += 1
            row_count = 0
            while i < len(lines) and not lines[i].startswith("#"):
                parts = lines[i].split(",")
                ensure(
                    len(parts) == 4,
                    f"{filepath}: malformed data row '{lines[i]}'. Expected 4 columns.",
                )
                records.append(
                    {
                        "Dataset": current_dataset,
                        "Task": current_task,
                        "Label": parts[0],
                        "precision": float(parts[1]),
                        "recall": float(parts[2]),
                        "f1": float(parts[3]),
                    }
                )
                row_count += 1
                i += 1
            ensure(
                row_count > 0,
                f"{filepath}: section dataset={current_dataset}, task={current_task} has no rows.",
            )
            continue

        raise ValueError(f"{filepath}: unexpected content line '{line}'.")

    return pd.DataFrame(records)


def load_all_results():
    ensure_output_dirs()
    csv_files = sorted(CSV_DIR.glob("*_results.csv"))
    ensure(csv_files, f"No *_results.csv files found in {CSV_DIR}.")

    frames = []
    for csv_file in csv_files:
        model_name = csv_file.stem.replace("_results", "").replace("_", " ")
        df = parse_results_file(csv_file)
        ensure(not df.empty, f"{csv_file}: no rows parsed.")
        df["Model"] = model_name
        frames.append(df)

    df_all = pd.concat(frames, ignore_index=True)
    duplicates = df_all.duplicated(subset=["Model", "Dataset", "Task", "Label"], keep=False)
    ensure(
        not duplicates.any(),
        "Duplicate rows found for the same Model/Dataset/Task/Label in results CSVs.",
    )
    return df_all


def require_pivot(df, index, columns, values, expected_index, expected_columns, context):
    pivot = df.pivot(index=index, columns=columns, values=values)
    ensure(expected_index, f"{context}: no expected rows.")
    ensure(expected_columns, f"{context}: no expected columns.")
    pivot = pivot.reindex(index=expected_index, columns=expected_columns)
    return pivot


def save_summary_tables(df_all):
    ensure_output_dirs()
    df_all.to_csv(CSV_DIR / "baseline_results_long.csv", index=False, encoding="utf-8")

    overall_df = df_all[df_all["Label"] == "overall"].copy()
    overall_df["TaskDisplay"] = overall_df["Task"].map(TASK_DISPLAY)
    overall_df = overall_df[
        ["Model", "Dataset", "Task", "TaskDisplay", "precision", "recall", "f1"]
    ].sort_values(["Task", "Dataset", "Model"])
    overall_df.to_csv(CSV_DIR / "baseline_overall_summary.csv", index=False, encoding="utf-8")
    print_latex_summary_rows(overall_df)


def print_latex_summary_rows(overall_df):
    ensure(not overall_df.empty, "No overall rows found for LaTeX summary output.")

    model_order = sorted(overall_df["Model"].unique())
    datasets = available_datasets(overall_df)
    print("LaTeX summary rows:")
    for model_name in model_order:
        parts = [MODEL_DISPLAY.get(model_name, model_name)]
        model_df = overall_df[overall_df["Model"] == model_name]
        for dataset in datasets:
            dataset_df = model_df[model_df["Dataset"] == dataset]
            scores = []
            for task in TASKS:
                task_df = dataset_df[dataset_df["Task"] == task]
                scores.append(f"{task_df.iloc[0]['f1']:.2f}" if len(task_df) == 1 else "--")
            if any(score != "--" for score in scores):
                parts.append(" / ".join(scores))
        print("  & ".join(parts) + " \\\\")


def annotate_heatmap(ax, data, fmt="{:.2f}"):
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            if np.isnan(data[i, j]):
                continue
            ax.text(
                j,
                i,
                fmt.format(data[i, j]),
                ha="center",
                va="center",
                fontsize=FONT_ANNOTATION,
                color="black",
            )


def draw_overall_heatmaps(df_all):
    overall_df = df_all[df_all["Label"] == "overall"].copy()
    ensure(not overall_df.empty, "No overall rows found for plotting.")

    model_order = sorted(overall_df["Model"].unique())
    datasets = available_datasets(overall_df)
    ensure(datasets, "No datasets available for overall heatmap plotting.")

    fig, axes = plt.subplots(
        nrows=len(TASKS),
        ncols=len(METRICS),
        figsize=(12, 9),
        constrained_layout=True,
    )

    for row_idx, task in enumerate(TASKS):
        task_df = overall_df[overall_df["Task"] == task]
        for col_idx, metric in enumerate(METRICS):
            ax = axes[row_idx, col_idx]
            pivot = require_pivot(
                task_df,
                index="Model",
                columns="Dataset",
                values=metric,
                expected_index=model_order,
                expected_columns=datasets,
                context=f"overall heatmap task={task} metric={metric}",
            )
            data = pivot.to_numpy(dtype=float)
            im = ax.imshow(data, cmap="YlGnBu", vmin=0.0, vmax=1.0, aspect="auto")

            ax.set_xticks(np.arange(len(datasets)))
            ax.set_xticklabels(datasets, fontsize=FONT_TICK)
            ax.set_yticks(np.arange(len(model_order)))
            ax.set_yticklabels(model_order, fontsize=FONT_YTICK)
            annotate_heatmap(ax, data)

            cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            cbar.ax.tick_params(labelsize=FONT_COLORBAR)
    fig.savefig(
        PNG_DIR / "baseline_overall_heatmaps.png",
        dpi=300,
        bbox_inches="tight",
        facecolor="white",
    )
    plt.close(fig)


def draw_task_grouped_bars(df_all):
    overall_df = df_all[df_all["Label"] == "overall"].copy()
    ensure(not overall_df.empty, "No overall rows found for grouped-bar plotting.")

    model_order = sorted(overall_df["Model"].unique())
    datasets = available_datasets(overall_df)
    ensure(datasets, "No datasets available for grouped-bar plotting.")
    colors = plt.get_cmap("tab10")(np.linspace(0, 1, len(model_order)))

    fig, axes = plt.subplots(
        nrows=len(TASKS),
        ncols=len(METRICS),
        figsize=(14, 9),
        constrained_layout=True,
    )

    for row_idx, task in enumerate(TASKS):
        task_df = overall_df[overall_df["Task"] == task]
        for col_idx, metric in enumerate(METRICS):
            ax = axes[row_idx, col_idx]
            pivot = require_pivot(
                task_df,
                index="Model",
                columns="Dataset",
                values=metric,
                expected_index=model_order,
                expected_columns=datasets,
                context=f"grouped bars task={task} metric={metric}",
            )
            x = np.arange(len(datasets))
            width = 0.14
            offsets = (np.arange(len(model_order)) - (len(model_order) - 1) / 2) * width

            for model_idx, model_name in enumerate(model_order):
                values = pivot.loc[model_name, datasets].to_numpy(dtype=float)

                ax.bar(
                    x + offsets[model_idx],
                    values,
                    width=width,
                    color=colors[model_idx],
                    label=model_name,
                )

            ax.set_xticks(x)
            ax.set_xticklabels(datasets, fontsize=FONT_TICK)
            ax.set_ylim(0.0, 1.0)
            ax.tick_params(axis="y", labelsize=FONT_YTICK)
            ax.grid(axis="y", linestyle="--", alpha=0.3)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.03),
        ncol=min(5, len(model_order)),
        frameon=False,
        fontsize=FONT_LEGEND,
    )
    fig.savefig(
        PNG_DIR / "baseline_overall_grouped_bars.png",
        dpi=300,
        bbox_inches="tight",
        facecolor="white",
        pad_inches=0.3,
    )
    plt.close(fig)


def draw_task_grouped_bars_f1(df_all):
    overall_df = df_all[df_all["Label"] == "overall"].copy()
    ensure(not overall_df.empty, "No overall rows found for F1 grouped-bar plotting.")

    model_order = sorted(overall_df["Model"].unique())
    available_tasks = [task for task in TASKS if task in overall_df["Task"].unique()]
    ensure(available_tasks, "No overall task rows found for F1 grouped-bar plotting.")
    colors = plt.get_cmap("tab10")(np.linspace(0, 1, len(model_order)))

    fig, axes = plt.subplots(
        nrows=1,
        ncols=len(available_tasks),
        figsize=(5 * len(available_tasks), 4.8),
        constrained_layout=True,
        sharey=True,
    )
    if len(available_tasks) == 1:
        axes = [axes]

    for col_idx, task in enumerate(available_tasks):
        ax = axes[col_idx]
        task_df = overall_df[overall_df["Task"] == task]
        task_datasets = available_datasets(task_df)
        ensure(task_datasets, f"F1 grouped-bar plotting: task '{task}' has no datasets.")
        pivot = require_pivot(
            task_df,
            index="Model",
            columns="Dataset",
            values="f1",
            expected_index=model_order,
            expected_columns=task_datasets,
            context=f"grouped bars task={task} metric=f1",
        )
        x = np.arange(len(task_datasets))
        width = 0.14
        offsets = (np.arange(len(model_order)) - (len(model_order) - 1) / 2) * width

        for model_idx, model_name in enumerate(model_order):
            values = pivot.loc[model_name, task_datasets].to_numpy(dtype=float)
            ax.bar(
                x + offsets[model_idx],
                values,
                width=width,
                color=colors[model_idx],
                label=model_name,
            )

        ax.set_xticks(x)
        ax.set_xticklabels(task_datasets, fontsize=FONT_TICK)
        ax.set_ylim(0.35, 1.0)
        ax.tick_params(axis="y", labelsize=FONT_YTICK)
        ax.grid(True, linestyle="--", alpha=0.3)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        if col_idx == 0:
            ax.set_ylabel("F1", fontsize=FONT_AXIS_LABEL)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.08),
        ncol=min(5, len(model_order)),
        frameon=False,
        fontsize=FONT_LEGEND,
    )
    fig.savefig(
        PNG_DIR / "baseline_overall_grouped_bars_f1.png",
        dpi=300,
        bbox_inches="tight",
        facecolor="white",
        pad_inches=0.3,
    )
    plt.close(fig)


def draw_classification_heatmaps(df_all):
    class_df = df_all[
        (df_all["Task"] == "fault_classification") & (df_all["Label"] != "overall")
    ].copy()
    ensure(not class_df.empty, "No fault_classification per-label rows found for plotting.")

    model_order = sorted(class_df["Model"].unique())
    expected_labels = sorted(class_df["Label"].unique())

    for dataset in DATASETS:
        dataset_df = class_df[class_df["Dataset"] == dataset]
        if dataset_df.empty:
            continue
        fig, axes = plt.subplots(
            nrows=len(METRICS),
            ncols=1,
            figsize=(max(10, len(expected_labels) * 0.9), 8),
            constrained_layout=True,
        )

        for idx, metric in enumerate(METRICS):
            ax = axes[idx]
            pivot = require_pivot(
                dataset_df,
                index="Model",
                columns="Label",
                values=metric,
                expected_index=model_order,
                expected_columns=expected_labels,
                context=f"classification heatmap dataset={dataset} metric={metric}",
            )
            data = pivot.to_numpy(dtype=float)
            im = ax.imshow(data, cmap="YlOrRd", vmin=0.0, vmax=1.0, aspect="auto")

            ax.set_xticks(np.arange(len(expected_labels)))
            ax.set_xticklabels(expected_labels, rotation=30, ha="right", fontsize=FONT_TICK)
            ax.set_yticks(np.arange(len(model_order)))
            ax.set_yticklabels(model_order, fontsize=FONT_YTICK)
            annotate_heatmap(ax, data)

            cbar = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
            cbar.ax.tick_params(labelsize=FONT_COLORBAR)
        fig.savefig(
            PNG_DIR / f"{dataset}_classification_heatmaps.png",
            dpi=300,
            bbox_inches="tight",
            facecolor="white",
        )
        plt.close(fig)


def main():
    global CSV_DIR, PNG_DIR
    parser = argparse.ArgumentParser(description="Plot the time-series baseline CSV results.")
    parser.add_argument("--csv-dir", type=Path, default=CSV_DIR)
    parser.add_argument("--png-dir", type=Path)
    args = parser.parse_args()
    CSV_DIR = args.csv_dir.resolve()
    PNG_DIR = args.png_dir or CSV_DIR.with_name("png")
    ensure_output_dirs()
    df_all = load_all_results()

    save_summary_tables(df_all)
    draw_overall_heatmaps(df_all)
    draw_task_grouped_bars(df_all)
    draw_task_grouped_bars_f1(df_all)
    draw_classification_heatmaps(df_all)
    print("LSTM charts generated.")


if __name__ == "__main__":
    main()
