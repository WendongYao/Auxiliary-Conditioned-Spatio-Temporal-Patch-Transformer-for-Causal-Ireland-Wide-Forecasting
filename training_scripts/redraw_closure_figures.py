from __future__ import annotations

import json
from pathlib import Path
import sys
from textwrap import fill

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LightSource
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from baseline_TASE.data import load_causal_dataset


FIG_DIR = PROJECT_ROOT / "results" / "closure_package"


def _load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _resize_float_map(arr: np.ndarray, out_size: int = 512, resample: int = Image.Resampling.BICUBIC) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float32)
    arr_min = float(np.nanmin(arr))
    arr_max = float(np.nanmax(arr))
    if not np.isfinite(arr_min) or not np.isfinite(arr_max) or abs(arr_max - arr_min) < 1e-8:
        return np.full((out_size, out_size), arr_min, dtype=np.float32)
    scaled = np.clip((arr - arr_min) / (arr_max - arr_min), 0.0, 1.0)
    img = Image.fromarray(np.round(scaled * 65535.0).astype(np.uint16), mode="I;16")
    img = img.resize((out_size, out_size), resample=resample)
    resized = np.asarray(img).astype(np.float32) / 65535.0
    return resized * (arr_max - arr_min) + arr_min


def _resize_mask(mask: np.ndarray, out_size: int = 512) -> np.ndarray:
    mask = np.asarray(mask, dtype=np.float32)
    img = Image.fromarray(np.round(np.clip(mask, 0.0, 1.0) * 255.0).astype(np.uint8), mode="L")
    img = img.resize((out_size, out_size), resample=Image.Resampling.NEAREST)
    return (np.asarray(img).astype(np.float32) / 255.0)


def redraw_protocol_setting_figure() -> None:
    fig, ax = plt.subplots(figsize=(16.0, 8.4), dpi=180)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    fig.text(
        0.05,
        0.94,
        "Harmonized Ireland-wide causal forecasting protocol",
        ha="left",
        va="top",
        fontsize=20,
        weight="bold",
    )
    subtitle = (
        "Mainline claim: the strongest single-model gain comes from the protocol + multi-tile training, "
        "not from late-stage backbone churn."
    )
    fig.text(
        0.05,
        0.875,
        fill(subtitle, width=95),
        ha="left",
        va="top",
        fontsize=14,
    )

    def add_box(x: float, y: float, w: float, h: float, text: str, facecolor: str, fontsize: int = 15, weight: str = "bold"):
        patch = FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.012,rounding_size=0.012",
            linewidth=1.8,
            edgecolor="#4a4a4a",
            facecolor=facecolor,
        )
        ax.add_patch(patch)
        ax.text(
            x + w / 2.0,
            y + h / 2.0,
            text,
            ha="center",
            va="center",
            fontsize=fontsize,
            weight=weight,
            linespacing=1.05,
        )
        return patch

    def arrow(x1: float, y1: float, x2: float, y2: float):
        arr = FancyArrowPatch(
            (x1, y1),
            (x2, y2),
            arrowstyle="-|>",
            mutation_scale=18,
            linewidth=1.7,
            color="#555555",
            shrinkA=10,
            shrinkB=10,
        )
        ax.add_patch(arr)

    top_y = 0.60
    top_h = 0.22
    bottom_y = 0.13
    bottom_h = 0.16

    top_widths = [0.22, 0.22, 0.24, 0.11]
    top_gap = 0.04
    total_top_width = sum(top_widths) + top_gap * (len(top_widths) - 1)
    global_shift = -0.025
    top_start_x = (1.0 - total_top_width) / 2.0 + global_shift
    top_xs = []
    cursor = top_start_x
    for width in top_widths:
        top_xs.append(cursor)
        cursor += width + top_gap

    top_boxes = [
        (top_xs[0], top_y, top_widths[0], top_h, "Ireland-wide\nEGMS Ortho U\nmultiple tiles", "#cfe0ef", 15),
        (top_xs[1], top_y, top_widths[1], top_h, "Chronological split\ntrain / val / test", "#dfeadf", 16),
        (top_xs[2], top_y, top_widths[2], top_h, "Train-only normalization\nand causal descriptors", "#fff0bf", 15),
        (top_xs[3], top_y, top_widths[3], top_h, "Shared\nAPT", "#f4d7dc", 16),
    ]
    bottom_boxes = [
        (0.10 + global_shift, bottom_y, 0.18, bottom_h, "No cross-boundary\nforecast windows"),
        (0.36 + global_shift, bottom_y, 0.19, bottom_h, "time_mask +\ntile embedding"),
        (0.63 + global_shift, bottom_y, 0.21, bottom_h, "Target tile kept fixed:\nE32N34 val/test"),
    ]

    top_patches = [add_box(x, y, w, h, text, color, fontsize=fs) for x, y, w, h, text, color, fs in top_boxes]
    bottom_patches = [add_box(x, y, w, h, text, "#f4f4f4", fontsize=14, weight="normal") for x, y, w, h, text in bottom_boxes]

    for left, right in zip(top_patches[:-1], top_patches[1:]):
        arrow(left.get_x() + left.get_width(), left.get_y() + left.get_height() / 2.0, right.get_x(), right.get_y() + right.get_height() / 2.0)

    arrow(
        top_patches[0].get_x() + top_patches[0].get_width() * 0.68,
        top_patches[0].get_y(),
        bottom_patches[0].get_x() + bottom_patches[0].get_width() / 2.0,
        bottom_patches[0].get_y() + bottom_patches[0].get_height(),
    )
    arrow(
        top_patches[1].get_x() + top_patches[1].get_width() * 0.48,
        top_patches[1].get_y(),
        bottom_patches[1].get_x() + bottom_patches[1].get_width() / 2.0,
        bottom_patches[1].get_y() + bottom_patches[1].get_height(),
    )
    arrow(
        top_patches[2].get_x() + top_patches[2].get_width() * 0.54,
        top_patches[2].get_y(),
        bottom_patches[2].get_x() + bottom_patches[2].get_width() / 2.0,
        bottom_patches[2].get_y() + bottom_patches[2].get_height(),
    )

    fig.savefig(FIG_DIR / "protocol_setting_ireland_harmonized.png", bbox_inches="tight")
    plt.close(fig)


def redraw_protocol_setting_revised_figure() -> None:
    fig, ax = plt.subplots(figsize=(16.2, 8.8), dpi=180)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    fig.text(
        0.05,
        0.945,
        "Harmonized Ireland-wide causal forecasting protocol",
        ha="left",
        va="top",
        fontsize=20,
        weight="bold",
    )
    subtitle = "Main benchmark claim: protocol + multi-tile training drive the main single-model gain."
    fig.text(
        0.05,
        0.892,
        fill(subtitle, width=88),
        ha="left",
        va="top",
        fontsize=13.5,
        color="#333333",
    )

    def add_box(
        x: float,
        y: float,
        w: float,
        h: float,
        title: str,
        body: str | None,
        facecolor: str,
        title_fs: int = 15,
        body_fs: int = 11,
        body_color: str = "#505050",
    ):
        patch = FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.012,rounding_size=0.012",
            linewidth=1.8,
            edgecolor="#4a4a4a",
            facecolor=facecolor,
        )
        ax.add_patch(patch)
        title_y = y + h * (0.60 if body else 0.50)
        ax.text(
            x + w / 2.0,
            title_y,
            title,
            ha="center",
            va="center",
            fontsize=title_fs,
            weight="bold",
            linespacing=1.05,
        )
        if body:
            ax.text(
                x + w / 2.0,
                y + h * 0.30,
                body,
                ha="center",
                va="center",
                fontsize=body_fs,
                color=body_color,
                linespacing=1.15,
            )
        return patch

    def arrow(
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        color: str = "#606060",
        scale: int = 18,
        shrink_a: float = 12,
        shrink_b: float = 12,
    ):
        arr = FancyArrowPatch(
            (x1, y1),
            (x2, y2),
            arrowstyle="-|>",
            mutation_scale=scale,
            linewidth=1.6,
            color=color,
            shrinkA=shrink_a,
            shrinkB=shrink_b,
            zorder=8,
        )
        ax.add_patch(arr)

    top_y = 0.57
    top_h = 0.22
    bottom_y = 0.16
    bottom_h = 0.16

    top_widths = [0.22, 0.20, 0.24, 0.18]
    top_gap = 0.04
    total_top_width = sum(top_widths) + top_gap * (len(top_widths) - 1)
    top_start_x = (1.0 - total_top_width) / 2.0
    top_xs = []
    cursor = top_start_x
    for width in top_widths:
        top_xs.append(cursor)
        cursor += width + top_gap

    top_specs = [
        (
            top_xs[0],
            top_y,
            top_widths[0],
            top_h,
            "Ireland-wide EGMS\nOrtho U tiles",
            "harmonized multi-tile sample pool\n"
            "tiles remain independent\n"
            "sample sources",
            "#cfe0ef",
            15,
            10.2,
        ),
        (
            top_xs[1],
            top_y,
            top_widths[1],
            top_h,
            "Chronological split",
            "train / val / test\nno random shuffling\nacross timestamps",
            "#dfeadf",
            15,
            11,
        ),
        (
            top_xs[2],
            top_y,
            top_widths[2],
            top_h,
            "Train-only normalization\nand causal descriptors",
            "forecast-origin-wise velocity / acceleration\nhistorical information only",
            "#fff0bf",
            14,
            10.4,
        ),
        (
            top_xs[3],
            top_y,
            top_widths[3],
            top_h,
            "Fixed target-tile\nevaluation",
            "main benchmark: E32N34\nshared protocol across\nall compared models",
            "#f4d7dc",
            14,
            9.5,
        ),
    ]

    bottom_specs = [
        (
            0.07,
            bottom_y,
            0.18,
            bottom_h,
            "No cross-boundary\nforecast windows",
            None,
        ),
        (
            0.41,
            bottom_y,
            0.19,
            bottom_h,
            "time_mask retained",
            "explicit temporal availability cue",
        ),
        (
            0.73,
            bottom_y,
            0.20,
            bottom_h,
            "Target tile kept fixed",
            "E32N34 val/test\nexternal validation uses\nthe same protocol",
        ),
    ]

    top_patches = [
        add_box(x, y, w, h, title, body, color, title_fs=title_fs, body_fs=body_fs)
        for x, y, w, h, title, body, color, title_fs, body_fs in top_specs
    ]
    bottom_patches = [
        add_box(x, y, w, h, title, body, "#f6f6f6", title_fs=13, body_fs=10.4, body_color="#5a5a5a")
        for x, y, w, h, title, body in bottom_specs
    ]

    for left, right in zip(top_patches[:-1], top_patches[1:]):
        arrow(
            left.get_x() + left.get_width() + 0.006,
            left.get_y() + left.get_height() / 2.0,
            right.get_x() - 0.006,
            right.get_y() + right.get_height() / 2.0,
            scale=20,
            shrink_a=0,
            shrink_b=0,
        )

    arrow(
        top_patches[1].get_x() + top_patches[1].get_width() * 0.52,
        top_patches[1].get_y(),
        bottom_patches[0].get_x() + bottom_patches[0].get_width() / 2.0,
        bottom_patches[0].get_y() + bottom_patches[0].get_height(),
    )
    arrow(
        top_patches[2].get_x() + top_patches[2].get_width() * 0.50,
        top_patches[2].get_y(),
        bottom_patches[1].get_x() + bottom_patches[1].get_width() / 2.0,
        bottom_patches[1].get_y() + bottom_patches[1].get_height(),
    )
    arrow(
        top_patches[3].get_x() + top_patches[3].get_width() * 0.50,
        top_patches[3].get_y(),
        bottom_patches[2].get_x() + bottom_patches[2].get_width() / 2.0,
        bottom_patches[2].get_y() + bottom_patches[2].get_height(),
    )

    fig.savefig(FIG_DIR / "protocol_setting_ireland_harmonized_revised.png", bbox_inches="tight")
    plt.close(fig)


def redraw_core_ablation_figures() -> None:
    metrics_anchor = _load_json(
        PROJECT_ROOT
        / "experiments_multitile_joint"
        / "apt_multiscale_decoder_p4_ireland_u_6ch"
        / "metrics_test.json"
    )
    metrics_no_time = _load_json(
        PROJECT_ROOT
        / "experiments_multitile_closure_ablation"
        / "apt_multiscale_decoder_p4_ireland_u_5ch_notimemask"
        / "metrics_test.json"
    )
    metrics_no_tile = _load_json(
        PROJECT_ROOT
        / "experiments_multitile_closure_ablation"
        / "apt_multiscale_decoder_p4_ireland_u_6ch_notileemb"
        / "metrics_test.json"
    )

    labels = ["Single-tile best", "Ireland anchor", "No time_mask", "No tile embedding"]
    rmse = np.array(
        [
            1.5999,
            float(metrics_anchor["rmse"]),
            float(metrics_no_time["rmse"]),
            float(metrics_no_tile["rmse"]),
        ],
        dtype=np.float32,
    )
    rmse_t10 = np.array(
        [
            1.7836,
            float(metrics_anchor["rmse_t+10"]),
            float(metrics_no_time["rmse_t+10"]),
            float(metrics_no_tile["rmse_t+10"]),
        ],
        dtype=np.float32,
    )

    x = np.arange(len(labels), dtype=np.float32)
    width = 0.34

    # Main figure with clear legend placement.
    fig, ax = plt.subplots(figsize=(10.8, 6.2), dpi=180)
    bars_rmse = ax.bar(x - width / 2, rmse, width, label="RMSE", color="#1f77b4")
    bars_t10 = ax.bar(x + width / 2, rmse_t10, width, label="RMSE@t+10", color="#d62728")
    fig.suptitle("Core ablations around the nationwide APT anchor", fontsize=15, y=0.97)
    ax.set_ylabel("Error")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=12)
    ax.grid(axis="y", linestyle="--", alpha=0.25)
    fig.legend(
        [bars_rmse, bars_t10],
        ["RMSE", "RMSE@t+10"],
        loc="upper center",
        bbox_to_anchor=(0.5, 0.93),
        ncol=2,
        frameon=False,
    )
    ax.set_ylim(0.0, max(float(rmse_t10.max()) + 0.08, 1.92))
    for bars in (bars_rmse, bars_t10):
        for bar in bars:
            height = float(bar.get_height())
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                height + 0.012,
                f"{height:.3f}",
                ha="center",
                va="bottom",
                fontsize=8.5,
            )
    fig.tight_layout(rect=(0.02, 0.02, 0.98, 0.88))
    fig.savefig(FIG_DIR / "core_ablation_anchor_components.png", bbox_inches="tight")
    plt.close(fig)

    # Zoomed figure for clearer separation.
    fig, ax = plt.subplots(figsize=(10.8, 5.8), dpi=180)
    bars_rmse = ax.bar(x - width / 2, rmse, width, label="RMSE", color="#1f77b4")
    bars_t10 = ax.bar(x + width / 2, rmse_t10, width, label="RMSE@t+10", color="#d62728")
    fig.suptitle("Zoomed view of core ablations", fontsize=15, y=0.97)
    ax.set_ylabel("Error")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=12)
    y_min = min(float(rmse.min()), float(rmse_t10.min())) - 0.015
    y_max = max(float(rmse.max()), float(rmse_t10.max())) + 0.015
    ax.set_ylim(y_min, y_max)
    ax.grid(axis="y", linestyle="--", alpha=0.25)
    fig.legend(
        [bars_rmse, bars_t10],
        ["RMSE", "RMSE@t+10"],
        loc="upper center",
        bbox_to_anchor=(0.5, 0.93),
        ncol=2,
        frameon=False,
    )
    for bars in (bars_rmse, bars_t10):
        for bar in bars:
            height = float(bar.get_height())
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                height + 0.0015,
                f"{height:.3f}",
                ha="center",
                va="bottom",
                fontsize=8.5,
            )
    fig.tight_layout(rect=(0.02, 0.02, 0.98, 0.88))
    fig.savefig(FIG_DIR / "core_ablation_anchor_components_zoom.png", bbox_inches="tight")
    plt.close(fig)


def redraw_qualitative_figure() -> None:
    summary = _load_json(FIG_DIR / "closure_analysis_summary.json")
    case_anchor = int(summary["qualitative_cases"]["anchor_success_case"]["sample_idx"])
    case_ensemble = int(summary["qualitative_cases"]["ensemble_calibration_case"]["sample_idx"])
    cases = [case_anchor, case_ensemble]

    dataset = load_causal_dataset(
        PROJECT_ROOT / "data" / "processed" / "ireland_multitile_u_joint_e32n34",
        variant="joint_6ch_time_mask",
    )
    y_true = dataset.inverse_transform_disp(np.asarray(dataset.test.Y))
    anchor_pred = dataset.inverse_transform_disp(
        np.load(
            PROJECT_ROOT
            / "experiments_multitile_joint"
            / "apt_multiscale_decoder_p4_ireland_u_6ch"
            / "pred_test.npy"
        )
    )
    ac_pred = dataset.inverse_transform_disp(
        np.load(
            PROJECT_ROOT
            / "experiments_multitile_baselines"
            / "ac_stgcn_5ch"
            / "pred_test.npy"
        )
    )
    ensemble_pred = dataset.inverse_transform_disp(
        np.load(
            PROJECT_ROOT
            / "experiments_multitile_ensemble"
            / "nationwide_apt_pairwise_ensemble"
            / "pred_test.npy"
        )
    )

    horizon_idx = -1  # t+10
    columns = [
        ("Truth", y_true),
        ("APT anchor", anchor_pred),
        ("AC-STGCN", ac_pred),
        ("APT ensemble", ensemble_pred),
    ]

    # Reuse the older qualitative style: a shared linear color scale across truth/prediction
    # panels, rather than the more aggressive median-centered normalization.
    display_stack = np.stack(
        [arr[sample_idx, horizon_idx, 0] for sample_idx in cases for _, arr in columns],
        axis=0,
    )
    vmin = float(np.percentile(display_stack, 1.0))
    vmax = float(np.percentile(display_stack, 99.0))

    fig, axes = plt.subplots(2, 4, figsize=(15.6, 8.8), dpi=180)
    fig.suptitle("E32N34 qualitative prediction cases at horizon t+10", fontsize=16, y=0.97)

    for row_idx, sample_idx in enumerate(cases):
        for col_idx, (col_name, arr) in enumerate(columns):
            ax = axes[row_idx, col_idx]
            im = ax.imshow(arr[sample_idx, horizon_idx, 0], cmap="RdBu_r", vmin=vmin, vmax=vmax)
            ax.set_xticks([])
            ax.set_yticks([])
            if row_idx == 0:
                ax.set_title(col_name, fontsize=12, pad=10)
            if col_idx == 0:
                ax.text(
                    -0.16,
                    0.5,
                    f"Case {row_idx + 1}\n(sample {sample_idx})",
                    transform=ax.transAxes,
                    ha="right",
                    va="center",
                    fontsize=11,
                    weight="bold",
                )

    # Keep the colorbar outside the image grid so it never overlaps the last column.
    fig.subplots_adjust(left=0.08, right=0.90, top=0.87, bottom=0.06, wspace=0.06, hspace=0.02)
    cax = fig.add_axes([0.915, 0.17, 0.018, 0.66])
    cbar = fig.colorbar(im, cax=cax)
    cbar.set_label("Predicted vertical displacement", rotation=90)
    fig.savefig(FIG_DIR / "qualitative_e32n34_two_cases.png", bbox_inches="tight")
    plt.close(fig)


def redraw_qualitative_figure_colornormal() -> None:
    summary = _load_json(FIG_DIR / "closure_analysis_summary.json")
    case_anchor = int(summary["qualitative_cases"]["anchor_success_case"]["sample_idx"])
    case_ensemble = int(summary["qualitative_cases"]["ensemble_calibration_case"]["sample_idx"])
    cases = [case_anchor, case_ensemble]

    dataset = load_causal_dataset(
        PROJECT_ROOT / "data" / "processed" / "ireland_multitile_u_joint_e32n34",
        variant="joint_6ch_time_mask",
    )
    y_true = dataset.inverse_transform_disp(np.asarray(dataset.test.Y))
    anchor_pred = dataset.inverse_transform_disp(
        np.load(
            PROJECT_ROOT
            / "experiments_multitile_joint"
            / "apt_multiscale_decoder_p4_ireland_u_6ch"
            / "pred_test.npy"
        )
    )
    ac_pred = dataset.inverse_transform_disp(
        np.load(
            PROJECT_ROOT
            / "experiments_multitile_baselines"
            / "ac_stgcn_5ch"
            / "pred_test.npy"
        )
    )
    ensemble_pred = dataset.inverse_transform_disp(
        np.load(
            PROJECT_ROOT
            / "experiments_multitile_ensemble"
            / "nationwide_apt_pairwise_ensemble"
            / "pred_test.npy"
        )
    )

    horizon_idx = -1  # t+10
    columns = [
        ("Truth", y_true),
        ("APT anchor", anchor_pred),
        ("AC-STGCN", ac_pred),
        ("APT ensemble", ensemble_pred),
    ]

    # Match the earlier single-case "red-white" feeling with a shared sequential scale.
    display_stack = np.stack(
        [arr[sample_idx, horizon_idx, 0] for sample_idx in cases for _, arr in columns],
        axis=0,
    )
    vmin = float(np.percentile(display_stack, 1.0))
    vmax = float(np.percentile(display_stack, 99.0))

    fig, axes = plt.subplots(2, 4, figsize=(15.6, 8.8), dpi=180)
    fig.suptitle("E32N34 qualitative prediction cases at horizon t+10", fontsize=16, y=0.97)

    for row_idx, sample_idx in enumerate(cases):
        for col_idx, (col_name, arr) in enumerate(columns):
            ax = axes[row_idx, col_idx]
            im = ax.imshow(arr[sample_idx, horizon_idx, 0], cmap="Reds_r", vmin=vmin, vmax=vmax)
            ax.set_xticks([])
            ax.set_yticks([])
            if row_idx == 0:
                ax.set_title(col_name, fontsize=12, pad=10)
            if col_idx == 0:
                ax.text(
                    -0.16,
                    0.5,
                    f"Case {row_idx + 1}\n(sample {sample_idx})",
                    transform=ax.transAxes,
                    ha="right",
                    va="center",
                    fontsize=11,
                    weight="bold",
                )

    fig.subplots_adjust(left=0.08, right=0.90, top=0.87, bottom=0.06, wspace=0.06, hspace=0.02)
    cax = fig.add_axes([0.915, 0.17, 0.018, 0.66])
    cbar = fig.colorbar(im, cax=cax)
    cbar.set_label("Predicted vertical displacement", rotation=90)
    fig.savefig(FIG_DIR / "qualitative_e32n34_two_cases_colornormal.png", bbox_inches="tight")
    plt.close(fig)


def redraw_qualitative_figure_hires() -> None:
    summary = _load_json(FIG_DIR / "closure_analysis_summary.json")
    case_anchor = int(summary["qualitative_cases"]["anchor_success_case"]["sample_idx"])
    case_ensemble = int(summary["qualitative_cases"]["ensemble_calibration_case"]["sample_idx"])
    cases = [case_anchor, case_ensemble]

    dataset = load_causal_dataset(
        PROJECT_ROOT / "data" / "processed" / "ireland_multitile_u_joint_e32n34",
        variant="joint_6ch_time_mask",
    )
    y_true = dataset.inverse_transform_disp(np.asarray(dataset.test.Y))
    x_test = np.asarray(dataset.test.X)
    anchor_pred = dataset.inverse_transform_disp(
        np.load(
            PROJECT_ROOT
            / "experiments_multitile_joint"
            / "apt_multiscale_decoder_p4_ireland_u_6ch"
            / "pred_test.npy"
        )
    )
    ac_pred = dataset.inverse_transform_disp(
        np.load(
            PROJECT_ROOT
            / "experiments_multitile_baselines"
            / "ac_stgcn_5ch"
            / "pred_test.npy"
        )
    )
    ensemble_pred = dataset.inverse_transform_disp(
        np.load(
            PROJECT_ROOT
            / "experiments_multitile_ensemble"
            / "nationwide_apt_pairwise_ensemble"
            / "pred_test.npy"
        )
    )

    elevation_map = np.load(
        PROJECT_ROOT
        / "data"
        / "processed"
        / "ireland_multitile_u_externaldem_e32n34"
        / "grids"
        / "elevation_map.npy"
    )
    ls = LightSource(azdeg=315, altdeg=45)
    hillshade = ls.hillshade(elevation_map, vert_exag=1.5, dx=1.0, dy=1.0)
    hillshade_512 = _resize_float_map(hillshade, out_size=512, resample=Image.Resampling.BICUBIC)
    hillshade_norm = (hillshade_512 - hillshade_512.min()) / max(1e-6, (hillshade_512.max() - hillshade_512.min()))
    base_rgb = plt.get_cmap("Greys_r")(0.18 + 0.72 * hillshade_norm)[..., :3]

    horizon_idx = -1  # t+10
    columns = [
        ("Truth", y_true),
        ("APT anchor", anchor_pred),
        ("AC-STGCN", ac_pred),
        ("APT ensemble", ensemble_pred),
    ]

    display_stack = np.stack(
        [arr[sample_idx, horizon_idx, 0] for sample_idx in cases for _, arr in columns],
        axis=0,
    )
    vmin = float(np.percentile(display_stack, 1.0))
    vmax = float(np.percentile(display_stack, 99.0))

    fig, axes = plt.subplots(2, 4, figsize=(15.6, 8.8), dpi=180)
    fig.suptitle("E32N34 qualitative prediction cases at horizon t+10 (512x512 overlay)", fontsize=16, y=0.97)

    for row_idx, sample_idx in enumerate(cases):
        valid_mask = x_test[sample_idx, -1, 5]
        valid_mask_512 = _resize_mask(valid_mask, out_size=512)
        alpha_map = 0.72 * valid_mask_512
        for col_idx, (col_name, arr) in enumerate(columns):
            ax = axes[row_idx, col_idx]
            heatmap_512 = _resize_float_map(arr[sample_idx, horizon_idx, 0], out_size=512, resample=Image.Resampling.BICUBIC)
            ax.imshow(base_rgb, interpolation="bilinear")
            im = ax.imshow(
                heatmap_512,
                cmap="Reds_r",
                vmin=vmin,
                vmax=vmax,
                alpha=alpha_map,
                interpolation="bilinear",
            )
            ax.set_xticks([])
            ax.set_yticks([])
            if row_idx == 0:
                ax.set_title(col_name, fontsize=12, pad=10)
            if col_idx == 0:
                ax.text(
                    -0.16,
                    0.5,
                    f"Case {row_idx + 1}\n(sample {sample_idx})",
                    transform=ax.transAxes,
                    ha="right",
                    va="center",
                    fontsize=11,
                    weight="bold",
                )

    fig.subplots_adjust(left=0.08, right=0.90, top=0.87, bottom=0.06, wspace=0.06, hspace=0.02)
    cax = fig.add_axes([0.915, 0.17, 0.018, 0.66])
    cbar = fig.colorbar(im, cax=cax)
    cbar.set_label("Predicted vertical displacement heatmap", rotation=90)
    fig.savefig(FIG_DIR / "qualitative_e32n34_two_cases_hires.png", bbox_inches="tight")
    plt.close(fig)


def redraw_pointwise_trajectory_figure() -> None:
    dataset = load_causal_dataset(
        PROJECT_ROOT / "data" / "processed" / "ireland_multitile_u_joint_e32n34",
        variant="joint_6ch_time_mask",
    )
    y_true = dataset.inverse_transform_disp(np.asarray(dataset.test.Y))[:, :, 0]
    anchor_pred = dataset.inverse_transform_disp(
        np.load(
            PROJECT_ROOT
            / "experiments_multitile_joint"
            / "apt_multiscale_decoder_p4_ireland_u_6ch"
            / "pred_test.npy"
        )
    )[:, :, 0]
    ac_pred = dataset.inverse_transform_disp(
        np.load(
            PROJECT_ROOT
            / "experiments_multitile_baselines"
            / "ac_stgcn_5ch"
            / "pred_test.npy"
        )
    )[:, :, 0]
    ensemble_pred = dataset.inverse_transform_disp(
        np.load(
            PROJECT_ROOT
            / "experiments_multitile_ensemble"
            / "nationwide_apt_pairwise_ensemble"
            / "pred_test.npy"
        )
    )[:, :, 0]

    node_specs = [
        {
            "label": "Node A",
            "title": "Node A: anchor-dominant",
            "sample_idx": 11,
            "row": 59,
            "col": 60,
        },
        {
            "label": "Node B",
            "title": "Node B: harder long-horizon case",
            "sample_idx": 0,
            "row": 12,
            "col": 57,
        },
        {
            "label": "Node C",
            "title": "Node C: ensemble-refinement case",
            "sample_idx": 7,
            "row": 8,
            "col": 47,
        },
    ]

    horizons = np.arange(1, 11, dtype=np.int32)
    fig, axes = plt.subplots(1, 3, figsize=(15.8, 4.8), dpi=180, sharey=False)
    fig.suptitle("Point-wise trajectory forecasts on E32N34", fontsize=16, y=0.98)

    styles = {
        "Truth": dict(color="black", linestyle="-", marker="o", linewidth=2.0, markersize=4.0),
        "APT anchor": dict(color="#1f77b4", linestyle="-", marker="o", linewidth=2.0, markersize=4.0),
        "AC-STGCN": dict(color="#ff7f0e", linestyle="--", marker="s", linewidth=1.8, markersize=4.0),
        "APT ensemble": dict(color="#2ca02c", linestyle="-.", marker="^", linewidth=1.8, markersize=4.2),
    }

    metadata = {"nodes": []}

    for ax, spec in zip(axes, node_specs):
        s = spec["sample_idx"]
        r = spec["row"]
        c = spec["col"]

        truth = y_true[s, :, r, c]
        anchor = anchor_pred[s, :, r, c]
        baseline = ac_pred[s, :, r, c]
        ensemble = ensemble_pred[s, :, r, c]

        ax.plot(horizons, truth, label="Truth", **styles["Truth"])
        ax.plot(horizons, anchor, label="APT anchor", **styles["APT anchor"])
        ax.plot(horizons, baseline, label="AC-STGCN", **styles["AC-STGCN"])
        ax.plot(horizons, ensemble, label="APT ensemble", **styles["APT ensemble"])

        ax.set_title(spec["title"], fontsize=11.5, pad=8)
        ax.set_xlabel("Forecast horizon", fontsize=10.5)
        ax.set_xticks(horizons)
        ax.grid(True, axis="y", linestyle="--", alpha=0.25)

        y_stack = np.concatenate([truth, anchor, baseline, ensemble], axis=0)
        y_min = float(np.min(y_stack))
        y_max = float(np.max(y_stack))
        pad = max(0.35, 0.08 * (y_max - y_min))
        ax.set_ylim(y_min - pad, y_max + pad)

        metadata["nodes"].append(
            {
                "label": spec["label"],
                "title": spec["title"],
                "sample_idx": int(s),
                "row": int(r),
                "col": int(c),
                "truth": [float(v) for v in truth],
                "anchor": [float(v) for v in anchor],
                "ac_stgcn": [float(v) for v in baseline],
                "ensemble": [float(v) for v in ensemble],
            }
        )

    axes[0].set_ylabel("Displacement", fontsize=10.5)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.91), ncol=4, frameon=False, fontsize=10.5)
    fig.subplots_adjust(left=0.07, right=0.99, top=0.76, bottom=0.18, wspace=0.22)
    fig.savefig(FIG_DIR / "pointwise_trajectory_e32n34.png", bbox_inches="tight")
    plt.close(fig)

    with (FIG_DIR / "pointwise_trajectory_e32n34_metadata.json").open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, ensure_ascii=False, indent=2)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    redraw_protocol_setting_figure()
    redraw_protocol_setting_revised_figure()
    redraw_core_ablation_figures()
    redraw_qualitative_figure()
    redraw_qualitative_figure_colornormal()
    redraw_qualitative_figure_hires()
    redraw_pointwise_trajectory_figure()
    print(json.dumps({"updated": [
        str(FIG_DIR / "protocol_setting_ireland_harmonized.png"),
        str(FIG_DIR / "protocol_setting_ireland_harmonized_revised.png"),
        str(FIG_DIR / "core_ablation_anchor_components.png"),
        str(FIG_DIR / "core_ablation_anchor_components_zoom.png"),
        str(FIG_DIR / "qualitative_e32n34_two_cases.png"),
        str(FIG_DIR / "qualitative_e32n34_two_cases_colornormal.png"),
        str(FIG_DIR / "qualitative_e32n34_two_cases_hires.png"),
        str(FIG_DIR / "pointwise_trajectory_e32n34.png"),
    ]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
