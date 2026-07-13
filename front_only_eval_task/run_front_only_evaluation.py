import json
import argparse
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import openpyxl
import pandas as pd
import smplx
import torch
import torch.nn as nn
import trimesh
from openpyxl.styles import Alignment, Font, PatternFill


ROOT = Path(__file__).resolve().parents[1]
TASK_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT / "synthetic_data_10_items" / "synthetic_data"
IMAGES_DIR = DATA_DIR / "images"
MEASURES_DIR = DATA_DIR / "measures"
RUNS_DIR = TASK_DIR / "runs"
RESULTS_XLSX = TASK_DIR / "front_only_average_errors.xlsx"
RESULTS_CSV = TASK_DIR / "front_only_average_errors.csv"
METRICS_RESULTS_XLSX = TASK_DIR / "front_only_average_errors_with_metrics.xlsx"
METRICS_RESULTS_CSV = TASK_DIR / "front_only_average_errors_with_metrics.csv"
PER_ITEM_RESULTS = TASK_DIR / "per_item_results.json"
TOLERANCE_MM = 50.0

GENDER = "male"
SMPLX_PATH = ROOT / "models"
MODEL_PTH = ROOT / "MLPmodels" / "model_male" / "best_model_male_A.pth"
META_PATH = ROOT / "MLPmodels" / "model_male" / "metadata.json"
EVAL_SCRIPT = ROOT / "evaluation_v5.py"


POSE_ATTRS = ["Acr", "Iliocr", "Rad", "Styl", "Tib", "Troc", "Mean"]
SHAPE_ATTRS = [
    "Belly",
    "BellySide",
    "Chest",
    "FootKnee",
    "Hip",
    "KneeWaist",
    "LegSide",
    "NeckHead",
    "WaistNeck",
    "Mean",
]

POINTNET_ERRORS = {
    "Acr": 100.272,
    "Iliocr": 54.275,
    "Rad": 385.866,
    "Styl": 874.337,
    "Tib": 74.92,
    "Troc": 44.197,
    "Pose Mean": 210.65,
    "Belly": 522.49,
    "BellySide": 465.76,
    "Chest": 102.88,
    "FootKnee": 384.948,
    "Hip": 365.072,
    "KneeWaist": 262.479,
    "LegSide": 444.661,
    "NeckHead": 157.115,
    "WaistNeck": 57.419,
    "Shape Mean": 213.742,
}


class BetaMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(132, 512),
            nn.BatchNorm1d(512),
            nn.LeakyReLU(0.1),
            nn.Dropout(0.3),
            nn.Linear(512, 512),
            nn.BatchNorm1d(512),
            nn.LeakyReLU(0.1),
            nn.Dropout(0.3),
            nn.Linear(512, 10),
        )

    def forward(self, x):
        return self.net(x)


def force_tpose_arms(kps):
    kps = kps.copy()
    l_shoulder = kps[11].copy()
    r_shoulder = kps[12].copy()
    shoulder_width = np.linalg.norm(r_shoulder - l_shoulder)
    arm_length = shoulder_width * 1.4
    left_dir = np.array([1, 0, 0])
    right_dir = np.array([-1, 0, 0])

    kps[13] = l_shoulder + left_dir * arm_length * 0.5
    kps[15] = l_shoulder + left_dir * arm_length
    kps[17] = kps[15] + left_dir * 0.03
    kps[19] = kps[15] + left_dir * 0.04
    kps[21] = kps[15] + left_dir * 0.035

    kps[14] = r_shoulder + right_dir * arm_length * 0.5
    kps[16] = r_shoulder + right_dir * arm_length
    kps[18] = kps[16] + right_dir * 0.03
    kps[20] = kps[16] + right_dir * 0.04
    kps[22] = kps[16] + right_dir * 0.035
    return kps


def load_pipeline():
    with META_PATH.open("r", encoding="utf-8") as f:
        stats = json.load(f)

    model = BetaMLP()
    ckpt = torch.load(MODEL_PTH, map_location="cpu")
    model.load_state_dict(ckpt)
    model.eval()

    body_model = smplx.create(
        str(SMPLX_PATH),
        model_type="smplx",
        num_betas=10,
        ext="npz",
        gender=GENDER,
    )
    detector = mp.solutions.pose.Pose(static_image_mode=True, model_complexity=2)
    return stats, model, body_model, detector


def predict_mesh(image_path, mesh_path, stats, mlp, smplx_model, detector):
    img = cv2.imread(str(image_path))
    if img is None:
        raise ValueError(f"Could not read image: {image_path}")

    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = detector.process(img_rgb)
    if not results.pose_world_landmarks:
        raise ValueError(f"No pose detected in image: {image_path}")

    lms = results.pose_world_landmarks.landmark
    kps = np.array([[lm.x, lm.y, lm.z] for lm in lms], dtype=np.float32)
    conf = np.array([lm.visibility for lm in lms], dtype=np.float32)
    kps = force_tpose_arms(kps)

    kp_input = np.concatenate([kps.flatten(), conf]).astype(np.float32)
    kp_norm = (kp_input - np.array(stats["kp_mean"])) / (np.array(stats["kp_std"]) + 1e-8)

    with torch.no_grad():
        pred = mlp(torch.tensor(kp_norm[None]).float())[0].numpy()

    betas_real = pred * np.array(stats["beta_std"]) + np.array(stats["beta_mean"])
    with torch.no_grad():
        out = smplx_model(
            betas=torch.tensor(betas_real[None], dtype=torch.float32),
            body_pose=torch.zeros(1, 63),
            global_orient=torch.zeros(1, 3),
        )

    verts = out.vertices[0].numpy()
    verts -= verts.mean(axis=0)
    trimesh.Trimesh(verts, smplx_model.faces).export(mesh_path)
    return {
        "confidence_mean": float(conf.mean()),
        "low_confidence_count": int((conf < 0.5).sum()),
        "betas": betas_real.tolist(),
    }


def run_evaluation(run_dir):
    cmd = [sys.executable, str(EVAL_SCRIPT), "--actual_height", "-1"]
    completed = subprocess.run(cmd, cwd=run_dir, capture_output=True, text=True, check=True)
    result_path = run_dir / "scaled_anthropometric_results.json"
    with result_path.open("r", encoding="utf-8") as f:
        results = json.load(f)
    (run_dir / "evaluation_stdout.txt").write_text(completed.stdout, encoding="utf-8")
    (run_dir / "evaluation_stderr.txt").write_text(completed.stderr, encoding="utf-8")
    return results


def load_actual_measurements(model_id):
    path = MEASURES_DIR / f"measure_model_{model_id}.json"
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def collect_abs_errors(per_item):
    pose_errors = {attr: [] for attr in POSE_ATTRS}
    shape_errors = {attr: [] for attr in SHAPE_ATTRS}

    for item in per_item:
        actual_pose = item["actual"]["pose_measurements_mm"]
        actual_shape = item["actual"]["shape_measurements_mm"]
        predicted_pose = item["predicted"]["Pose"]
        predicted_shape = item["predicted"]["Shape"]

        for attr in POSE_ATTRS:
            pose_errors[attr].append(abs(predicted_pose[attr] - actual_pose[attr]))
        for attr in SHAPE_ATTRS:
            shape_errors[attr].append(abs(predicted_shape[attr] - actual_shape[attr]))

    return pose_errors, shape_errors


def summarize_errors(errors, tolerance_mm):
    summary = {}
    for attr, values in errors.items():
        arr = np.array(values, dtype=float)
        summary[attr] = {
            "mae": round(float(np.mean(arr)), 2),
            "rmse": round(float(np.sqrt(np.mean(arr**2))), 2),
            "std_dev": round(float(np.std(arr, ddof=0)), 2),
            "median": round(float(np.median(arr)), 2),
            "within_tolerance_pct": round(float(np.mean(arr <= tolerance_mm) * 100), 2),
        }
    return summary


def build_table(pose_summary, shape_summary, tolerance_mm):
    rows = []
    rows.append(["[POSE ATTRIBUTES]", None, None, None, None, None, None])
    for attr in POSE_ATTRS:
        pointnet_key = "Pose Mean" if attr == "Mean" else attr
        metrics = pose_summary[attr]
        rows.append(
            [
                attr,
                metrics["mae"],
                metrics["rmse"],
                metrics["std_dev"],
                metrics["median"],
                metrics["within_tolerance_pct"],
                POINTNET_ERRORS[pointnet_key],
            ]
        )
    rows.append(["[SHAPE ATTRIBUTES]", None, None, None, None, None, None])
    for attr in SHAPE_ATTRS:
        pointnet_key = "Shape Mean" if attr == "Mean" else attr
        metrics = shape_summary[attr]
        rows.append(
            [
                attr,
                metrics["mae"],
                metrics["rmse"],
                metrics["std_dev"],
                metrics["median"],
                metrics["within_tolerance_pct"],
                POINTNET_ERRORS[pointnet_key],
            ]
        )
    return pd.DataFrame(
        rows,
        columns=[
            "Attribute",
            "MAE (Our Model)",
            "RMSE (Our Model)",
            "Standard Deviation",
            "Median Error",
            f"% Within {tolerance_mm:g} mm",
            "Average Error (PointNet++)",
        ],
    )


def write_excel(df):
    xlsx_path = RESULTS_XLSX
    csv_path = RESULTS_CSV
    try:
        df.to_excel(xlsx_path, index=False)
    except PermissionError:
        xlsx_path = METRICS_RESULTS_XLSX
        csv_path = METRICS_RESULTS_CSV
        df.to_excel(xlsx_path, index=False)

    wb = openpyxl.load_workbook(xlsx_path)
    ws = wb.active
    ws.title = "Average Errors"

    black_fill = PatternFill("solid", fgColor="000000")
    gray_fill = PatternFill("solid", fgColor="D9D9D9")
    white_font = Font(color="FFFFFF", bold=True)
    bold_font = Font(bold=True)

    for cell in ws[1]:
        cell.fill = black_fill
        cell.font = white_font
        cell.alignment = Alignment(horizontal="center")

    for row in range(2, ws.max_row + 1):
        attr = ws.cell(row=row, column=1).value
        if attr in ("[POSE ATTRIBUTES]", "[SHAPE ATTRIBUTES]"):
            for col in range(1, ws.max_column + 1):
                cell = ws.cell(row=row, column=col)
                cell.fill = gray_fill
                cell.font = Font(bold=True, italic=True)
                cell.alignment = Alignment(horizontal="center")
            ws.merge_cells(start_row=row, start_column=1, end_row=row, end_column=7)
        else:
            ws.cell(row=row, column=1).font = Font(color="9C6500")
            for col in (2, 3, 4, 5, 6, 7):
                ws.cell(row=row, column=col).number_format = "0.00"

    widths = {"A": 22, "B": 20, "C": 20, "D": 20, "E": 18, "F": 18, "G": 30}
    for col, width in widths.items():
        ws.column_dimensions[col].width = width

    wb.save(xlsx_path)
    df.to_csv(csv_path, index=False)
    return xlsx_path, csv_path


def write_summary_outputs(per_item, tolerance_mm):
    pose_errors, shape_errors = collect_abs_errors(per_item)
    pose_summary = summarize_errors(pose_errors, tolerance_mm)
    shape_summary = summarize_errors(shape_errors, tolerance_mm)
    df = build_table(pose_summary, shape_summary, tolerance_mm)
    return write_excel(df)


def main():
    parser = argparse.ArgumentParser(description="Run front-only model evaluation and write summary tables.")
    parser.add_argument(
        "--use-existing-results",
        action="store_true",
        help="Regenerate the summary workbook from per_item_results.json without rerunning meshes.",
    )
    parser.add_argument(
        "--tolerance-mm",
        type=float,
        default=TOLERANCE_MM,
        help="Tolerance threshold in mm for the percentage-within-tolerance metric.",
    )
    args = parser.parse_args()

    if args.use_existing_results:
        with PER_ITEM_RESULTS.open("r", encoding="utf-8") as f:
            per_item = json.load(f)
        xlsx_path, _ = write_summary_outputs(per_item, args.tolerance_mm)
        print(f"[DONE] Regenerated {xlsx_path} from saved per-item results")
        return

    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    stats, mlp, smplx_model, detector = load_pipeline()
    per_item = []

    for model_id in range(1, 11):
        image_path = IMAGES_DIR / f"image_{model_id}.png"
        run_dir = RUNS_DIR / f"model_{model_id:02d}"
        if run_dir.exists():
            shutil.rmtree(run_dir)
        run_dir.mkdir(parents=True)

        mesh_path = run_dir / "fitted_smplx_mesh.obj"
        prediction_meta = predict_mesh(image_path, mesh_path, stats, mlp, smplx_model, detector)
        predicted = run_evaluation(run_dir)
        actual = load_actual_measurements(model_id)

        item = {
            "model_id": model_id,
            "image": str(image_path.relative_to(ROOT)),
            "mesh": str(mesh_path.relative_to(ROOT)),
            "prediction_meta": prediction_meta,
            "predicted": predicted,
            "actual": actual,
        }
        per_item.append(item)
        (run_dir / "comparison.json").write_text(json.dumps(item, indent=2), encoding="utf-8")
        print(f"[OK] model_{model_id}: evaluated front image")

    PER_ITEM_RESULTS.write_text(json.dumps(per_item, indent=2), encoding="utf-8")
    xlsx_path, _ = write_summary_outputs(per_item, args.tolerance_mm)
    print(f"[DONE] Wrote {xlsx_path}")


if __name__ == "__main__":
    main()
