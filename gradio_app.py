import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import gradio as gr
import mediapipe as mp
import pandas as pd
import smplx
import torch

ROOT = Path(__file__).resolve().parent
RUNS_DIR = ROOT / "gradio_runs"
EVAL_SCRIPT = ROOT / "evaluation_v5.py"
MLP_DIR = ROOT / "MLPmodels"
SMPLX_PATH = ROOT / "models"

sys.path.insert(0, str(ROOT / "front_only_eval_task"))
from run_front_only_evaluation import BetaMLP, predict_mesh  # noqa: E402


PIPELINES = {}


def load_pipeline(gender):
    gender = gender.lower()
    if gender in PIPELINES:
        return PIPELINES[gender]

    model_dir = MLP_DIR / f"model_{gender}"
    model_path = model_dir / f"best_model_{gender}_A.pth"
    meta_path = model_dir / "metadata.json"
    if not model_path.exists() or not meta_path.exists():
        raise gr.Error(f"Missing {gender} model files in {model_dir}")

    with meta_path.open("r", encoding="utf-8") as f:
        stats = json.load(f)

    mlp = BetaMLP()
    mlp.load_state_dict(torch.load(model_path, map_location="cpu"))
    mlp.eval()

    body_model = smplx.create(
        str(SMPLX_PATH),
        model_type="smplx",
        num_betas=10,
        ext="npz",
        gender=gender,
    )
    detector = mp.solutions.pose.Pose(static_image_mode=True, model_complexity=2)
    PIPELINES[gender] = (stats, mlp, body_model, detector)
    return PIPELINES[gender]


def run_measurement_script(run_dir, height_cm):
    cmd = [sys.executable, str(EVAL_SCRIPT), "--actual_height", str(height_cm)]
    completed = subprocess.run(cmd, cwd=run_dir, capture_output=True, text=True)
    if completed.returncode != 0:
        raise gr.Error(completed.stderr or completed.stdout or "Measurement calculation failed")

    result_path = run_dir / "scaled_anthropometric_results.json"
    with result_path.open("r", encoding="utf-8") as f:
        measurements = json.load(f)

    (run_dir / "evaluation_stdout.txt").write_text(completed.stdout, encoding="utf-8")
    (run_dir / "evaluation_stderr.txt").write_text(completed.stderr, encoding="utf-8")
    return measurements


def measurements_to_table(values):
    return pd.DataFrame(
        [{"Measurement": key, "Value (mm)": value} for key, value in values.items()]
    )


def estimate(image_path, gender, height_cm):
    if image_path is None:
        raise gr.Error("Please upload a front-facing full-body image.")
    if height_cm is None or height_cm <= 0:
        raise gr.Error("Please enter the original height in centimeters.")

    gender = gender.lower()
    run_dir = RUNS_DIR / f"run_{int(time.time() * 1000)}"
    run_dir.mkdir(parents=True, exist_ok=True)

    source = Path(image_path)
    image_copy = run_dir / f"input{source.suffix or '.png'}"
    shutil.copy2(source, image_copy)

    stats, mlp, body_model, detector = load_pipeline(gender)
    mesh_path = run_dir / "fitted_smplx_mesh.obj"
    meta = predict_mesh(image_copy, mesh_path, stats, mlp, body_model, detector)
    measurements = run_measurement_script(run_dir, float(height_cm))

    result = {
        "gender": gender,
        "height_cm": float(height_cm),
        "mesh": str(mesh_path),
        "measurements": measurements,
        "prediction_meta": meta,
    }
    (run_dir / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")

    height_info = measurements.get("Height_Info", {})
    summary = (
        f"Predicted mesh height: {height_info.get('predicted_height_cm')} cm\n"
        f"Input height: {height_info.get('actual_height_cm')} cm\n"
        f"Scale factor: {height_info.get('scale_factor') or 1}\n"
        f"Pose confidence mean: {meta['confidence_mean']:.3f}"
    )

    return (
        str(mesh_path),
        measurements_to_table(measurements["Pose"]),
        measurements_to_table(measurements["Shape"]),
        summary,
        str(mesh_path),
    )


with gr.Blocks(title="AI Tailor 2.0") as demo:
    gr.Markdown("# AI Tailor 2.0")
    gr.Markdown("Upload a front-facing full-body image, choose gender, enter original height, then generate the SMPL-X mesh and normalized measurements.")

    with gr.Row():
        with gr.Column(scale=1):
            image = gr.Image(label="User image", type="filepath")
            gender = gr.Radio(["male", "female"], value="male", label="Gender")
            height = gr.Number(value=170, label="Original height (cm)", precision=1)
            run_btn = gr.Button("Generate mesh and measurements", variant="primary")

        with gr.Column(scale=1):
            mesh = gr.Model3D(label="Generated mesh")
            mesh_file = gr.File(label="Download OBJ")
            info = gr.Textbox(label="Run info", lines=4)

    with gr.Row():
        pose_table = gr.Dataframe(label="Pose measurements", interactive=False)
        shape_table = gr.Dataframe(label="Shape measurements", interactive=False)

    run_btn.click(
        fn=estimate,
        inputs=[image, gender, height],
        outputs=[mesh, pose_table, shape_table, info, mesh_file],
    )


if __name__ == "__main__":
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    demo.launch(server_name="127.0.0.1", server_port=7860, show_error=True)
