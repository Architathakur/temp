import argparse
import os
import random
from typing import Dict, List, Tuple

import numpy as np
import tensorflow as tf

random.seed(42)
np.random.seed(42)
tf.random.set_seed(42)

from xai_pneumonia.data.data_loader import RSNAPneumoniaDataModule
from xai_pneumonia.evaluation.metrics import predict_split
from xai_pneumonia.evaluation.visualizer import plot_ig_baseline_comparison, plot_xai_comparison
from xai_pneumonia.model.resnet50_model import load_trained_model
from xai_pneumonia.utils import ensure_dir, get_project_root, set_global_determinism
from xai_pneumonia.xai.gradcam import GradCAM
from xai_pneumonia.xai.gradcam_plus_plus import GradCAMPlusPlus
from xai_pneumonia.xai.integrated_gradients import IntegratedGradients


def _predict_single(model: tf.keras.Model, image: np.ndarray) -> Tuple[int, float]:
    probs = model.predict(image[None, ...], verbose=0)[0]
    pred = int(np.argmax(probs))
    return pred, float(probs[pred])


def _build_explainers(model: tf.keras.Model) -> Dict[str, object]:
    return {
        "Grad-CAM": GradCAM(model),
        "Grad-CAM++": GradCAMPlusPlus(model),
        "Integrated Gradients": IntegratedGradients(model),
    }


def _save_heatmap_bundle(
    output_dir: str,
    patient_id: str,
    heatmaps: Dict[str, np.ndarray],
) -> None:
    heatmap_dir = ensure_dir(os.path.join(output_dir, "heatmaps"))
    suffix_map = {
        "Grad-CAM": "gradcam",
        "Grad-CAM++": "gradcam_plus_plus",
        "Integrated Gradients": "integrated_gradients",
    }
    for method_name, heatmap in heatmaps.items():
        np.save(os.path.join(heatmap_dir, f"{patient_id}_{suffix_map[method_name]}.npy"), heatmap.astype(np.float32))


def _run_ig_ablation(
    data_module: RSNAPneumoniaDataModule,
    explainer: IntegratedGradients,
    patient_ids: List[str],
    output_dir: str,
) -> None:
    for patient_id in patient_ids:
        sample = data_module.load_sample(patient_id, augment=False, normalize=True)
        _, overlay_black, _ = explainer.generate(sample["image"], sample["image_rgb"], baseline_type="black")
        _, overlay_noise, _ = explainer.generate(sample["image"], sample["image_rgb"], baseline_type="noise")
        _, overlay_mean, _ = explainer.generate(sample["image"], sample["image_rgb"], baseline_type="mean")
        plot_ig_baseline_comparison(
            np.mean(sample["image_rgb"], axis=-1),
            overlay_black,
            overlay_noise,
            overlay_mean,
            case_id=patient_id,
            output_dir=os.path.join(output_dir, "figures"),
        )


def _sample_batch_cases(patient_ids: np.ndarray, y_true: np.ndarray, y_pred: np.ndarray) -> List[str]:
    buckets = {
        "correct_pneumonia": [],
        "correct_normal": [],
        "false_negative": [],
        "false_positive": [],
    }
    for patient_id, true_label, pred_label in zip(patient_ids, y_true, y_pred):
        if true_label == 1 and pred_label == 1:
            buckets["correct_pneumonia"].append(patient_id)
        elif true_label == 0 and pred_label == 0:
            buckets["correct_normal"].append(patient_id)
        elif true_label == 1 and pred_label == 0:
            buckets["false_negative"].append(patient_id)
        elif true_label == 0 and pred_label == 1:
            buckets["false_positive"].append(patient_id)

    rng = np.random.default_rng(42)
    selected: List[str] = []
    for ids in buckets.values():
        if not ids:
            continue
        take = min(15, len(ids))
        selected.extend(rng.choice(np.array(ids, dtype=object), size=take, replace=False).tolist())
    return selected


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate XAI explanations for the RSNA pneumonia model.")
    parser.add_argument("--data_dir", type=str, default="/kaggle/input/rsna-pneumonia-detection-challenge/")
    parser.add_argument("--model_path", type=str, default=os.path.join(get_project_root(), "model", "best_model.h5"))
    parser.add_argument("--mode", type=str, choices=["single", "batch", "full_test"], default="single")
    parser.add_argument("--image_path", type=str, default=None)
    parser.add_argument("--output_dir", type=str, default=os.path.join(get_project_root(), "outputs"))
    args = parser.parse_args()

    set_global_determinism(42)
    output_dir = ensure_dir(args.output_dir)
    figures_dir = ensure_dir(os.path.join(output_dir, "figures"))

    data_module = RSNAPneumoniaDataModule(
        data_dir=args.data_dir,
        batch_size=32,
        allow_test_access=True,
    )
    model = load_trained_model(args.model_path)
    explainers = _build_explainers(model)

    if args.mode == "single":
        if not args.image_path:
            raise ValueError("--image_path is required in single mode.")
        sample = data_module.load_image_from_path(args.image_path, normalize=True)
        pred_label, confidence = _predict_single(model, sample["image"])
        overlays: Dict[str, np.ndarray] = {}
        raw_heatmaps: Dict[str, np.ndarray] = {}
        for method_name, explainer in explainers.items():
            result = explainer.generate(sample["image"], sample["image_rgb"])
            raw_heatmaps[method_name] = result[0]
            overlays[method_name] = result[1]
        _save_heatmap_bundle(output_dir, sample["patient_id"], raw_heatmaps)
        plot_xai_comparison(
            np.mean(sample["image_rgb"], axis=-1),
            overlays,
            label="Pneumonia" if sample["label"] == 1 else "Normal" if sample["label"] == 0 else "Unknown",
            prediction="Pneumonia" if pred_label == 1 else "Normal",
            confidence=confidence,
            case_id=sample["patient_id"],
            output_dir=figures_dir,
        )
        print(f"Saved single-image explanations for {sample['patient_id']} to {output_dir}")
        return

    predictions = predict_split(model, data_module, "test", batch_size=32)
    patient_ids = predictions["patient_ids"]
    y_true = predictions["y_true"]
    y_pred = predictions["y_pred"]

    if args.mode == "batch":
        selected_ids = _sample_batch_cases(patient_ids, y_true, y_pred)
        for patient_id in selected_ids:
            sample = data_module.load_sample(patient_id, augment=False, normalize=True)
            pred_label, confidence = _predict_single(model, sample["image"])
            overlays: Dict[str, np.ndarray] = {}
            for method_name, explainer in explainers.items():
                result = explainer.generate(sample["image"], sample["image_rgb"])
                overlays[method_name] = result[1]
            plot_xai_comparison(
                np.mean(sample["image_rgb"], axis=-1),
                overlays,
                label="Pneumonia" if sample["label"] == 1 else "Normal",
                prediction="Pneumonia" if pred_label == 1 else "Normal",
                confidence=confidence,
                case_id=patient_id,
                output_dir=figures_dir,
            )
        ablation_ids = data_module.get_random_patient_ids("test", n=20)
        _run_ig_ablation(data_module, explainers["Integrated Gradients"], ablation_ids, output_dir)
        print(f"Saved batch explanation figures for {len(selected_ids)} test images to {figures_dir}")
        return

    if args.mode == "full_test":
        for patient_id in patient_ids.tolist():
            sample = data_module.load_sample(patient_id, augment=False, normalize=True)
            raw_heatmaps: Dict[str, np.ndarray] = {}
            for method_name, explainer in explainers.items():
                result = explainer.generate(sample["image"], sample["image_rgb"])
                raw_heatmaps[method_name] = result[0]
            _save_heatmap_bundle(output_dir, patient_id, raw_heatmaps)
        ablation_ids = data_module.get_random_patient_ids("test", n=20)
        _run_ig_ablation(data_module, explainers["Integrated Gradients"], ablation_ids, output_dir)
        print(f"Saved raw heatmaps for the entire test set to {os.path.join(output_dir, 'heatmaps')}")


if __name__ == "__main__":
    main()
