"""Optional lightweight HTTP API bridge for the CRACK VISION Python DIP backend.

Run locally with Python (when requirements.txt dependencies are installed) to serve
the Python OpenCV/scikit-image pipeline directly to the React frontend:
    python api_server.py
"""

from __future__ import annotations

import base64
import io
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any, Dict

import cv2
import numpy as np
from PIL import Image

from analysis.incipient_risk import analyze_incipient_damage
from analysis.major_crack_summary import build_major_crack_summary
from analysis.propagation import analyze_crack_propagation
from app.report_generator import encode_image_png, generate_csv_report
from app.results import create_highlighted_overlay, create_potential_development_overlay
from image_processing.crack_detector import detect_cracks_detailed, get_surface_preset
from image_processing.postprocessing import extract_skeleton
from image_processing.preprocessing import compute_chromatic_stain_gate, to_grayscale
from measurement.calibration import calibrate_from_scale, paper_default_calibration, uncalibrated
from measurement.crack_measurement import enrich_development_risk, measure_cracks
from steger_detection.detector import detect_cracks_steger, get_steger_preset


def _png_data_url(image: np.ndarray) -> str:
    raw = encode_image_png(image)
    return "data:image/png;base64," + base64.b64encode(raw).decode("ascii")


def run_backend_analysis(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Execute the full Python DIP pipeline + major crack summary on a base64 image."""
    image_b64 = payload["image_base64"].split(",")[-1]
    pil_img = Image.open(io.BytesIO(base64.b64decode(image_b64))).convert("RGB")
    image_rgb = np.array(pil_img, dtype=np.uint8)

    method = payload.get("detector_method", "blackhat")
    preset = payload.get("surface_preset", "General")
    cal_mode = payload.get("calibration_mode", "uncalibrated")
    mu_val = float(payload.get("mu_mm_per_px", 0.92))
    skeleton_method = payload.get("skeleton_method", "refined")

    if cal_mode == "paper_default":
        cal = paper_default_calibration()
    elif cal_mode in ("manual_scale", "ruler_points") and mu_val > 0:
        cal = calibrate_from_scale(mu_val, mode=cal_mode)
    else:
        cal = uncalibrated()

    if method == "steger":
        cfg = get_steger_preset(preset)
        steger_res = detect_cracks_steger(image_rgb, config=cfg, color_space="RGB")
        mask = steger_res.mask
        sub_resp = steger_res.valley.integral_contrast
    else:
        cfg = get_surface_preset(preset)
        detection = detect_cracks_detailed(image_rgb, config=cfg, color_space="RGB")
        mask = detection.mask
        sub_resp = detection.blackhat_map

    summary = measure_cracks(mask, calibration=cal, skeleton_method=skeleton_method)

    work_h, work_w = sub_resp.shape[:2]
    orig_h, orig_w = image_rgb.shape[:2]
    if (work_h, work_w) != (orig_h, orig_w):
        ana_rgb = cv2.resize(image_rgb, (work_w, work_h), interpolation=cv2.INTER_AREA)
        ana_mask = cv2.resize(mask, (work_w, work_h), interpolation=cv2.INTER_NEAREST)
        ana_skel = extract_skeleton(ana_mask, method="refined").skeleton_mask
        ana_labels = None
    else:
        ana_rgb = image_rgb
        ana_mask = mask
        ana_skel = summary.skeleton_mask
        ana_labels = summary.labels_map

    ana_gray = to_grayscale(ana_rgb, color_space="RGB")
    ana_chroma = compute_chromatic_stain_gate(ana_rgb, color_space="RGB")
    incipient_res = analyze_incipient_damage(
        ana_gray,
        confirmed_mask=ana_mask,
        subthreshold_response=sub_resp,
        chromatic_gate=ana_chroma,
    )
    combined_precursor = np.maximum(
        incipient_res.proto_crack_heatmap,
        incipient_res.crazing_density_map * 0.45,
    )
    propagation_res = analyze_crack_propagation(
        crack_mask=ana_mask,
        skeleton_mask=ana_skel,
        precursor_heatmap=combined_precursor,
        labels_map=ana_labels,
    )
    enrich_development_risk(summary, incipient_res=incipient_res, propagation_res=propagation_res)
    major_brief = build_major_crack_summary(summary, incipient_res, propagation_res)

    overlay_rgb = create_highlighted_overlay(image_rgb, mask, summary=summary)
    dev_overlay_rgb = create_potential_development_overlay(
        ana_rgb, ana_mask, incipient_res=incipient_res, propagation_res=propagation_res
    )

    return {
        "summary": summary.to_dict(),
        "major_crack_brief": major_brief.to_dict(),
        "csv_report": generate_csv_report(summary, image_name=payload.get("image_name", "surface")),
        "images": {
            "overlay": _png_data_url(overlay_rgb),
            "mask": _png_data_url(mask),
            "dev_overlay": _png_data_url(dev_overlay_rgb),
        },
    }


class CrackVisionHandler(BaseHTTPRequestHandler):
    def _send_json(self, code: int, body: Dict[str, Any]) -> None:
        encoded = json.dumps(body).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "POST, GET, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def do_OPTIONS(self) -> None:
        self._send_json(200, {"ok": True})

    def do_GET(self) -> None:
        if self.path == "/api/health":
            self._send_json(200, {"status": "ok", "engine": "python-dip"})
            return
        self._send_json(404, {"error": "Not found"})

    def do_POST(self) -> None:
        if self.path != "/api/analyze":
            self._send_json(404, {"error": "Not found"})
            return
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length)
        try:
            payload = json.loads(raw.decode("utf-8"))
            result = run_backend_analysis(payload)
            self._send_json(200, result)
        except Exception as exc:
            self._send_json(400, {"error": str(exc)})


if __name__ == "__main__":
    server = HTTPServer(("0.0.0.0", 8001), CrackVisionHandler)
    print("CRACK VISION Python API server listening on http://0.0.0.0:8001")
    server.serve_forever()
