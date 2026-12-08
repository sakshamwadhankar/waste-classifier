"""Tests for WasteSort web application."""
from pathlib import Path
import json
import urllib.request
import pytest
import torch


def test_site_is_running() -> None:
    """Verify that the site server is active and responds with HTTP 200."""
    url = "http://127.0.0.1:7860/"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=5) as response:
        assert response.status == 200
        html_content = response.read().decode("utf-8")
        assert "WasteSort" in html_content or "gradio" in html_content.lower()


def test_model_and_classes() -> None:
    """Verify model weights and classes are valid."""
    model_path = Path(__file__).resolve().parent.parent / "garbage_model.pth"
    assert model_path.exists(), "Model checkpoint file not found"
    
    checkpoint = torch.load(str(model_path), map_location="cpu")
    assert "class_names" in checkpoint
    assert "state_dict" in checkpoint
    assert len(checkpoint["class_names"]) == 12


def test_disposal_advice_coverage() -> None:
    """Verify disposal advice JSON covers all model classes."""
    base_dir = Path(__file__).resolve().parent.parent
    advice_path = base_dir / "disposal_advice.json"
    model_path = base_dir / "garbage_model.pth"
    
    assert advice_path.exists(), "disposal_advice.json not found"
    with open(advice_path, "r", encoding="utf-8") as f:
        advice: dict[str, str] = json.load(f)

    checkpoint = torch.load(str(model_path), map_location="cpu")
    class_names: list[str] = checkpoint["class_names"]

    for c in class_names:
        assert c in advice, f"Missing advice for class {c}"
        assert len(advice[c].strip()) > 0

