---
title: Waste Classifier
emoji: ♻️
colorFrom: indigo
colorTo: gray
sdk: gradio
sdk_version: 6.33.0
python_version: '3.12'
app_file: app.py
pinned: false
---

# WasteSort — waste classifier dashboard

A single-screen dashboard for a 12-class waste classifier. Upload a photo (or tap
one of the sample images) and the app names the item, shows the top-3 scores and
returns the disposal route for that class.

- Model: EfficientNetV2-S fine-tuned on 10,163 balanced images, 97.91% test accuracy.
- Disposal advice: a fixed 12-entry rule table (`disposal_advice.json`), so every
  answer is auditable and needs no extra training.
- Confidence gate: below 60% the app asks for a clearer photo instead of guessing.
- Runs on ZeroGPU through `@spaces.GPU`; it falls back to CPU automatically.

## Files

| File | Purpose |
| --- | --- |
| `app.py` | The whole app: model loading, dashboard layout, CSS and callbacks |
| `garbage_model.pth` | Weights plus the 12 class names |
| `disposal_advice.json` | Rule table mapping each class to a disposal route |
| `samples/` | One example photo per class, used by the "Sample images" picker |
| `tests/test_site.py` | Checks the running site, the checkpoint and the advice table |

## Sample images

The `samples/` folder holds one example photo per class (12 total) used by the
"Sample images" picker in the dashboard. Selecting a thumbnail loads it into the
classifier so the app can be tried without uploading a file. The images are
derived from the public Garbage Classification (12 classes) dataset.

Check out the configuration reference at https://huggingface.co/docs/hub/spaces-config-reference
