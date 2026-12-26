# Changelog

## DigitLab Professional UI Upgrade — December 2026

- Replaced the single-page blue/white presentation with a responsive dark-first DigitLab workspace and light-theme option.
- Added workspace navigation for Overview, Recognition Studio, Prediction History, Model Performance, Dataset Explorer, About, Contact, Documentation and Settings.
- Expanded the drawing studio with brush sizing, eraser, undo/redo, clear, PNG/JPEG/WebP upload, PNG export and keyboard shortcuts.
- Added browser-local prediction history with search and CSV export.
- Added research views for the existing model-comparison data and evaluation plots.
- Added a validated Flask contact endpoint that stores messages locally in `instance/contact_messages.jsonl`.
- Added a restricted evaluation-media route and a DigitLab SVG favicon.
- Updated README and project report to describe the new interface and contact-storage behavior.

## Preservation notes

- The trained `model/best_model.keras`, metadata, notebook, evaluation metrics and original preprocessing/inference functions were preserved.
- Contact messages are local file storage only. Configure protected persistent storage and a delivery provider before public production deployment.
- Prediction history uses browser local storage and does not synchronize across devices.


## Professional Suite Upgrade

- Added Analytics Dashboard using browser-local prediction history.
- Added Batch Recognition endpoint and UI (up to 10 images per request).
- Added Image Processing Lab diagnostics using the unchanged preprocessing function.
- Expanded health monitoring with runtime and model details.
- Added AI Practice Mode with session-only scoring.
- Added per-prediction correctness feedback.
- Added CSV/JSON exports and print-ready project summary.
- Added local Workspace Profile preferences with an explicit non-authentication warning.
- Refined the dark-blue sidebar, cards, navigation and responsive layouts.
- Preserved the original trained CNN, model metadata and evaluation results.
