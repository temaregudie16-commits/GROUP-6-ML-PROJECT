# DigitLab Professional Suite — Upgrade Notes

## Preserved artifacts
- `model/best_model.keras` is byte-for-byte identical to the supplied archive.
- `model/model_metadata.json` is unchanged.
- `preprocess_canvas_image()` is unchanged.
- The Jupyter notebook, evaluation CSVs, confusion matrices and research plots are preserved.
- The published MNIST test metrics were not recalculated or altered.

## Added application features
- Professional dark-blue navigation and card styling, with responsive layouts and the existing light-theme option retained.
- Expanded homepage quick-access cards.
- Analytics Dashboard based on browser-local prediction history.
- Batch Recognition (up to 10 images per request; 5 MB per image).
- Image Processing Lab showing grayscale source and the final 28×28 model input.
- Model Monitoring with Flask health, uptime, Python/TensorFlow versions, model input shape and parameter count.
- AI Practice Mode with a session-only score.
- Optional per-prediction correctness feedback.
- CSV and JSON prediction exports and a browser-printable project summary.
- Workspace Profile display name/email stored locally in the browser.

## Important scope notes
- Analytics and feedback describe local app usage, not additional MNIST test-set evaluation.
- Practice Mode does not train or modify the CNN.
- Workspace Profile is a local display preference, not server-side authentication. Do not use it for access control.
- Contact form submissions are still stored in `instance/contact_messages.jsonl`; the app does not send email.
- Before public deployment, configure production secrets, HTTPS, persistent protected storage, rate limiting and a real authentication/authorization layer if multiple users need accounts.

## Validation performed in the build environment
- Python syntax compilation: passed.
- JavaScript syntax check: passed.
- Jinja template parse: passed.
- HTML duplicate-ID check: none found.
- Static JavaScript DOM-ID reference check: no missing IDs.
- Original model, metadata and preprocessing function integrity checks: passed.

The Flask/TensorFlow runtime endpoints and browser interactions still require a smoke test in the target Windows environment with the project's `app/requirements.txt` installed.
