# Handwritten Digit Recognizer (PyTorch)

A complete, from-scratch handwritten digit classifier trained on MNIST, with
scripts to train, evaluate, and run predictions on your own images — plus an
optional draw-to-predict desktop app.

## Files

| File | Purpose |
|---|---|
| `model.py` | CNN architecture (`DigitCNN`) |
| `train.py` | Trains the model on MNIST, saves weights + a loss/accuracy plot |
| `predict.py` | Runs inference on a custom image or a sample of MNIST test images |
| `draw_app.py` | Tkinter GUI — draw a digit with your mouse and see a live prediction |
| `requirements.txt` | Python dependencies |

## 1. Setup

```bash
pip install -r requirements.txt
```

(Use a virtual environment if you like: `python -m venv venv && source venv/bin/activate`.)

## 2. Train the model

```bash
python train.py --epochs 10 --batch-size 64 --lr 1e-3
```

- MNIST (60k train / 10k test images) downloads automatically into `./data/` the first time.
- The best-performing checkpoint (by test accuracy) is saved to `digit_cnn.pth`.
- A plot of loss/accuracy over epochs is saved to `training_curve.png`.
- Typical result: **~99% test accuracy** within 10 epochs on CPU or GPU (GPU is much faster — a few seconds/epoch vs. ~30-60s/epoch on CPU).

## 3. Run predictions

**On a batch of MNIST test images (sanity check):**
```bash
python predict.py --sample-test --weights digit_cnn.pth
```
Saves an annotated grid to `predictions.png` (green = correct, red = wrong).

**On your own image of a handwritten digit** (photo or scan of a digit on paper, or a drawing in any image editor):
```bash
python predict.py --image path/to/your_digit.png --weights digit_cnn.pth
```
Prints the predicted digit and a confidence breakdown for all 10 classes.
The script auto-handles resizing and inverts colors if needed, but for best
results use a reasonably centered, single digit with good contrast.

## 4. Draw-and-predict GUI (optional, desktop)

```bash
python draw_app.py --weights digit_cnn.pth
```
Opens a small window — draw a digit with your mouse, click **Predict**.
Requires a display (won't run over a plain SSH session).

## 5. Web frontend (browser, live predictions)

A small Flask app (`app.py`) serves a canvas-based UI (`templates/index.html`,
`static/style.css`, `static/script.js`) — draw a digit in the browser and it
predicts as you draw, no page reload.

```bash
python app.py --weights digit_cnn.pth --port 5000
```

Then open **http://127.0.0.1:5000** in your browser. Draw a digit; the model
predicts automatically ~120ms after you lift the pen, showing the predicted
digit plus a full probability breakdown for all 10 classes.

Files:
- `app.py` — Flask server: loads `digit_cnn.pth` once at startup, exposes `POST /predict`
  (accepts a base64 PNG data URL, returns `{prediction, confidence, probabilities}`)
- `templates/index.html` — page structure
- `static/style.css` — styling
- `static/script.js` — canvas drawing + fetch calls to `/predict`

To deploy this beyond your own machine, run it behind a production WSGI
server (e.g. `gunicorn app:app`) rather than Flask's built-in dev server.

## How it works

- **Data:** MNIST — 28x28 grayscale images of handwritten digits 0-9.
- **Model:** 2 convolutional layers → max pooling → dropout → 2 fully connected
  layers → 10-class output (see `model.py` for exact shapes).
- **Training:** Adam optimizer, cross-entropy loss, a step learning-rate
  scheduler, dropout for regularization.
- **Normalization:** inputs are normalized using MNIST's known mean/std
  (0.1307 / 0.3081), matching what the model was trained on — `predict.py`
  and `draw_app.py` apply the same normalization to any new image.

## Tips for improving accuracy further

- Add data augmentation (small rotations/translations) via `torchvision.transforms` in `train.py`.
- Try a deeper architecture or batch normalization.
- Train longer with a lower learning rate, or use a cosine LR schedule.
- Ensemble multiple trained models and average their predicted probabilities.
