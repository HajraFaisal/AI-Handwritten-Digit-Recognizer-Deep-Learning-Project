"""
A simple desktop app: draw a digit with your mouse and get a live
prediction from the trained model. Requires a display (won't work
over a headless SSH session without X forwarding).

Usage:
    python draw_app.py --weights digit_cnn.pth
"""

import argparse
import tkinter as tk

import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from torchvision import transforms

from model import DigitCNN

MNIST_MEAN, MNIST_STD = 0.1307, 0.3081
CANVAS_SIZE = 280  # 10x scale of 28x28, makes drawing easier
BRUSH_RADIUS = 10


class DigitApp:
    def __init__(self, root, model, device):
        self.model = model
        self.device = device
        self.root = root
        root.title("Draw a Digit")

        self.canvas = tk.Canvas(root, width=CANVAS_SIZE, height=CANVAS_SIZE, bg="black")
        self.canvas.grid(row=0, column=0, columnspan=2, padx=10, pady=10)
        self.canvas.bind("<B1-Motion>", self.paint)

        # PIL image mirrors the canvas so we can feed it to the model
        self.image = Image.new("L", (CANVAS_SIZE, CANVAS_SIZE), color=0)
        self.draw = ImageDraw.Draw(self.image)

        self.pred_label = tk.Label(root, text="Draw a digit (0-9)", font=("Helvetica", 20))
        self.pred_label.grid(row=1, column=0, columnspan=2, pady=(0, 10))

        clear_btn = tk.Button(root, text="Clear", command=self.clear)
        clear_btn.grid(row=2, column=0, pady=(0, 10))

        predict_btn = tk.Button(root, text="Predict", command=self.predict)
        predict_btn.grid(row=2, column=1, pady=(0, 10))

        self.transform = transforms.Compose(
            [transforms.ToTensor(), transforms.Normalize((MNIST_MEAN,), (MNIST_STD,))]
        )

    def paint(self, event):
        x, y = event.x, event.y
        r = BRUSH_RADIUS
        self.canvas.create_oval(x - r, y - r, x + r, y + r, fill="white", outline="white")
        self.draw.ellipse([x - r, y - r, x + r, y + r], fill=255)

    def clear(self):
        self.canvas.delete("all")
        self.image = Image.new("L", (CANVAS_SIZE, CANVAS_SIZE), color=0)
        self.draw = ImageDraw.Draw(self.image)
        self.pred_label.config(text="Draw a digit (0-9)")

    @torch.no_grad()
    def predict(self):
        small = self.image.resize((28, 28), Image.LANCZOS)
        tensor = self.transform(small).unsqueeze(0).to(self.device)
        logits = self.model(tensor)
        probs = F.softmax(logits, dim=1).squeeze(0)
        pred = probs.argmax().item()
        confidence = probs[pred].item()
        self.pred_label.config(text=f"Prediction: {pred}  ({confidence:.1%} confident)")


def main():
    parser = argparse.ArgumentParser(description="Draw-a-digit GUI")
    parser.add_argument("--weights", type=str, default="digit_cnn.pth")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DigitCNN().to(device)
    model.load_state_dict(torch.load(args.weights, map_location=device))
    model.eval()

    root = tk.Tk()
    DigitApp(root, model, device)
    root.mainloop()


if __name__ == "__main__":
    main()
