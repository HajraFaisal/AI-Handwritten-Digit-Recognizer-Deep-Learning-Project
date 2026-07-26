"""
Run inference with a trained DigitCNN model.

Usage:
    # Predict a single custom image (PNG/JPG of a handwritten digit)
    python predict.py --image my_digit.png --weights digit_cnn.pth

    # Show predictions on a random batch from the MNIST test set,
    # saved as an annotated grid image (predictions.png)
    python predict.py --sample-test --weights digit_cnn.pth
"""

import argparse

import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from torchvision import datasets, transforms

from model import DigitCNN

MNIST_MEAN, MNIST_STD = 0.1307, 0.3081


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_model(weights_path: str, device: torch.device) -> DigitCNN:
    model = DigitCNN().to(device)
    state = torch.load(weights_path, map_location=device)
    model.load_state_dict(state)
    model.eval()
    return model


def preprocess_custom_image(image_path: str) -> torch.Tensor:
    """
    Loads an arbitrary image of a handwritten digit and converts it to the
    28x28 normalized tensor format the model expects.

    Assumes: dark digit on a light background (like a photo of pen on paper).
    If your image already has a white digit on black background (MNIST style),
    the auto-invert step below handles both cases reasonably well.
    """
    img = Image.open(image_path).convert("L")  # grayscale

    # Heuristic: MNIST digits are white-on-black. If the image looks like
    # a black digit on a white background (mean pixel value is high/bright),
    # invert it so it matches the training distribution.
    if sum(img.getdata()) / (img.width * img.height) > 127:
        img = ImageOps.invert(img)

    # Pad to square, then resize to 28x28 (MNIST size)
    w, h = img.size
    side = max(w, h)
    padded = Image.new("L", (side, side), color=0)
    padded.paste(img, ((side - w) // 2, (side - h) // 2))
    img = padded.resize((28, 28), Image.LANCZOS)

    transform = transforms.Compose(
        [transforms.ToTensor(), transforms.Normalize((MNIST_MEAN,), (MNIST_STD,))]
    )
    tensor = transform(img).unsqueeze(0)  # add batch dimension -> [1, 1, 28, 28]
    return tensor


def predict_image(model, device, image_path: str):
    tensor = preprocess_custom_image(image_path).to(device)
    with torch.no_grad():
        logits = model(tensor)
        probs = F.softmax(logits, dim=1).squeeze(0)
        pred = probs.argmax().item()

    print(f"\nPrediction for {image_path}: {pred}")
    print("Class probabilities:")
    for digit, p in enumerate(probs.tolist()):
        bar = "#" * int(p * 40)
        print(f"  {digit}: {p:5.1%} {bar}")


@torch.no_grad()
def sample_test_predictions(model, device, n: int = 16, out_path: str = "predictions.png"):
    import matplotlib.pyplot as plt

    transform = transforms.Compose(
        [transforms.ToTensor(), transforms.Normalize((MNIST_MEAN,), (MNIST_STD,))]
    )
    test_ds = datasets.MNIST("./data", train=False, download=True, transform=transform)

    indices = torch.randperm(len(test_ds))[:n]
    images = torch.stack([test_ds[i][0] for i in indices]).to(device)
    labels = [test_ds[i][1] for i in indices]

    logits = model(images)
    preds = logits.argmax(dim=1).cpu().tolist()

    cols = 4
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2, rows * 2))
    axes = axes.flatten()

    for i in range(n):
        img = images[i].cpu().squeeze(0) * MNIST_STD + MNIST_MEAN  # unnormalize
        axes[i].imshow(img, cmap="gray")
        correct = preds[i] == labels[i]
        color = "green" if correct else "red"
        axes[i].set_title(f"pred: {preds[i]} (true: {labels[i]})", color=color, fontsize=9)
        axes[i].axis("off")

    for i in range(n, len(axes)):
        axes[i].axis("off")

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    print(f"Saved {out_path}")


def main():
    parser = argparse.ArgumentParser(description="Run digit predictions with a trained model")
    parser.add_argument("--weights", type=str, default="digit_cnn.pth")
    parser.add_argument("--image", type=str, help="Path to a custom digit image")
    parser.add_argument(
        "--sample-test", action="store_true", help="Predict a random batch from MNIST test set"
    )
    parser.add_argument("--n", type=int, default=16, help="Number of test samples to show")
    args = parser.parse_args()

    device = get_device()
    model = load_model(args.weights, device)

    if args.image:
        predict_image(model, device, args.image)
    elif args.sample_test:
        sample_test_predictions(model, device, n=args.n)
    else:
        print("Specify --image <path> or --sample-test. Run with -h for help.")


if __name__ == "__main__":
    main()
