"""
Command line training entrypoint for the CNN from scratch project.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from cnn_from_scratch import CNNClassifier, load_image_folder, train_test_split
from cnn_from_scratch.metrics import confusion_matrix


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        required=True,
        help="Path to dataset arranged as data_dir/class_name/image.*",
    )
    parser.add_argument("--epochs", type=int, default=10, help="Number of training epochs.")
    parser.add_argument("--batch-size", type=int, default=64, help="Mini-batch size.")
    parser.add_argument("--learning-rate", type=float, default=0.003, help="Optimizer learning rate.")
    parser.add_argument("--image-size", type=int, nargs=2, default=(28, 28))
    parser.add_argument(
        "--to-grayscale",
        action="store_true",
        help="Load images as single-channel grayscale.",
    )
    parser.add_argument(
        "--limit-per-class",
        type=int,
        default=None,
        help="Optional cap on images loaded per class.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("runs"),
        help="Directory where training curves will be saved.",
    )
    parser.add_argument(
        "--train-split",
        type=float,
        default=0.8,
        help="Fraction of dataset to use for training.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility.",
    )
    parser.add_argument(
        "--no-plot",
        action="store_true",
        help="Disable plotting of learning curves.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    np.random.seed(args.seed)

    images, labels, class_names = load_image_folder(
        args.data_dir,
        image_size=tuple(args.image_size),
        limit_per_class=args.limit_per_class,
        to_grayscale=args.to_grayscale,
    )
    x_train, x_val, y_train, y_val = train_test_split(images, labels, train_ratio=args.train_split, seed=args.seed)

    model = CNNClassifier(
        input_dim=args.image_size[0],
        input_channels=images.shape[1],
        conv_filter_sizes=(3, 3),
        conv_num_filters=(16, 32),
        conv_strides=(1, 1),
        conv_paddings=(1, 1),
        pool_sizes=(2, 2),
        conv_activations=("relu", "relu"),
        mlp_hidden_layers=(64, len(class_names)),
        mlp_activations=("relu", "softmax"),
        learning_rate=args.learning_rate,
    )

    history = model.train(
        x_train,
        y_train,
        x_val,
        y_val,
        epochs=args.epochs,
        batch_size=args.batch_size,
    )

    val_probs = model.forward(x_val)
    val_preds = np.argmax(val_probs, axis=1)
    accuracy = np.mean(val_preds == y_val)
    for epoch_idx, (tr_l, tr_a, va_l, va_a) in enumerate(
        zip(
            history.train_loss,
            history.train_accuracy,
            history.val_loss,
            history.val_accuracy,
            strict=True,
        ),
        start=1,
    ):
        print(
            f"Epoch {epoch_idx:02d}/{args.epochs} | "
            f"train_loss={tr_l:.4f} train_acc={tr_a * 100:.2f}% | "
            f"val_loss={va_l:.4f} val_acc={va_a * 100:.2f}%"
        )
    print(f"Validation accuracy: {accuracy * 100:.2f}%")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    if not args.no_plot:
        epochs_axis = range(1, len(history.train_loss) + 1)
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
        ax1.plot(epochs_axis, history.train_loss, marker="o", label="Train Loss")
        ax1.plot(epochs_axis, history.val_loss, marker="s", label="Val Loss")
        ax1.set_title("Cross-Entropy Loss")
        ax1.set_xlabel("Epoch")
        ax1.set_ylabel("Loss")
        ax1.grid(alpha=0.3)
        ax1.legend()

        ax2.plot(epochs_axis, [a * 100 for a in history.train_accuracy], marker="o", label="Train Acc")
        ax2.plot(epochs_axis, [a * 100 for a in history.val_accuracy], marker="s", label="Val Acc")
        ax2.set_title("Classification Accuracy")
        ax2.set_xlabel("Epoch")
        ax2.set_ylabel("Accuracy (%)")
        ax2.set_ylim(0, 105)
        ax2.grid(alpha=0.3)
        ax2.legend()

        fig.suptitle(f"Training Curves (Final Val Acc: {accuracy * 100:.2f}%)", fontweight="bold")
        fig.tight_layout()
        fig.savefig(args.output_dir / "loss_curve.png", dpi=200)
        plt.close(fig)

        cm = confusion_matrix(val_preds, y_val, num_classes=len(class_names))
        fig_cm, ax_cm = plt.subplots(figsize=(6.5, 5.5))
        im = ax_cm.imshow(cm, cmap="Blues")
        fig_cm.colorbar(im, ax=ax_cm, fraction=0.046, pad=0.04)
        ax_cm.set_xticks(range(len(class_names)), labels=class_names, rotation=30, ha="right")
        ax_cm.set_yticks(range(len(class_names)), labels=class_names)
        ax_cm.set_xlabel("Predicted Label")
        ax_cm.set_ylabel("True Label")
        ax_cm.set_title(f"Validation Confusion Matrix (Acc: {accuracy * 100:.2f}%)")
        threshold = cm.max() / 2.0 if cm.size else 0.0
        for row in range(cm.shape[0]):
            for col in range(cm.shape[1]):
                color = "white" if cm[row, col] > threshold else "black"
                ax_cm.text(col, row, str(cm[row, col]), ha="center", va="center", color=color)
        fig_cm.tight_layout()
        fig_cm.savefig(args.output_dir / "confusion_matrix.png", dpi=200)
        plt.close(fig_cm)

        num_samples = min(20, len(x_val))
        rows, cols = 4, 5
        fig_sp, axes = plt.subplots(rows, cols, figsize=(10, 8))
        for idx, ax in enumerate(axes.flat):
            if idx < num_samples:
                img = x_val[idx]
                if img.shape[0] == 1:
                    ax.imshow(img[0], cmap="gray")
                else:
                    ax.imshow(np.transpose(img, (1, 2, 0)))
                true_name = class_names[int(y_val[idx])]
                pred_name = class_names[int(val_preds[idx])]
                conf = float(val_probs[idx, int(val_preds[idx])] * 100.0)
                ok = val_preds[idx] == y_val[idx]
                ax.set_title(
                    f"T:{true_name} P:{pred_name} ({conf:.0f}%)",
                    fontsize=8.5,
                    color="green" if ok else "red",
                )
            ax.axis("off")
        fig_sp.suptitle("Sample Validation Predictions", fontweight="bold")
        fig_sp.tight_layout()
        fig_sp.savefig(args.output_dir / "sample_predictions.png", dpi=200)
        plt.close(fig_sp)


if __name__ == "__main__":
    main()

