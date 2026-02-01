"""
Export LSTM model weights to JSON for TypeScript inference.

This script exports the trained PyTorch LSTM weights to a JSON format
that can be loaded and used for inference in TypeScript/JavaScript.

Enhanced v2: Supports bidirectional LSTM with attention mechanism.
"""

import json
import torch
import numpy as np
from pathlib import Path

# Import the model class
from train_lstm import LSTMModel, AttentionLayer


def export_model_to_json(model_path: Path, output_path: Path, train_years: str):
    """Export PyTorch model weights to JSON."""

    # Load model with enhanced architecture
    model = LSTMModel(
        seq_features=16,
        static_features=24,
        hidden_size=128,
        num_layers=2,
        dropout=0.2,
        bidirectional=True
    )
    model.load_state_dict(torch.load(model_path, weights_only=True))
    model.eval()

    # Extract weights
    weights = {}
    for name, param in model.named_parameters():
        weights[name] = param.detach().cpu().numpy().tolist()

    # Also extract batch normalization running stats (not parameters but needed)
    for name, buf in model.named_buffers():
        weights[name] = buf.detach().cpu().numpy().tolist()

    # Add model architecture info
    config = {
        'seq_features': 16,
        'static_features': 24,
        'hidden_size': 128,
        'num_layers': 2,
        'sequence_length': 18,
        'bidirectional': True,
        'has_attention': True,
        'train_years': train_years,
    }

    output = {
        'config': config,
        'weights': weights,
    }

    with open(output_path, 'w') as f:
        json.dump(output, f)

    print(f"Exported {model_path} -> {output_path}")
    print(f"  Config: {config}")
    print(f"  Weight keys: {list(weights.keys())}")

    # Print weight shapes
    for name, w in weights.items():
        arr = np.array(w)
        print(f"  {name}: {arr.shape}")


def main():
    models_dir = Path(__file__).parent / 'models'

    # Target output directory for the Next.js app
    # Navigate from models/ktc/ to thelab/src/app/api/ktc-predict
    nextjs_output_dir = Path(__file__).parent.parent.parent / 'thelab' / 'src' / 'app' / 'api' / 'ktc-predict'

    # Create the directory if it doesn't exist
    nextjs_output_dir.mkdir(parents=True, exist_ok=True)

    # Rolling window training years
    train_years_map = {
        2022: '2021',
        2023: '2021-2022',
        2024: '2021-2023',
        2025: '2021-2024',
    }

    # Export each year's model
    for year in [2022, 2023, 2024, 2025]:
        model_path = models_dir / f'lstm-{year}.pt'
        if model_path.exists():
            # Export to both models dir and Next.js api dir
            for output_dir in [models_dir, nextjs_output_dir]:
                output_path = output_dir / f'lstm-{year}-weights.json'
                export_model_to_json(model_path, output_path, train_years_map[year])
        else:
            print(f"Model not found: {model_path}")


if __name__ == '__main__':
    main()
