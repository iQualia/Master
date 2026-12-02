"""Auto-document training configuration for reproducibility."""
import json
import torch
import platform
from datetime import datetime


def document_training_run(run_dir, args):
    """Generate comprehensive documentation of training configuration."""
    config = {
        'timestamp': datetime.now().isoformat(),
        'run_name': args.run_name,
        'total_timesteps': args.total_timesteps,
        'hyperparameters': {
            'algorithm': 'SAC',
            'learning_rate': args.learning_rate,
            'buffer_size': args.buffer_size,
            'batch_size': args.batch_size,
            'gamma': 0.99,
            'tau': 0.005,
            'n_parallel_envs': args.n_envs,
        },
        'curriculum': {
            'enabled': not args.baseline,
            'min_episodes_per_stage': {1: 300, 2: 400, 3: 500, 4: 600, 5: None},
            'success_thresholds': {1: 0.70, 2: 0.60, 3: 0.50, 4: 0.40, 5: 0.35}
        },
        'system': {
            'platform': platform.platform(),
            'python_version': platform.python_version(),
            'pytorch_version': torch.__version__,
            'cuda_available': torch.cuda.is_available(),
            'gpu_name': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            'gpu_memory_gb': torch.cuda.get_device_properties(0).total_memory / 1e9 if torch.cuda.is_available() else None,
        }
    }

    # Save JSON
    with open(f"{run_dir}/training_config.json", 'w') as f:
        json.dump(config, f, indent=2)

    # Save Markdown for paper
    with open(f"{run_dir}/TRAINING_DETAILS.md", 'w') as f:
        f.write("# Training Configuration\n\n")
        f.write(f"**Run**: {args.run_name}\n")
        f.write(f"**Date**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        f.write("## Hyperparameters\n")
        f.write(f"- Algorithm: SAC\n")
        f.write(f"- Learning Rate: {args.learning_rate}\n")
        f.write(f"- Buffer Size: {args.buffer_size:,}\n")
        f.write(f"- Batch Size: {args.batch_size}\n\n")
        f.write("## System\n")
        f.write(f"- GPU: {config['system']['gpu_name']}\n")
        f.write(f"- VRAM: {config['system']['gpu_memory_gb']:.1f} GB\n")

    print(f"✓ Documented: {run_dir}/training_config.json")
