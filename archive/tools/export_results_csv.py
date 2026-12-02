"""Export training results to publication-ready CSV."""
import pandas as pd
import argparse
from pathlib import Path
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


def export_training_results(run_dir, output_file="results.csv"):
    """Export comprehensive training metrics to CSV for paper figures."""
    tb_dir = Path(run_dir) / "tensorboard"

    # Find event file
    event_files = list(tb_dir.rglob("events.out.tfevents.*"))
    if not event_files:
        print(f"No TensorBoard events found in {tb_dir}")
        return

    # Load TensorBoard data
    event_acc = EventAccumulator(str(event_files[0]))
    event_acc.Reload()

    # Extract metrics
    data = []
    metrics = {
        'curriculum/stage': 'stage',
        'curriculum/success_rate': 'success_rate',
        'env/distance_to_cube': 'distance',
        'env/alignment': 'alignment',
        'rollout/ep_rew_mean': 'reward_mean'
    }

    for tb_metric, col_name in metrics.items():
        if tb_metric in event_acc.Tags()['scalars']:
            for event in event_acc.Scalars(tb_metric):
                data.append({
                    'timestep': event.step,
                    'metric': col_name,
                    'value': event.value
                })

    # Convert to wide format
    df = pd.DataFrame(data)
    df_wide = df.pivot(index='timestep', columns='metric', values='value')
    df_wide = df_wide.reset_index()

    # Save
    df_wide.to_csv(output_file, index=False, float_format='%.4f')
    print(f"✓ Exported {len(df_wide)} timesteps to {output_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", help="Training run directory")
    parser.add_argument("--output", default="results.csv", help="Output CSV file")
    args = parser.parse_args()

    export_training_results(args.run_dir, args.output)
