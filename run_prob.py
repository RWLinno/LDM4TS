import argparse
import os
import yaml
import torch
import numpy as np
import random
from src.LDM4TS.prob.exp.LDM4TS import LDM4TSForecast

DATASETS = ["ETTh1", "ETTh2", "ETTm1", "ETTm2", "Traffic", "Electricity"]
PREDICTION_LENGTHS = [96, 192, 336, 720]  # Various forecasting horizons

def set_seed(seed):
    """Set random seed for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def main():
    """Main function to run probabilistic forecasting experiments."""
    parser = argparse.ArgumentParser(description="Run LDM4TS probabilistic forecasting experiments")
    parser.add_argument('--config', type=str, default='./src/LDM4TS/prob/configs/ldm4ts.yml', 
                       help='Path to the config file')
    parser.add_argument('--dataset', type=str, choices=DATASETS, help='Dataset to evaluate')
    parser.add_argument('--pred_len', type=int, choices=PREDICTION_LENGTHS, help='Prediction length')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--gpu', type=int, default=0, help='GPU ID')
    parser.add_argument('--batch_size', type=int, default=64, help='Batch size')
    parser.add_argument('--epochs', type=int, default=10, help='Number of epochs')
    parser.add_argument('--run_all', action='store_true', help='Run all datasets with all prediction lengths')
    
    args = parser.parse_args()
    
    # Set the device
    device = torch.device(f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load config
    try:
        with open(args.config, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)
    except FileNotFoundError:
        raise FileNotFoundError(f"Config file not found: {args.config}")
    except yaml.YAMLError as e:
        raise ValueError(f"Error parsing config file: {e}")
    
    # Set random seed
    set_seed(args.seed)
    
    # Create results directory
    results_dir = "prob_results/ldm4ts"
    os.makedirs(results_dir, exist_ok=True)
    
    # Run experiments
    if args.run_all:
        # Run for all datasets and prediction lengths
        for dataset in DATASETS:
            for pred_len in PREDICTION_LENGTHS:
                try:
                    run_experiment(dataset, pred_len, config, device, args.batch_size, args.epochs, results_dir)
                except Exception as e:
                    print(f"Error running experiment for {dataset} with pred_len {pred_len}: {e}")
                    continue
    else:
        # Run for a specific dataset and prediction length
        if args.dataset is None or args.pred_len is None:
            raise ValueError("Please specify a dataset and prediction length, or use --run_all")
        run_experiment(args.dataset, args.pred_len, config, device, args.batch_size, args.epochs, results_dir)

def run_experiment(dataset, pred_len, config, device, batch_size, epochs, results_dir):
    """
    Run a single experiment for the given dataset and prediction length.
    
    Args:
        dataset: Dataset name
        pred_len: Prediction length
        config: Configuration dictionary
        device: PyTorch device
        batch_size: Batch size for training
        epochs: Number of training epochs
        results_dir: Directory to save results
    """
    print(f"Running experiment for {dataset} with prediction length {pred_len}")
    
    # Get dataset-specific config
    if dataset not in config['datasets']:
        raise ValueError(f"Dataset {dataset} not found in config")
        
    dataset_config = config['datasets'][dataset]
    windows = dataset_config['windows']
    label_len = dataset_config.get('label_len', pred_len // 2)  
    
    # Create experiment instance
    experiment = LDM4TSForecast(
        # Model parameters
        beta_start=config['model']['beta_start'],
        beta_end=config['model']['beta_end'],
        timesteps=config['model']['timesteps'],
        image_size=config['model']['image_size'],
        latent_dim=config['model']['latent_dim'],
        use_window_normalization=config['model']['use_window_normalization'],
        num_samples=config['model']['num_samples'],
        
        # Training parameters
        windows=windows,
        pred_len=pred_len,
        label_len=label_len,
        batch_size=batch_size,
        epochs=epochs,
        scaler_type="StandardScaler",
        patience=config['training']['patience'],
        max_grad_norm=config['training']['max_grad_norm'],
        
        # Dataset parameters
        dataset_type=dataset,
        data_path="./dataset",
        loss_func_type="mse",
        
        # Other parameters
        device=device,
        save_dir=results_dir,
    )
    
    # Run experiment
    results = experiment.run(seed=42)
    
    # Print and save results
    print(f"Results for {dataset} with prediction length {pred_len}:")
    for key, value in results.items():
        print(f"{key}: {value:.6f}")
    
    # Save results to file
    result_file = os.path.join(results_dir, f"{dataset}_pred{pred_len}_results.txt")
    with open(result_file, 'w', encoding='utf-8') as f:
        f.write(f"Dataset: {dataset}\n")
        f.write(f"Prediction Length: {pred_len}\n")
        f.write(f"{'='*50}\n")
        for key, value in results.items():
            f.write(f"{key}: {value:.6f}\n")
    
    print(f"Results saved to {result_file}")

if __name__ == "__main__":
    main() 