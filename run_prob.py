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
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='./src/LDM4TS/prob/configs/ldm4ts.yml', help='Path to the config file')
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
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    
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
                run_experiment(dataset, pred_len, config, device, args.batch_size, args.epochs, results_dir)
    else:
        # Run for a specific dataset and prediction length
        if args.dataset is None or args.pred_len is None:
            raise ValueError("Please specify a dataset and prediction length, or use --run_all")
        run_experiment(args.dataset, args.pred_len, config, device, args.batch_size, args.epochs, results_dir)

def run_experiment(dataset, pred_len, config, device, batch_size, epochs, results_dir):
    print(f"Running experiment for {dataset} with prediction length {pred_len}")
    
    # Get dataset-specific config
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
    print(f"CRPS: {results['crps']}")
    print(f"QICE: {results['qice']}")
    
    # Save results to file
    result_file = os.path.join(results_dir, f"{dataset}_pred{pred_len}_results.txt")
    with open(result_file, 'w') as f:
        for key, value in results.items():
            f.write(f"{key}: {value}\n")
    
    print(f"Results saved to {result_file}")

if __name__ == "__main__":
    main() 