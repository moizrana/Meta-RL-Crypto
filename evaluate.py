"""
Evaluation script for Meta-RL-Crypto
"""
import os
import numpy as np
import torch
import matplotlib.pyplot as plt
import json
import glob
from typing import Dict

from src.utils import download_crypto_data, preprocess_data, split_data
from src.environment import CryptoTradingEnv
from src.agent import MetaRLCryptoAgent


def calculate_sharpe_ratio(returns: np.ndarray) -> float:
    """Calculate Sharpe ratio"""
    if len(returns) == 0 or returns.std() == 0:
        return 0.0
    return np.mean(returns) / (returns.std() + 1e-8) * np.sqrt(252)


def calculate_max_drawdown(portfolio_values: np.ndarray) -> float:
    """Calculate maximum drawdown"""
    peak = np.maximum.accumulate(portfolio_values)
    drawdown = (portfolio_values - peak) / peak
    return np.min(drawdown)


def evaluate_model(model_path: str, test_features: np.ndarray, 
                   test_returns: np.ndarray, input_dim: int, 
                   lookback: int, device: str = 'cpu') -> Dict:
    """
    Evaluate a trained model
    
    Args:
        model_path: Path to saved model
        test_features: Test features
        test_returns: Test returns
        input_dim: Input dimension
        lookback: Lookback window
        device: Device to run on
    
    Returns:
        Dictionary with evaluation metrics
    """
    # Initialize agent
    agent = MetaRLCryptoAgent(
        input_dim=input_dim,
        lookback=lookback,
        device=device
    )
    
    # Load model
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    agent.actor.load_state_dict(checkpoint['actor'])
    agent.judge.load_state_dict(checkpoint['judge'])
    agent.meta_judge.load_state_dict(checkpoint['meta_judge'])
    
    # Create test environment
    test_env = CryptoTradingEnv(test_features, test_returns, initial_balance=10000.0)
    state = test_env.reset()
    done = False
    
    actions_taken = []
    rewards_received = []
    
    agent.actor.eval()
    agent.judge.eval()
    agent.meta_judge.eval()
    
    with torch.no_grad():
        while not done:
            action, _, _ = agent.select_action(state, training=False)
            state, reward, done, info = test_env.step(action)
            
            actions_taken.append(action)
            rewards_received.append(reward)
    
    # Calculate metrics
    portfolio_return = test_env.get_portfolio_return()
    sharpe_ratio = calculate_sharpe_ratio(np.array(rewards_received))
    max_drawdown = calculate_max_drawdown(np.array(test_env.portfolio_history))
    
    # Action distribution
    action_dist = {
        0: actions_taken.count(0) / len(actions_taken),
        1: actions_taken.count(1) / len(actions_taken),
        2: actions_taken.count(2) / len(actions_taken)
    }
    
    return {
        'portfolio_return': portfolio_return,
        'sharpe_ratio': sharpe_ratio,
        'max_drawdown': max_drawdown,
        'final_portfolio_value': test_env.portfolio_value,
        'action_distribution': action_dist,
        'portfolio_history': test_env.portfolio_history,
        'actions': actions_taken,
        'rewards': rewards_received
    }


def compare_with_baselines(test_features: np.ndarray, test_returns: np.ndarray):
    """
    Compare with simple baselines
    
    Args:
        test_features: Test features
        test_returns: Test returns
    """
    baselines = {}
    
    # Buy and Hold
    buy_hold_env = CryptoTradingEnv(test_features, test_returns, initial_balance=10000.0)
    state = buy_hold_env.reset()
    done = False
    while not done:
        state, _, done, _ = buy_hold_env.step(1)  # Always buy
    baselines['Buy and Hold'] = {
        'return': buy_hold_env.get_portfolio_return(),
        'portfolio_history': buy_hold_env.portfolio_history
    }
    
    # Random
    np.random.seed(42)
    random_env = CryptoTradingEnv(test_features, test_returns, initial_balance=10000.0)
    state = random_env.reset()
    done = False
    while not done:
        action = np.random.randint(0, 3)
        state, _, done, _ = random_env.step(action)
    baselines['Random'] = {
        'return': random_env.get_portfolio_return(),
        'portfolio_history': random_env.portfolio_history
    }
    
    return baselines


def main():
    """Main evaluation function"""
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    # Load data
    print("Loading data...")
    df = download_crypto_data(symbol="BTC-USD", period="2y")
    
    lookback = 30
    features, returns = preprocess_data(df, lookback=lookback)
    
    # Split data
    _, _, _, _, test_features, test_returns = split_data(
        features, returns, train_ratio=0.7, val_ratio=0.15
    )
    
    input_dim = features.shape[-1]
    
    # Find latest model
    model_paths = glob.glob('results/training_*/best_model.pth')
    if not model_paths:
        print("No trained model found. Please run train.py first.")
        return
    
    latest_model = max(model_paths, key=os.path.getctime)
    print(f"Evaluating model: {latest_model}")
    
    # Evaluate model
    results = evaluate_model(
        latest_model, test_features, test_returns,
        input_dim, lookback, device
    )
    
    # Compare with baselines
    baselines = compare_with_baselines(test_features, test_returns)
    
    # Print results
    print("\n" + "=" * 50)
    print("Evaluation Results")
    print("=" * 50)
    print(f"Meta-RL-Crypto:")
    print(f"  Portfolio Return: {results['portfolio_return']:.4f}")
    print(f"  Sharpe Ratio: {results['sharpe_ratio']:.4f}")
    print(f"  Max Drawdown: {results['max_drawdown']:.4f}")
    print(f"  Final Value: ${results['final_portfolio_value']:.2f}")
    print(f"\nAction Distribution:")
    print(f"  Hold: {results['action_distribution'][0]:.2%}")
    print(f"  Buy: {results['action_distribution'][1]:.2%}")
    print(f"  Sell: {results['action_distribution'][2]:.2%}")
    
    print(f"\nBaselines:")
    for name, metrics in baselines.items():
        print(f"  {name}: {metrics['return']:.4f}")
    
    # Plot comparison
    fig, axes = plt.subplots(2, 1, figsize=(12, 10))
    
    # Portfolio value comparison
    axes[0].plot(results['portfolio_history'], label='Meta-RL-Crypto', linewidth=2)
    for name, metrics in baselines.items():
        axes[0].plot(metrics['portfolio_history'], label=name, alpha=0.7)
    axes[0].set_xlabel('Time Step')
    axes[0].set_ylabel('Portfolio Value ($)')
    axes[0].set_title('Portfolio Value Comparison')
    axes[0].legend()
    axes[0].grid(True)
    
    # Action distribution
    actions = ['Hold', 'Buy', 'Sell']
    values = [results['action_distribution'][i] for i in range(3)]
    axes[1].bar(actions, values)
    axes[1].set_ylabel('Frequency')
    axes[1].set_title('Action Distribution')
    axes[1].grid(True, axis='y')
    
    plt.tight_layout()
    
    # Save plot
    results_dir = os.path.dirname(latest_model)
    plt.savefig(os.path.join(results_dir, 'evaluation_results.png'), dpi=300, bbox_inches='tight')
    print(f"\nEvaluation plot saved to {results_dir}/evaluation_results.png")
    
    # Save evaluation results
    eval_results = {
        'meta_rl_crypto': {
            'portfolio_return': float(results['portfolio_return']),
            'sharpe_ratio': float(results['sharpe_ratio']),
            'max_drawdown': float(results['max_drawdown']),
            'final_value': float(results['final_portfolio_value'])
        },
        'baselines': {k: {'return': float(v['return'])} for k, v in baselines.items()}
    }
    
    with open(os.path.join(results_dir, 'evaluation_results.json'), 'w') as f:
        json.dump(eval_results, f, indent=2)


if __name__ == "__main__":
    main()

