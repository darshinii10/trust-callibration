"""
Main application entry point for the Trust Calibration Environment.
Can be used to run different modes: API server, dashboard, training, evaluation.
"""

import argparse
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="Trust Calibration Environment")
    parser.add_argument(
        "mode",
        choices=["api", "dashboard", "train", "evaluate", "baseline"],
        help="Application mode to run"
    )
    parser.add_argument("--host", default="0.0.0.0", help="API server host")
    parser.add_argument("--port", default=8000, type=int, help="API server port")
    parser.add_argument("--episodes", default=2000, type=int, help="Training episodes")
    parser.add_argument("--difficulty", default="medium", choices=["easy", "medium", "hard"])
    parser.add_argument("--seed", default=42, type=int, help="Random seed")
    parser.add_argument("--model_path", default="outputs/best_model.pth", help="Model checkpoint path")
    
    args = parser.parse_args()
    
    if args.mode == "api":
        import uvicorn
        from api.server import app
        print(f"Starting API server on {args.host}:{args.port}")
        uvicorn.run(app, host=args.host, port=args.port)
    
    elif args.mode == "dashboard":
        import subprocess
        print("Launching Streamlit dashboard...")
        subprocess.run([sys.executable, "-m", "streamlit", "run", "dashboard/streamlit_app.py"])
    
    elif args.mode == "train":
        from training.train import main as train_main
        print(f"Starting training for {args.episodes} episodes...")
        train_main(episodes=args.episodes, difficulty=args.difficulty, seed=args.seed)
    
    elif args.mode == "evaluate":
        from training.evaluate import main as eval_main
        print(f"Evaluating model from {args.model_path}...")
        eval_main(model_path=args.model_path, episodes=100, seed=args.seed)
    
    elif args.mode == "baseline":
        from training.baseline import main as baseline_main
        print("Running baseline evaluation...")
        baseline_main(episodes=100, difficulty=args.difficulty, seed=args.seed)


if __name__ == "__main__":
    main()
