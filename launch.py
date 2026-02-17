#!/usr/bin/env python3
"""Launch script for manipulation planning demonstrations."""

import sys
import argparse
import logging
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from demo import main as demo_main
from scripts.benchmark import main as benchmark_main


def main():
    """Main launch function."""
    parser = argparse.ArgumentParser(description="Manipulation Planning System")
    parser.add_argument(
        "mode", 
        choices=["demo", "benchmark", "test"], 
        help="Mode to run: demo, benchmark, or test"
    )
    parser.add_argument(
        "--verbose", "-v", 
        action="store_true", 
        help="Enable verbose logging"
    )
    
    args = parser.parse_args()
    
    # Set up logging
    level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    if args.mode == "demo":
        print("Starting Manipulation Planning Demo...")
        demo_main()
    elif args.mode == "benchmark":
        print("Starting Manipulation Planning Benchmark...")
        benchmark_main()
    elif args.mode == "test":
        print("Running tests...")
        import subprocess
        result = subprocess.run([sys.executable, "-m", "pytest", "tests/", "-v"])
        sys.exit(result.returncode)


if __name__ == "__main__":
    main()
