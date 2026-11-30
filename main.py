"""Water Bath Temperature Control System - Main Application Entrypoint.

This CLI provides a unified interface to run simulations, execute tests,
and generate engineering analysis artifacts for Part A.
"""

import argparse
import sys
from pathlib import Path

# Ensure 'src' is discoverable
ROOT_DIR = Path(__file__).resolve().parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


def run_stage1() -> None:
    """Execute Stage 1: Open-loop simulation and verification."""
    from scripts.simulate_open_loop import run_open_loop_demonstration
    run_open_loop_demonstration()


def run_stage4() -> None:
    """Execute Stage 4: Hysteresis ON/OFF controller demonstration."""
    from scripts.simulate_on_off_control import run_on_off_demonstration
    run_on_off_demonstration()


def run_stage5() -> None:
    """Execute Stage 5: Discrete PID controller demonstration."""
    from scripts.simulate_pid_control import run_pid_demonstration
    run_pid_demonstration()


def run_stage6() -> None:
    """Execute Stage 6: Systematic PID tuning and performance evaluation."""
    from scripts.tune_and_evaluate_pid import run_pid_tuning_analysis
    run_pid_tuning_analysis()


def run_stage7() -> None:
    """Execute Stage 7: Head-to-head ON/OFF vs PID comparison & disturbances."""
    from scripts.compare_controllers import run_controller_comparison
    run_controller_comparison()


def run_tests() -> int:
    """Execute the Pytest automated test suite."""
    import pytest
    print("\nRunning Water Bath Thermal Model automated test suite via pytest...\n")
    return pytest.main(["-v", "tests"])


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Water Bath Temperature Control System (Simulation & Control Suite)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""Examples:
  python main.py --stage 1       # Run open-loop thermal simulation
  python main.py --test          # Run automated pytest verification suite
  python main.py --all           # Run current simulations and tests
""",
    )
    parser.add_argument(
        "--stage",
        type=int,
        choices=[1, 2, 4, 5, 6, 7],
        help="Run simulation for a specific stage (1: Open-loop, 2: Tests, 4: ON/OFF, 5: PID, 6: PID Tuning, 7: Comparison)",
    )
    parser.add_argument(
        "--test",
        action="store_true",
        help="Run the automated test suite",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Run all available stage simulations and verification tests",
    )

    args = parser.parse_args()

    # Default action if no arguments provided: print help and run stage 1 demonstration
    if len(sys.argv) == 1:
        print("Water Bath Temperature Control System - College Project Part A")
        print("No arguments provided. Executing Stage 1 demonstration by default.")
        print("Use 'python main.py --help' to see all available execution modes.\n")
        run_stage1()
        return

    if args.test or args.stage == 2:
        exit_code = run_tests()
        sys.exit(exit_code)

    if args.stage == 1:
        run_stage1()
    elif args.stage == 4:
        run_stage4()
    elif args.stage == 5:
        run_stage5()
    elif args.stage == 6:
        run_stage6()
    elif args.stage == 7:
        run_stage7()

    if args.all:
        print("\n=== Executing All Available Stages & Tests ===")
        run_stage1()
        run_stage4()
        run_stage5()
        run_stage6()
        run_stage7()
        exit_code = run_tests()
        sys.exit(exit_code)


if __name__ == "__main__":
    main()
