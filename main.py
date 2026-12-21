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


def run_stage4(setpoint: float = 60.0) -> None:
    """Execute Stage 4: Hysteresis ON/OFF controller demonstration."""
    from scripts.simulate_on_off_control import run_on_off_demonstration
    run_on_off_demonstration(setpoint=setpoint)


def run_stage5(setpoint: float = 60.0) -> None:
    """Execute Stage 5: Discrete PID controller demonstration."""
    from scripts.simulate_pid_control import run_pid_demonstration
    run_pid_demonstration(setpoint=setpoint)


def run_stage6(setpoint: float = 60.0) -> None:
    """Execute Stage 6: Systematic PID tuning and performance evaluation."""
    from scripts.tune_and_evaluate_pid import run_pid_tuning_analysis
    run_pid_tuning_analysis(setpoint=setpoint)


def run_stage7(setpoint: float = 60.0) -> None:
    """Execute Stage 7: Head-to-head ON/OFF vs PID comparison & disturbances."""
    from scripts.compare_controllers import run_controller_comparison
    run_controller_comparison(baseline_setpoint=setpoint)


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
  python main.py --stage 1               # Run open-loop thermal simulation
  python main.py --stage 5 --setpoint 75 # Run PID demo targeting 75°C
  python main.py --test                  # Run automated pytest verification suite
  python main.py --all                   # Run all simulations and tests
""",
    )
    parser.add_argument(
        "--stage",
        type=int,
        choices=[1, 2, 4, 5, 6, 7],
        help="Run simulation for a specific stage (1: Open-loop, 2: Tests, 4: ON/OFF, 5: PID, 6: PID Tuning, 7: Comparison)",
    )
    parser.add_argument(
        "--setpoint",
        type=float,
        default=60.0,
        help="Target temperature setpoint in °C (30–90°C) for closed-loop stages 4–7 (default: 60.0)",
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

    if not (30.0 <= args.setpoint <= 90.0):
        parser.error("--setpoint must be within the 30–90 °C operating range.")

    # Default action if no arguments provided: print help and run stage 1 demonstration
    if len(sys.argv) == 1:
        print("Water Bath Temperature Control System")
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
        run_stage4(setpoint=args.setpoint)
    elif args.stage == 5:
        run_stage5(setpoint=args.setpoint)
    elif args.stage == 6:
        run_stage6(setpoint=args.setpoint)
    elif args.stage == 7:
        run_stage7(setpoint=args.setpoint)

    if args.all:
        print("\n=== Executing All Available Stages & Tests ===")
        run_stage1()
        run_stage4(setpoint=args.setpoint)
        run_stage5(setpoint=args.setpoint)
        run_stage6(setpoint=args.setpoint)
        run_stage7(setpoint=args.setpoint)
        exit_code = run_tests()
        sys.exit(exit_code)


if __name__ == "__main__":
    main()
