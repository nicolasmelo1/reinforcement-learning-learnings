from rll.taxi import run as run_taxi, train_with_hyperparameters as train_taxi
from rll.mountain_car_sarsa import (
    train_with_hyperparameters as train_mountain_car_sarsa,
    run as run_mountain_car_sarsa,
    check_success_rate as check_success_rate_mountain_car_sarsa,
)
from rll.cart_pole.train import train as train_cart_pole
from rll.cart_pole.network import train as train_cart_pole_network, run as run_cart_pole
import argparse


def main():
    argparser = argparse.ArgumentParser()
    argparser.add_argument("project", type=str, help="project name")
    argparser.add_argument("trainOrRun", type=str, help="train or run the project")
    argparser.add_argument(
        "model", type=str, nargs="?", default=None, help="model path"
    )

    args = argparser.parse_args()

    if args.project == "taxi":
        if args.trainOrRun == "train":
            train_taxi()
        elif args.trainOrRun == "run":
            if not args.model:
                argparser.error("model is required")
            run_taxi(args.model)

    elif args.project == "mountain_car":
        if args.trainOrRun == "train":
            train_mountain_car_sarsa()
        elif args.trainOrRun == "run":
            run_mountain_car_sarsa(args.model)
        elif args.trainOrRun == "check_success_rate":
            check_success_rate_mountain_car_sarsa()

    elif args.project == "cart_pole":
        if args.trainOrRun == "train":
            train_cart_pole()
        if args.trainOrRun == "train_network":
            train_cart_pole_network()
        if args.trainOrRun == "run":
            run_cart_pole()


if __name__ == "__main__":
    main()
