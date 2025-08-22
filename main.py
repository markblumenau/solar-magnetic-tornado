import argparse

from hydra import compose, initialize

from smtornado import scripts

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        prog="Main SMTornado script",
        description="Using this script you can train a neural network or to use a tained one to predict on data",
    )
    parser.add_argument(
        "task", type=str, help="train/predict, corresponding to the task you want to do"
    )
    parser.add_argument(
        "-cp",
        "--configpath",
        type=str,
        default="configs",
        help="Path to the config folder",
    )
    parser.add_argument(
        "-cn",
        "--configname",
        type=str,
        default=argparse.SUPPRESS,
        help="The name of the .yaml config.",
    )
    args = parser.parse_args()
    if args.task == "train":
        initialize(version_base=None, config_path=args.configpath, job_name="smtornado")
        cfg = compose(config_name=getattr(args, "configname", "train"))
        scripts.train(cfg)
    elif args.task == "predict":
        initialize(version_base=None, config_path=args.configpath, job_name="smtornado")
        cfg = compose(config_name=getattr(args, "configname", "predict"))
        scripts.predict(cfg)
    elif args.task == "evaluate":
        initialize(version_base=None, config_path=args.configpath, job_name="smtornado")
        cfg = compose(config_name=getattr(args, "configname", "evaluate"))
        scripts.evaluate(cfg)
    elif args.task == "compare":
        initialize(version_base=None, config_path=args.configpath, job_name="smtornado")
        cfg = compose(config_name=getattr(args, "configname", "compare"))
        scripts.compare(cfg)
