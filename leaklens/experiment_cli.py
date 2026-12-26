"""Run built-in, fixed classifier recipes. No executable model files."""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from .experiments import contamination_curve, nested_impact
from .impact import impact


def recipe(name, seed):
    from sklearn.linear_model import LogisticRegression
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.tree import DecisionTreeClassifier

    if name == "tree":
        return DecisionTreeClassifier(random_state=seed), {"max_depth": [2, 5, None]}
    if name == "logistic":
        return make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=1000, random_state=seed)
        ), {"logisticregression__C": [0.1, 1, 10]}
    return make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=1)), {
        "kneighborsclassifier__n_neighbors": [1, 3, 5]
    }


def run(command):
    p = argparse.ArgumentParser(
        prog=f"leaklens {command}",
        description="Fit classifiers on disposable numeric development data. Keep final holdouts sealed.",
    )
    p.add_argument("data", type=Path)
    p.add_argument(
        "--features",
        nargs="+",
        required=True,
        help="Numeric predictors only, excluding metadata",
    )
    p.add_argument("--target", required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--html", type=Path, help="Write a self-contained HTML report")
    p.add_argument(
        "--model",
        choices=["tree", "logistic", "knn"],
        default="knn" if command == "contaminate" else "tree",
    )
    if command == "contaminate":
        p.add_argument("validation", type=Path)
        p.add_argument(
            "--levels",
            type=float,
            nargs="+",
            default=[0.1, 0.25, 0.5],
            help="Fractions of validation records copied into training",
        )
        p.add_argument("--repeats", type=int, default=5)
    else:
        p.add_argument("--group")
        p.add_argument("--timestamp")
    if command == "nested":
        p.add_argument("--inner", type=int, default=3)
        p.add_argument("--outer", type=int, default=5)
        p.add_argument(
            "--gap",
            type=int,
            default=0,
            help="Distinct timestamps omitted between training and evaluation",
        )
    if command == "impact":
        p.add_argument("--ablate", nargs="+", default=[])
        p.add_argument("--bootstrap", type=int, default=0)
        p.add_argument("--confidence", type=float, default=0.95)
        p.add_argument(
            "--permutations",
            type=int,
            default=0,
            help="Paired two-sided swap draws for an ablation",
        )
        p.add_argument(
            "--block-size", type=int, help="Distinct timestamps per resampling block"
        )
        p.add_argument("--test-size", type=float, default=0.25)
        p.add_argument(
            "--joint", action="store_true", help="Include future unseen entities"
        )
        p.add_argument(
            "--deduplicate",
            action="store_true",
            help="Remove training matches to the random validation features",
        )
    kwargs = vars(p.parse_args(sys.argv[2:]))
    name = kwargs.pop("model")
    html = kwargs.pop("html", None)
    input_data = kwargs["data"]
    try:
        model, grid = recipe(name, kwargs["seed"])
        group = kwargs.get("group")
        data = pd.read_csv(
            kwargs.pop("data"), dtype={group: "string"} if group else None
        )
        if command == "contaminate":
            result = contamination_curve(model, data, **kwargs)
        elif command == "nested":
            result = nested_impact(model, data, param_grid=grid, **kwargs)
        else:
            result = impact(model, data, **kwargs)
        result["model"] = name
        if html:
            output = html.resolve()
            inputs = [input_data.resolve()]
            if command == "contaminate":
                inputs.append(kwargs["validation"].resolve())
            if any(
                output == source
                or (output.exists() and source.exists() and output.samefile(source))
                for source in inputs
            ):
                raise ValueError("HTML output must be a separate file")
            from .experiment_report import experiment_html

            output.write_text(experiment_html(result), encoding="utf-8")
        print(json.dumps(result, allow_nan=False, indent=2))
    except ImportError:
        p.error("Install the probes extra for scikit-learn support.")
    except (ValueError, OSError, TypeError) as exc:
        p.error(str(exc))
    return 0
