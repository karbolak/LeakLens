"""Bounded, file-local provenance for Python ML workflows. No evaluation or imports."""

import ast
from dataclasses import dataclass, field, replace

Location = tuple[int | None, int]


@dataclass(eq=False)
class Value:
    """Aliases share an identity. Derived inputs can inherit a split or fitted transform."""

    kind: str = ""
    source: tuple[str, Location] | None = None
    holdout: Location | None = None
    fitted: tuple["Value", Location] | None = None
    prediction: str = ""
    training: Location | None = None
    parts: tuple["Value", ...] = ()
    warm: bool = False
    token: object = field(default_factory=object)
    boolean: bool | None = None
    columns: dict = field(default_factory=dict)
    statistic: tuple[object, Location] | None = None
    receiver: "Value|None" = None

    def sources(self):
        if self.source:
            yield self.source
        for info in self.columns.values():
            if info:
                yield info


SELECTORS = {
    "PCA",
    "TruncatedSVD",
    "RFE",
    "SelectKBest",
    "SelectPercentile",
    "SelectFromModel",
    "VarianceThreshold",
    "SelectFpr",
    "SelectFdr",
    "SelectFwe",
}
TRANSFORMS = {
    "StandardScaler",
    "MinMaxScaler",
    "RobustScaler",
    "SimpleImputer",
    "KNNImputer",
    "OneHotEncoder",
    "TfidfVectorizer",
    "PowerTransformer",
    "QuantileTransformer",
    "TargetEncoder",
    "CountVectorizer",
    "MaxAbsScaler",
    "OrdinalEncoder",
    "ColumnTransformer",
    "Pipeline",
}
TUNERS = {
    "GridSearchCV",
    "RandomizedSearchCV",
    "HalvingGridSearchCV",
    "HalvingRandomSearchCV",
}
CV = {
    "cross_val_score",
    "cross_validate",
    "cross_val_predict",
    "learning_curve",
    "validation_curve",
    "permutation_test_score",
}
METRICS = {
    "accuracy_score",
    "balanced_accuracy_score",
    "precision_score",
    "recall_score",
    "f1_score",
    "roc_auc_score",
    "average_precision_score",
    "confusion_matrix",
    "classification_report",
    "log_loss",
    "r2_score",
    "mean_absolute_error",
    "mean_squared_error",
}
ASYMMETRIC = METRICS - {
    "accuracy_score",
    "f1_score",
    "mean_squared_error",
    "mean_absolute_error",
}


def name(node):
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return ""


def literal(node):
    if isinstance(node, ast.Constant):
        return node.value
    if (
        isinstance(node, ast.UnaryOp)
        and isinstance(node.op, ast.USub)
        and isinstance(node.operand, ast.Constant)
        and isinstance(node.operand.value, (int, float))
    ):
        return -node.operand.value
    return None


class Reviewer(ast.NodeVisitor):
    def __init__(self, path, findings, rules):
        self.path = path
        self.findings = findings
        self.rules = rules
        self.cell = None
        self.aliases = {}
        self.env = {}
        self.helpers = {}
        self.stack = ()
        self.seen = set()
        self.budget = [2000]
        self.outer = set()

    def loc(self, node):
        return self.cell, node.lineno

    def flag(self, code, location, related=None):
        if (code, location) in self.seen:
            return
        self.seen.add((code, location))
        cell, line = location
        item = dict(
            file=self.path, cell=cell, line=line, code=code, action=self.rules[code]
        )
        if related and related != location:
            item["related"] = dict(cell=related[0], line=related[1])
        self.findings.append(item)

    def visit_ImportFrom(self, node):
        for alias in node.names:
            self.aliases[alias.asname or alias.name] = alias.name

    def child(self):
        scope = Reviewer(self.path, self.findings, self.rules)
        scope.cell = self.cell
        scope.seen = self.seen
        scope.aliases = self.aliases.copy()
        scope.helpers = self.helpers.copy()
        scope.stack = self.stack
        scope.budget = self.budget
        return scope

    def visit_FunctionDef(self, node):
        # Inspect definitions once, even when the caller lives outside this file.
        scope = self.child()
        for statement in node.body:
            scope.visit(statement)
        if isinstance(node, ast.FunctionDef) and not node.decorator_list:
            self.helpers[node.name] = (node, self.cell)

    visit_AsyncFunctionDef = visit_FunctionDef
    visit_ClassDef = visit_FunctionDef

    def helper(self, method, args, options):
        fn, cell = self.helpers[method]
        if fn in self.stack or len(self.stack) >= 6 or self.budget[0] <= 0:
            return Value()
        if not all(
            isinstance(
                s,
                (
                    ast.Expr,
                    ast.Assign,
                    ast.AnnAssign,
                    ast.Return,
                    ast.Import,
                    ast.ImportFrom,
                    ast.Pass,
                    ast.If,
                ),
            )
            for s in fn.body
        ):
            return Value()
        self.budget[0] -= 1
        scope = self.child()
        scope.cell = cell
        scope.stack += (fn,)
        params = fn.args.posonlyargs + fn.args.args
        scope.env = {var.arg: value for var, value in zip(params, args, strict=False)}
        scope.env.update({key: v for key, v in options.items() if key})
        return scope.helper_body(fn.body) or Value()

    def helper_body(self, statements):
        for statement in statements:
            if isinstance(statement, ast.If):
                choice = self.value(statement.test).boolean
                if choice is None:
                    return Value()
                result = self.helper_body(
                    statement.body if choice else statement.orelse
                )
                if result is not None:
                    return result
            elif isinstance(statement, ast.Return):
                return self.value(statement.value)
            elif isinstance(
                statement,
                (
                    ast.Expr,
                    ast.Assign,
                    ast.AnnAssign,
                    ast.Import,
                    ast.ImportFrom,
                    ast.Pass,
                ),
            ):
                self.visit(statement)
            else:
                return Value()
        return None

    def visit_Constant(self, node):
        return Value(boolean=node.value if isinstance(node.value, bool) else None)

    def visit_UnaryOp(self, node):
        value = self.value(node.operand)
        if isinstance(node.op, ast.Not) and value.boolean is not None:
            return Value(boolean=not value.boolean)
        return Value()

    def visit_If(self, node):
        choice = self.value(node.test).boolean
        if choice is not False:
            for stmt in node.body:
                self.visit(stmt)
        if choice is not True:
            for stmt in node.orelse:
                self.visit(stmt)

    def visit_For(self, node):
        previous = self.outer
        if isinstance(node.iter, ast.Call) and name(node.iter.func) == "split":
            self.outer = set(self.env.values())
        self.generic_visit(node)
        self.outer = previous

    def visit_Name(self, node):
        return self.env.setdefault(
            node.id, Value(kind=self.aliases.get(node.id, node.id))
        )

    def visit_Attribute(self, node):
        owner = self.value(node.value)
        if node.attr in ("values", "iloc", "loc"):
            return owner
        return Value(
            kind=node.attr, holdout=owner.holdout, source=owner.source, receiver=owner
        )

    def visit_Subscript(self, node):
        obj = self.value(node.value)
        self.visit(node.slice)
        idx = literal(node.slice)
        if (
            obj.parts
            and isinstance(idx, int)
            and -len(obj.parts) <= idx < len(obj.parts)
        ):
            return obj.parts[idx]
        fields = (
            [literal(e) for e in node.slice.elts]
            if isinstance(node.slice, ast.List)
            else [idx]
        )
        columns = (
            {k: obj.columns[k] for k in fields if k in obj.columns}
            if all(isinstance(k, str) for k in fields)
            else obj.columns.copy()
        )
        return replace(obj, token=object(), columns=columns)

    def visit_BinOp(self, node):
        left, right = self.value(node.left), self.value(node.right)
        source = left.source or right.source
        if (
            not source
            and isinstance(node.op, (ast.Sub, ast.Div))
            and right.statistic
            and right.statistic[0] is left.token
        ):
            source = ("pre_split_fit", right.statistic[1])
        return Value(source=source, holdout=left.holdout or right.holdout)

    def visit_Tuple(self, node):
        parts = tuple(self.value(x) for x in node.elts)
        return Value(
            parts=parts, holdout=next((x.holdout for x in parts if x.holdout), None)
        )

    visit_List = visit_Tuple

    def value(self, node):
        return (self.visit(node) if node is not None else None) or Value()

    def bind(self, target, value):
        if isinstance(target, ast.Name):
            self.env[target.id] = value
            self.helpers.pop(target.id, None)
            self.aliases.pop(target.id, None)
        elif isinstance(target, ast.Subscript) and isinstance(
            literal(target.slice), str
        ):
            obj = self.value(target.value)
            obj.columns[literal(target.slice)] = value.source
        elif isinstance(target, (ast.Tuple, ast.List)):
            for i, child in enumerate(target.elts):
                self.bind(
                    child,
                    value.parts[i]
                    if i < len(value.parts)
                    else replace(value, token=object()),
                )

    def visit_Assign(self, node):
        value = self.value(node.value)
        for target in node.targets:
            self.bind(target, value)

    def visit_AnnAssign(self, node):
        if node.value is not None:
            self.bind(node.target, self.value(node.value))

    def visit_Call(self, node):
        pos = self.loc(node)
        method = name(node.func)
        owner = Value()
        if isinstance(node.func, ast.Attribute):
            owner = self.value(node.func.value)
        elif isinstance(node.func, ast.Name):
            bound = self.env.get(method)
            if bound and bound.receiver:
                owner = bound.receiver
                method = bound.kind
            else:
                method = self.aliases.get(method, method)
        else:
            self.visit(node.func)
        args = [self.value(arg) for arg in node.args]
        options = {kw.arg: self.value(kw.value) for kw in node.keywords}
        raw = {kw.arg: kw.value for kw in node.keywords}
        if isinstance(node.func, ast.Name) and method in self.helpers:
            return self.helper(method, args, options)
        if (
            method == "getattr"
            and len(args) >= 2
            and isinstance(literal(node.args[1]), str)
        ):
            return Value(kind=literal(node.args[1]), receiver=args[0])
        if method == "train_test_split":
            parts = []
            for arg in args:
                for source in arg.sources():
                    self.flag(*source, related=pos)
                parts.extend([Value(), Value(holdout=pos)])
            if (
                literal(raw.get("shuffle")) is not False
                and (
                    "random_state" not in raw
                    or isinstance(raw["random_state"], ast.Constant)
                    and literal(raw["random_state"]) is None
                )
                and None not in raw
            ):
                self.flag("unseeded_split", pos)
            return Value(parts=tuple(parts))
        x = args[0] if args else options.get("X", options.get("x", Value()))
        y = args[1] if len(args) > 1 else options.get("y", Value())
        if method in CV:
            data = args[1] if len(args) > 1 else options.get("X", Value())
            for _, location in data.sources():
                self.flag("pre_cv_fit", location, pos)
        if method in ("fit", "fit_transform", "partial_fit", "fit_resample"):
            if x.holdout or y.holdout:
                rule = (
                    "holdout_tuning"
                    if owner.kind in TUNERS
                    else "holdout_resample"
                    if method == "fit_resample"
                    else "holdout_fit"
                )
                self.flag(rule, pos, x.holdout or y.holdout)
            if owner.kind in TUNERS:
                for _, location in x.sources():
                    self.flag("pre_cv_fit", location, pos)
            if owner in self.outer and (method == "partial_fit" or owner.warm):
                self.flag("fold_state", pos)
            for key in ("validation_data", "eval_set"):
                if key in options and options[key].holdout:
                    self.flag("holdout_monitor", pos, options[key].holdout)
            owner.fitted = (x, pos)
            if method == "fit_resample":
                return Value(source=("pre_split_resample", pos), holdout=x.holdout)
            if method != "fit_transform":
                return owner
        if method in ("transform", "fit_transform"):
            same = owner.fitted and owner.fitted[0].token is x.token
            if method == "transform" and owner.kind == "TargetEncoder" and same:
                self.flag("in_sample_encoding", pos, owner.fitted[1])
            source = x.source
            if same and owner.kind in SELECTORS | TRANSFORMS:
                code = (
                    "pre_split_selection"
                    if owner.kind in SELECTORS
                    else "pre_split_fit"
                )
                source = (code, owner.fitted[1])
            return Value(holdout=x.holdout, source=source, token=x.token)
        if method in ("predict", "predict_proba", "decision_function", "score"):
            training = (
                owner.fitted[1]
                if owner.fitted and owner.fitted[0].token is x.token
                else None
            )
            if training and method == "score":
                self.flag("train_score", pos, training)
            if method != "score":
                return Value(prediction=method, training=training, holdout=x.holdout)
        if method in METRICS:
            truth = args[0] if args else options.get("y_true", Value())
            pred = (
                args[1]
                if len(args) > 1
                else options.get("y_score", options.get("y_pred", Value()))
            )
            if method in ASYMMETRIC and truth.prediction and not pred.prediction:
                self.flag("reversed_metric", pos)
            if method == "roc_auc_score" and pred.prediction == "predict":
                self.flag("hard_auc", pos)
            if pred.training:
                self.flag("train_metric", pos, pred.training)
        if method in (
            "copy",
            "astype",
            "to_numpy",
            "reset_index",
            "reshape",
            "ravel",
            "squeeze",
        ):
            return replace(owner, columns=owner.columns.copy())
        if method in ("asarray", "array") and args:
            return replace(x)
        if method in ("mean", "std", "median", "min", "max") and isinstance(
            node.func, ast.Attribute
        ):
            axis = node.args[0] if node.args else raw.get("axis")
            if axis is None or literal(axis) in (0, "index"):
                return Value(statistic=(owner.token, pos))
        if method == "shift":
            periods = literal(node.args[0] if node.args else raw.get("periods"))
            if (
                isinstance(periods, (int, float))
                and periods < 0
                and literal(raw.get("axis")) not in (1, "columns")
            ):
                self.flag("future_shift", pos)
        if method == "rolling" and literal(raw.get("center")) is True:
            self.flag("centered_window", pos)
        if method == "merge_asof" and literal(raw.get("direction")) in (
            "forward",
            "nearest",
        ):
            self.flag("future_join", pos)
        return Value(kind=method, warm=literal(raw.get("warm_start")) is True)
