from __future__ import annotations

import os
import sys
import ast
import json
import copy
import re
import pandas as pd

# SAT solver - integer variables
from ortools.sat.python import cp_model

# GLOP linear solver - float variables
from ortools.linear_solver import pywraplp
from pulp import LpMaximize, LpProblem, LpStatus, lpSum, LpVariable, LpStatusOptimal
from pulp import PULP_CBC_CMD


PATHS = ["./", "./detectors", "./tools", "./threats", "./metrics"]
for path in PATHS:
    path = os.path.abspath(os.path.join(os.path.dirname(__file__), path))
    if path not in sys.path:
        sys.path.insert(1, path)

# ---------------------------------------------
#                Local imports
# ---------------------------------------------
from tools.log import Log
from json_helper import NpEncoder
from tools.iter_helper import IterHelper


class CPSelector:
    def __init__(self, cfg: dict, logger: Log) -> None:
        """
        CTOR
        Args:
            cfg - Model selector configuration
            logger - logger object
        Returns:
            <None>
        """
        self.log = logger
        self.cfg = cfg
        # Define the model
        self.model = cp_model.CpModel()
        self.multiplier = 100

        # Convert the problem to integer domain as this is non-linear problem
        # SAT solver family have to be used in the process and this is approximated solution
        # due to float -> int -> float conversion.
        self.data_columns = ["auc", "acc", "f1", "eer"]
        self.cd_data_columns = ["auc", "acc", "f1", "eer", "tau"]
        self.default_solution = {
            "tau": -1,
            "tp": 0,
            "tn": 0,
            "fp": 0,
            "fn": 0,
            "fpr": 0.5,
            "tpr": 0.5,
            "recall": 1,
            "prec": 0,
            "auc": 0.5,
            "cfg": {},
            "model": "",
            "file": "",
            "acc": 0.5,
            "eer": 0.5,
            "f1": 0.5,
            "fbeta": 0,
            "support": 0,
            "d1_min": 0,
            "d1_avg": 0,
            "d1_max": 0,
        }

    def select(self, data: pd.DataFrame) -> dict:
        """
        Method selects best model/point in the model based on given input data
        and preconfigured selection criteria.
        Args:
            data: input data containing information about models
        Returns:
            <dict> - best model selection with its performance information -
            best row of supplied data converted to dictionary
        """
        # --- leggi cp_selection con valori di default ---
        cp_cfg = self.cfg.get("cp_selection", {})
        opt_area_cfg = cp_cfg.get("optimal_area", {})
        fpr_max = opt_area_cfg.get("fpr", 1.0)   # se non configurato: nessun filtro su FPR
        tpr_min = opt_area_cfg.get("tpr", 0.0)   # se non configurato: nessun filtro su TPR

        def in_optimal_box(row):
            file_val = row.get("file", "")
            if not isinstance(file_val, str) or file_val == "":
                return False
            fpr = row.get("fpr", 1.0)
            tpr = row.get("tpr", 0.0)
            return (fpr < fpr_max) and (tpr > tpr_min)

        # 1) prova prima nella "optimal area"
        data_cp = data[data.apply(in_optimal_box, axis=1)]

        # 2) se non c'è niente nella optimal area, usa comunque tutti i punti con file valido
        if data_cp.empty:
            self.log.warn("CPSelector.select: no point in optimal_area; falling back to global max AUC.")
            data_cp = data[data["file"].apply(lambda f: isinstance(f, str) and f != "")]

        # 3) se è comunque vuoto, solo allora torna alla soluzione di default
        if data_cp.empty:
            self.log.error("CPSelector.select: no valid point found; using default solution.")
            return copy.copy(self.default_solution)

        # scegli il punto con AUC massimo
        result = data_cp[data_cp["auc"] == data_cp["auc"].max()].iloc[0]
        result = ast.literal_eval(result.to_json().replace("\\/", "/"))
        return result


    def cd_select(self, data: pd.DataFrame) -> dict:
        """
        Method selects best model/point in the model based on given input data
        and preconfigured selection criteria.
        Args:
            data: input data containing information about models
        Returns:
            <dict> - best model selection with its performance information -
            best row of supplied data converted to dictionary
        """
        # Config cp_selection (con default se non presente nel cfg)
        cp_cfg = self.cfg.get("cp_selection", {})
        opt_area_cfg = cp_cfg.get("optimal_area", {})
        fpr_max = opt_area_cfg.get("fpr", 1.0)  # se non configurato: nessun filtro su FPR
        tpr_min = opt_area_cfg.get("tpr", 0.0)  # se non configurato: nessun filtro su TPR

        # Convert the problem to integer domain as this is non-linear problem
        # SAT solver family have to be used in the process.
        data_cp = data[data.apply(
            lambda row: isinstance(row.get("file"), str)
            and row.get("tau", -1) > -1
            and row.get("fpr", 1.0) < fpr_max
            and row.get("tpr", 0.0) > tpr_min,
            axis=1,
        )]

        result = data_cp[data_cp["auc"] == data_cp["auc"].max()]
        # result = data_cp[data_cp["eer"] == data_cp["eer"].min()]

        # Empty - default 0.5 solution
        if result.empty or result.shape[0] == 0:
            result = copy.copy(self.default_solution)
            return result

        result = result.iloc[0]
        result = ast.literal_eval(result.to_json().replace("\\/", "/"))
        return result

    def cp_generic_select(self, data: pd.DataFrame, cfg: dict) -> dict:
        """
        Method selects best model/point in the model based on given input data
        and preconfigured selection criteria.
        Args:
            data: input data containing information about models
            cfg: configuration for CP SAT solver
        Returns:
            <dict> - best model selection with its performance information -
            best row of supplied data converted to dictionary
        """
        cfg = {
            "multiplier": 100,
            "columns": ["auc", "acc", "f1", "eer", "tau"],
            "result_columns": ["auc", "acc", "f1", "eer"],
        }

        multiplier = 100
        # Convert the problem to integer domain as this is non-linear problem
        # SAT solver family have to be used in the process.
        data_columns = ["auc", "acc", "f1", "eer", "tau"]

        data_cp = data.loc[:, cfg["columns"]].copy(deep=True)
        data_cp = data_cp[data_cp["tau"] > 0]
        data_cp = data_cp[~data_cp[cfg["columns"]].isna().any(axis=1)]
        data_cp *= multiplier
        data_cp["index"] = [i for i in range(len(data_cp))]
        data_cp = data_cp.astype(int)
        data_cp.reset_index(inplace=True)

        try:
            data_cp = data_cp.loc[:, ["index"] + cfg["columns"]].copy(deep=False)
            data_cp.set_index("index", inplace=True)

            # Create the problem
            problem = LpProblem("AUC_Model", LpMaximize)

            # Create decision variables
            x = LpVariable.dicts("auc", range(len(data_cp)), 0, 1, cat="Integer")

            # Objective function
            problem += lpSum(
                [
                    data_cp.loc[i, "auc"] * x[i]
                    + data_cp.loc[i, "acc"] * x[i]
                    + data_cp.loc[i, "f1"] * x[i]
                    - data_cp.loc[i, "eer"] * x[i]
                    - data_cp.loc[i, "tau"] * x[i]
                    for i in range(len(data_cp))
                ]
            )

            # Constraint
            problem += lpSum([x[i] for i in range(len(data_cp))]) == 1

            # Solve the problem
            status = problem.solve(PULP_CBC_CMD(msg=False))

            # Worst solution - solver criteria not satisfied - manual selection is performed instead
            result = {}

            if status != LpStatusOptimal:
                self.log.warn(
                    f"Solver unable to find correct solution: Status<{status}>"
                )
                result = ast.literal_eval(
                    data_cp[data_cp["auc"] == data_cp["auc"].max()].to_json()
                )
                result["index"] = result.index[0]
            else:
                solution_idx = [i for i in range(len(x.keys())) if x[i].value() == 1]
                solutions = data_cp.iloc[solution_idx]
                solutions = solutions.rename(columns={"Unnamed: 0": "index"})

                solution = solutions[solutions["auc"] == solutions["auc"].max()]
                # Best solution
                if not solution.empty:
                    try:
                        result = ast.literal_eval(
                            solution.loc[solution.index[0], :].to_json()
                            .replace("false", "False")
                            .replace("true", "True")
                        )
                    except Exception as ex:
                        self.log.exception(ex)
                    result["index"] = solution.index[0]
                # Worse solution
                elif not solutions.empty:
                    result = ast.literal_eval(
                        solutions.loc[solutions.index[0], :].to_json()
                    )
                    result["index"] = solutions.index[0]

            result_keys = ["auc", "acc", "f1", "eer"]
            result["tau"] = int(result["tau"] / multiplier)

            best_cfg = data[data["tau"] == result["tau"]]

            for key in result_keys:
                # Convert paths
                if isinstance(result[key], str):
                    result[key] = result[key].replace("\\/", "/")
                # Convert back to float
                elif isinstance(result[key], int):
                    result[key] = best_cfg[key][0]

        except Exception as ex:
            self.log.exception(ex)

        return result
