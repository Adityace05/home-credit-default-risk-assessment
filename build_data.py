"""Build the files the web app needs from data/raw/*.csv.

    python build_data.py
Creates HOME_CREDIT_DB.db and 'Grouped Interactions/' in Deployment/Final Pipeline Files/.
Relational features reuse the code in 'Feature Engineering and Modelling.ipynb'.
"""
import json
import os
import pickle
import sqlite3
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw"
OUT = ROOT / "Deployment" / "Final Pipeline Files"
GROUPS = [
    ["NAME_CONTRACT_TYPE", "NAME_INCOME_TYPE", "OCCUPATION_TYPE"],
    ["CODE_GENDER", "NAME_FAMILY_STATUS", "NAME_INCOME_TYPE"],
    ["FLAG_OWN_CAR", "FLAG_OWN_REALTY", "NAME_INCOME_TYPE"],
    ["NAME_EDUCATION_TYPE", "NAME_INCOME_TYPE", "OCCUPATION_TYPE"],
    ["OCCUPATION_TYPE", "ORGANIZATION_TYPE"],
    ["CODE_GENDER", "FLAG_OWN_CAR", "FLAG_OWN_REALTY"],
]
APARTMENT = ["APARTMENTS", "BASEMENTAREA", "YEARS_BEGINEXPLUATATION", "YEARS_BUILD", "COMMONAREA",
             "ELEVATORS", "ENTRANCES", "FLOORSMAX", "FLOORSMIN", "LANDAREA", "LIVINGAPARTMENTS",
             "LIVINGAREA", "NONLIVINGAPARTMENTS", "NONLIVINGAREA"]


def load(name):
    with open(OUT / name, "rb") as f:
        return pickle.load(f)


def build_groups(train):
    data = train.copy()
    data["DAYS_BIRTH"] = data["DAYS_BIRTH"] * -1 / 365
    data.loc[data["DAYS_EMPLOYED"] == 365243, "DAYS_EMPLOYED"] = np.nan
    categorical = data.select_dtypes(exclude="number").columns
    data[categorical] = data[categorical].fillna("XNA")
    # Fill missing EXT_SOURCE values the same way the app does.
    columns = load("columns_for_ext_values_predictor.pkl")
    data["MISSING_VALS_TOTAL_APP"] = data.isna().sum(axis=1)
    for number in (2, 3, 1):
        col = f"EXT_SOURCE_{number}"
        missing = data[col].isna()
        if missing.any():
            model = load(f"Nan EXT source predictors/nan_{col}_xgbr_model.pkl")
            data.loc[missing, col] = model.predict(data.loc[missing, columns])
        columns = columns + [col]
    data["ANNUITY_INCOME_RATIO"] = data["AMT_ANNUITY"] / (data["AMT_INCOME_TOTAL"] + 0.00001)
    data["AGE_EMPLOYED_DIFF"] = data["DAYS_BIRTH"] - data["DAYS_EMPLOYED"]
    for kind in ("AVG", "MEDI"):
        # skipna=False matches adding the columns one by one.
        data[f"APARTMENTS_SUM_{kind}"] = data[[f"{c}_{kind}" for c in APARTMENT]].sum(axis=1, skipna=False)
    data["EXT_SOURCE_MEAN"] = (data["EXT_SOURCE_1"] + data["EXT_SOURCE_2"] + data["EXT_SOURCE_3"]) / 3

    stats = ["mean", "max", "min"]
    aggregations = {c: stats for c in [
        "AMT_ANNUITY", "ANNUITY_INCOME_RATIO", "AGE_EMPLOYED_DIFF", "AMT_INCOME_TOTAL",
        "APARTMENTS_SUM_AVG", "APARTMENTS_SUM_MEDI", "EXT_SOURCE_MEAN",
        "EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]}
    aggregations["AGE_EMPLOYED_DIFF"] = ["mean", "min"]
    folder = OUT / "Grouped Interactions"
    folder.mkdir(exist_ok=True)
    for group in GROUPS:
        name = "_".join(group)
        table = data.groupby(group).agg(aggregations)
        table.columns = ["_".join(c).upper() + "_AGG_" + name for c in table.columns]
        table.to_pickle(folder / f"Application_train_grouped_interactions_{name}.pkl")
    print("Saved grouped interaction tables")


def build_relational():
    """Run the notebook's five aggregation classes and merge their results."""
    notebook = ROOT / "Feature Engineering and Modelling.ipynb"
    cells = json.loads(notebook.read_text(encoding="utf-8"))["cells"]
    names = ["preprocess_bureau_balance_and_bureau", "preprocess_previous_application",
             "preprocess_installments_payments", "preprocess_POS_CASH_balance",
             "preprocess_credit_card_balance"]
    scope = {"pd": pd, "np": np, "pickle": pickle, "gc": __import__("gc"), "datetime": datetime}
    for cell in cells:
        source = "".join(cell["source"])
        if cell["cell_type"] == "code" and any(f"class {n}" in source for n in names):
            # Keep the class, drop the lines below it that run it inside the notebook.
            start = source.index("class ")
            lines = source[start:].split("\n")
            end = next((i for i, line in enumerate(lines[1:], 1)
                        if line and not line[0].isspace() and not line.startswith("#")), len(lines))
            exec("\n".join(lines[:end]), scope)

    merged = None
    previous = os.getcwd()
    os.chdir(RAW)  # some notebook code reads CSVs from the current folder
    try:
        for name in names:
            print("Running", name)
            table = scope[name](file_directory="", verbose=False).main().reset_index()
            table = table.drop(columns="index", errors="ignore")
            merged = table if merged is None else merged.merge(table, on="SK_ID_CURR", how="outer")
    finally:
        os.chdir(previous)

    wanted = list(load("relational_table_dtypes.pkl").index)
    absent = [c for c in wanted if c not in merged.columns]
    if absent:
        # A small sample can lack some categories, so their columns never get created.
        print(f"Warning: {len(absent)} columns not produced by this data, left empty: {absent[:5]}")
    return merged.reindex(columns=wanted).replace([np.inf, -np.inf], np.nan)


def main():
    train = pd.read_csv(RAW / "application_train.csv")
    test = pd.read_csv(RAW / "application_test.csv")
    build_groups(train)
    relational = build_relational()
    applications = pd.concat([train.drop(columns="TARGET"), test], ignore_index=True)

    temporary = OUT / "HOME_CREDIT_DB.tmp"
    temporary.unlink(missing_ok=True)
    conn = sqlite3.connect(temporary)
    try:
        for name, table in (("applications", applications), ("relational_table", relational)):
            table.to_sql(name, conn, index=False)
            conn.execute(f"CREATE INDEX idx_{name} ON {name} (SK_ID_CURR)")
        conn.commit()
    finally:
        conn.close()
    temporary.replace(OUT / "HOME_CREDIT_DB.db")  # only replace once complete
    print(f"Saved database: {len(applications):,} applications, {len(relational):,} with history")


if __name__ == "__main__":
    main()
