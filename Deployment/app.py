import logging
import pickle
import sqlite3
from pathlib import Path

import flask
import numpy as np
import pandas as pd

from pipeline import final_pipeline

FILES = Path(__file__).resolve().parent / "Final Pipeline Files"

app = flask.Flask(__name__)
_cache = {}


def resources():
    """Load the models once, on first use."""
    if not _cache:
        with open(FILES / "application_table_dtypes.pkl", "rb") as f:
            _cache["dtypes"] = pickle.load(f)
        _cache["pipeline"] = final_pipeline(file_directory=f"{FILES}/")
    return _cache


def form_page(error=None, status=200):
    return flask.render_template("predict.html", error=error), status


@app.route("/")
def home_page():
    return flask.render_template("home-page.html")


@app.route("/home", methods=["GET", "POST"])
def inputs_page():
    return form_page()


@app.route("/predict", methods=["POST"])
def prediction():
    try:
        sk_id_curr = int(flask.request.form.get("SK_ID_CURR", ""))
    except ValueError:
        return form_page("Enter a whole number as the customer ID.", 400)
    if not 100001 <= sk_id_curr <= 456255:
        return form_page("Customer ID must be between 100001 and 456255.", 400)

    database = FILES / "HOME_CREDIT_DB.db"
    if not database.is_file():
        return form_page("Database not found. Run: python build_data.py", 503)

    conn = sqlite3.connect(database)
    try:
        row = pd.read_sql_query("SELECT * FROM applications WHERE SK_ID_CURR = ?",
                                conn, params=(sk_id_curr,))
    finally:
        conn.close()
    if row.empty:
        return form_page(f"No application found for customer {sk_id_curr}.", 404)

    try:
        loaded = resources()
        row = row.replace([None], np.nan).astype(loaded["dtypes"])
        probability, label, details = loaded["pipeline"].predict(row)
    except Exception:
        logging.exception("Prediction failed for %s", sk_id_curr)
        return form_page("Prediction failed. See the server log for details.", 500)

    cutoff = loaded["pipeline"].threshold
    verdict = "above the risk threshold" if label == 1 else "below the risk threshold"
    # "Borderline" is a display choice: within 1 percentage point of the cut-off.
    if abs(probability - cutoff) < 0.01:
        verdict += " (borderline)"

    table = pd.concat([row[["NAME_EDUCATION_TYPE", "OCCUPATION_TYPE"]].reset_index(drop=True),
                       details.reset_index(drop=True)], axis=1)
    return flask.render_template(
        "result_and_inference.html", tables=[table.fillna("Not provided").to_html(classes="data", index=False, na_rep="Not provided")],
        output_proba=f"{probability:.2%}", output_class=verdict, cutoff=f"{cutoff:.2%}", sk_id_curr=sk_id_curr)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
