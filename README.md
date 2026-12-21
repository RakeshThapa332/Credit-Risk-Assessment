# Credit Risk Assessment

Credit Ledger is a small FastAPI application that serves a web form for estimating loan default risk. It uses a saved, calibrated classifier and a decision threshold trained from the included credit-risk dataset.

> This is a demonstration, not a lending decision or financial advice.

## Requirements

- Python 3.12 recommended
- The model and threshold files in the project root

## Install and run

Open PowerShell in the project folder and run:

```powershell
python -m pip install -r requirements.txt
python -m uvicorn main:app --reload --host 127.0.0.1 --port 8000
```

Keep the terminal open while using the app. Open [http://127.0.0.1:8000](http://127.0.0.1:8000) in a browser. Press `Ctrl+C` in the terminal to stop the server.

The interactive API documentation is available at [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs).

## How it works

1. Enter applicant, loan, and credit-history details in the form.
2. The loan-to-income ratio is calculated as `loan amount / annual income`. For example, `0.17` means 17% of annual income.
3. The app sends the values to `POST /predict`.
4. The API returns a default probability and compares it with the threshold in `best_threshold.pkl`. A probability at or above the threshold is labeled **High Risk**.

### Example request

```json
{
  "person_age": 30,
  "person_income": 60000,
  "person_home_ownership": "RENT",
  "person_emp_length": 5,
  "loan_intent": "PERSONAL",
  "loan_grade": "A",
  "loan_amnt": 10000,
  "loan_int_rate": 11.5,
  "loan_percent_income": 0.166667,
  "cb_person_default_on_file": "N",
  "cb_person_cred_hist_length": 6
}
```

The categorical values must match the API's supported values: home ownership (`RENT`, `MORTGAGE`, `OWN`, `OTHER`), loan intent (`PERSONAL`, `EDUCATION`, `MEDICAL`, `VENTURE`, `HOMEIMPROVEMENT`, `DEBTCONSOLIDATION`), grade (`A`–`G`), and prior default (`Y` or `N`).

## Project files

- `main.py` — FastAPI app, input validation, and prediction endpoint
- `static/` — frontend HTML, CSS, and JavaScript
- `credit_risk.ipynb` — data exploration, model training, calibration, and threshold selection
- `credit_risk_dataset.csv` — training data
- `credit_risk_model.pkl` — saved calibrated classifier
- `best_threshold.pkl` — saved decision threshold
- `requirements.txt` — Python dependencies

## Important model limitations

- The frontend displays amounts with an `Rs.` label, but that label does not convert values or retrain the model. Use units consistent with the training data; for meaningful rupee-based estimates, train and validate the model using appropriately scaled rupee data.
- The notebook filters training records to ages up to 100 and employment lengths up to 60 years. Predictions for inputs outside the training ranges, including loan-to-income ratios above the dataset maximum of 0.83, may be unreliable even if the API accepts them.
- The saved threshold (`0.7005`) was selected by maximizing F1 on the notebook's held-out split using the calibrated model. It should be independently validated before any real-world use.
- If you retrain the model, regenerate both `credit_risk_model.pkl` and `best_threshold.pkl` together, then restart the API so it loads the new artifacts.
