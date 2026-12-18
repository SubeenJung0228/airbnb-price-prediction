 # Airbnb Price Guide for New Hosts in Boston

How well can we predict the nightly price of a new Boston Airbnb listing, and is that good enough for a new host to act on?

- **Video (3 min):** [https://youtu.be/6hqbQOG_Ljg]
- **Dashboard:** [https://airbnb-price-prediction-yvfpl7vy6srbvdmedtfbmj.streamlit.app/]

## Data
Inside Airbnb, Boston listings snapshot (September 2026), saved in `data/listings.csv.gz`.
I keep short-term listings (minimum stay under 28 nights) with a listed price: 2,364 listings.

## Results
| Model | Test MAE ($/night) | 95% CI |
|---|---|---|
| Baseline (neighbourhood × room type median) | 139 | 117–166 |
| Ridge | 106 | 92–122 |
| LightGBM | 97 | 80–117 |

- LightGBM cuts MAE by 30.3% vs the baseline (paired bootstrap 95% CI: 24.4% to 36.2%).
- For hosts the model has never seen (host-grouped split), MAE rises to $155 vs $218 for the baseline.
- The 80% price range contains the real price for 71.9% of test listings, so it is too narrow.

## Reproduce
1. Clone this repository.
2. `pip install -r requirements.txt`
3. Run `Final_Project.ipynb` from top to bottom (in Colab, put `listings.csv.gz` in a `data` folder first).

## Run the dashboard locally
`streamlit run app.py`

## Files
- `Final_Project.ipynb`: cleaning, EDA, models, uncertainty checks
- `app.py`: Streamlit dashboard
- `data/listings.csv.gz`: raw data
- `requirements.txt`, `packages.txt`: dependencies for Streamlit Community Cloud
