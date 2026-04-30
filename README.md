# Multi-Output Time-Series Forecasting with PyTorch

This repository contains the implementation of a Multi-Output Time-Series Forecasting model using PyTorch. The project was developed as part of CA 24: Theory Assignment 1 . 

The primary objective is to predict the stock market behavior for the next 5 days across 11 different features, given the data from the past 10 days .

## Dataset
The model is trained on the **NIFTY-50 Stock Market Data (2000 - 2021)** from the National Stock Exchange (NSE) India . 
* **Source:** [Kaggle Dataset](https://www.kaggle.com/datasets/rohanrao/nifty50-stock-market-data/data) 
* **Specific Stock Used:** `VEDL.csv` 

### Features Used
The model utilizes all 11 features from the dataset :
* Prev Close 
* Open 
* High 
* Low 
* Last 
* Close 
* VWAP 
* Volume 
* Turnover 
* Trades 
* Deliverable Volume 

## Methodology
* **Data Preprocessing:** The data was sorted by date, and unnecessary columns were removed . Missing values in columns like 'Trades' and 'Deliverable Volume' were handled using linear interpolation, backfilling, and forward filling .
* **Normalization:** The features were scaled using `MinMaxScaler` from `scikit-learn` .
* **Data Splitting:** The data was split chronologically into 80% Training (with a 20% validation subset) and 20% Testing .
* **Chunking:** The time-series data was chunked into sequences where an input of the last 10 days predicts the output for the next 5 days .
* **Model Architecture:** A 2-layer Gated Recurrent Unit (GRU) neural network was implemented with a hidden size of 96 and a dropout rate of 0.3, followed by a linear layer to output the multi-day, multi-feature predictions . 

## Evaluation Metrics
The model's performance on the test set is evaluated using :
* **MSE** (Mean Squared Error) 
* **RMSE** (Root Mean Squared Error) 
* **MAE** (Mean Absolute Error)

### Challenges & Real-World Limitations: The COVID-19 Impact
It is important to note that the timeframe of this dataset (January 2000 to April 2021) includes the onset of the COVID-19 pandemic in early 2020. This period introduced unprecedented turbulence, extreme volatility, and macroeconomic shifts into the Indian stock market. 

Because time-series forecasting models rely heavily on identifying and extrapolating historical patterns, sudden anomalous events—often referred to as "black swan" events—disrupt these patterns entirely. Consequently, generating accurate predictions during the late-2020 to 2021 window is exceptionally difficult, as the market behavior was driven by unpredictable external global factors rather than standard market technicals.

## Project Setup & Installation

Follow these steps to set up the project locally:

1. **Clone the repository:**
   ```bash
   git clone https://github.com/your-username/your-repo-name.git
   cd your-repo-name
   ```

2. **Set up a virtual environment (optional but recommended):**
   ```bash
   python -m venv env
   source env/bin/activate  # On Windows use `env\Scripts\activate`
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Run the Notebook:**
   Start Jupyter Notebook and open the assignment file to view the data processing, model training, and visualization outputs.
   ```bash
   jupyter notebook
   ```
   *Note: The dataset is downloaded automatically within the notebook using `kagglehub`*
