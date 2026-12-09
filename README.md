# Cryptocurrency Volatility Forecasting


R code for the paper Stability-Based Multi-Strategy Feature Selection with Robust Huber Estimation for Cryptocurrency Volatility Forecasting.

It forecasts next-day log Parkinson volatility for eight cryptocurrencies with a stability-selected genetic feature search and Huber regression, evaluated against HAR, random-walk and machine-learning benchmarks.

Files
crypto_feature_engineering.R builds the leakage-free panel of 72 predictors.
crypto_analysis_pipeline.R reproduces all tables and figures.

Usage
r
source("crypto_feature_engineering.R")
options(crypto.cores = 4)    # "fast" mode: options(crypto.pipeline.mode = "fast")
source("crypto_analysis_pipeline.R")

Results are written to crypto_output/results_volatility/.

License

See LICENSE.
