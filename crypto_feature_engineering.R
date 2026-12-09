#############################################################################
# Cryptocurrency Data Collection & Feature Engineering  
#
# Coins:   BTC, ETH, BCH, DASH, XLM, XRP, XMR, LTC  
# Source:  Yahoo Finance (via quantmod::getSymbols)
# Period:  2020-08-20 to 2026-06-30
#
#
# ---------------------------------------------------------------------------
# 1. Forecasting target is the NEXT-DAY log Parkinson (range-based) volatility
#         y_t = Target_LogVol = log( |log(H_{t+1} / L_{t+1})| / sqrt(4 ln 2) ),
#    so no predictor shares a same-day value with the target.
#
# 2. Scale-free / stationary predictors  
#    All price-level indicators (OHLC, SMA/EMA, Bollinger bands, ATR, typical
#    price, momentum, Roll spread, ...) are expressed relative to Close_t (log
#    distance or ratio). Volume quantities are logged or expressed as ratios.
#    This removes the unit/trend differences between coins that made pooled
#    level regressions spurious. It also keeps the predictors of different
#    coins on comparable scales before robust scaling in the pipeline.
#
# 3. Macro / cross-asset predictors (12 features)
#    Gold, crude oil, S&P 500, EUR/USD, GBP/USD and Nikkei 225 enter as
#    (i) log deviation from their own 20-day moving average and (ii) daily log
#    return. They are aligned to the 7-day crypto calendar by carrying the
#    LAST AVAILABLE value forward only (no backward filling). They are lagged
#    by MACRO_LAG_DAYS (default 1) as a conservative guard against
#    time-zone look-ahead.
#
# 4. Rolling-window indicators use right-aligned windows (past data only).
#    No two-sided filter is applied anywhere in this script.
#
# 5. Raw downloads are cached in crypto_output/raw/ so the exact data used in
#    the paper can be archived and re-used (Yahoo revises history).
#
# 6. A feature dictionary (formula + information set for every predictor) is
#    written to crypto_output/00_feature_dictionary.csv 

# 7. HAR predictors: the three HAR components (daily, weekly, monthly log
#    volatility) of Corsi (2009) as predictors and as the benchmark model.
#
# Feature count: 54 coin-level features in 7 categories + 3 HAR + 12 macro = 69.
#   Category 1: Market data            -  4
#   Category 2: Temporal               -  4   (calendar of the TARGET date)
#   Category 3: Price-based            - 13
#   Category 4: Volatility             -  8
#   Category 5: Momentum               - 10
#   Category 6: Volume-based           -  8
#   Category 7: Market microstructure  -  7
#   Category 8: Macro / cross-asset    - 12
#############################################################################

# ---------------------------------------------------------------------------
# 0. Setup
# ---------------------------------------------------------------------------
required_packages <- c("quantmod", "TTR", "dplyr", "tidyr", "lubridate", "zoo")
new_packages <- required_packages[!(required_packages %in% installed.packages()[, "Package"])]
if (length(new_packages)) install.packages(new_packages, repos = "https://cloud.r-project.org")

suppressPackageStartupMessages({
  library(quantmod)
  library(TTR)
  library(dplyr)
  library(tidyr)
  library(lubridate)
  library(zoo)
})

# ---------------------------------------------------------------------------
# 1. Configuration
# ---------------------------------------------------------------------------
symbols    <- c("BTC-USD", "ETH-USD", "BCH-USD", "DASH-USD",
                "XLM-USD", "XRP-USD", "XMR-USD", "LTC-USD")
coin_names <- c("BTC", "ETH", "BCH", "DASH", "XLM", "XRP", "XMR", "LTC")

macro_symbols <- c(Gold = "GC=F", CrudeOil = "CL=F", SP500 = "^GSPC",
                   EURUSD = "EURUSD=X", GBPUSD = "GBPUSD=X", Nikkei = "^N225")

start_date <- as.Date("2020-08-20")
end_date   <- as.Date("2026-06-30")      # inclusive (getSymbols 'to' is exclusive)

MACRO_LAG_DAYS   <- 1      # extra lag for macro inputs (0 = same calendar day)
USE_CACHED_RAW   <- TRUE   # re-use crypto_output/raw/*.csv if present
INCLUDE_MACRO    <- TRUE

out_dir <- "crypto_output"
raw_dir <- file.path(out_dir, "raw")
for (d in c(out_dir, raw_dir)) if (!dir.exists(d)) dir.create(d, recursive = TRUE)

# ---------------------------------------------------------------------------
# 2. Data collection (with cache)
# ---------------------------------------------------------------------------
get_ohlcv <- function(sym, label) {
  cache_file <- file.path(raw_dir, paste0(label, "_raw.csv"))
  if (USE_CACHED_RAW && file.exists(cache_file)) {
    message("Using cached raw data: ", cache_file)
    df <- read.csv(cache_file, stringsAsFactors = FALSE)
    df$Date <- as.Date(df$Date)
    return(df)
  }
  message("Downloading: ", sym)
  dat <- tryCatch(
    getSymbols(sym, src = "yahoo", from = start_date, to = end_date + 1,
               auto.assign = FALSE),
    error = function(e) {
      message("  Failed to download ", sym, ": ", conditionMessage(e))
      NULL
    })
  if (is.null(dat) || nrow(dat) == 0) return(NULL)
  df <- data.frame(Date = as.Date(index(dat)), coredata(dat))
  colnames(df) <- c("Date", "Open", "High", "Low", "Close", "Volume", "Adjusted")
  df <- df %>% arrange(Date) %>% distinct(Date, .keep_all = TRUE)
  write.csv(df, cache_file, row.names = FALSE)
  df
}

raw_data_list <- setNames(Map(get_ohlcv, symbols, coin_names), coin_names)
raw_data_list <- raw_data_list[!vapply(raw_data_list, is.null, logical(1))]
if (length(raw_data_list) == 0) stop("No data was downloaded for any symbol.")

macro_raw <- list()
if (INCLUDE_MACRO) {
  macro_raw <- setNames(Map(get_ohlcv, macro_symbols, names(macro_symbols)), names(macro_symbols))
  macro_raw <- macro_raw[!vapply(macro_raw, is.null, logical(1))]
  if (length(macro_raw) < length(macro_symbols))
    message("NOTE: macro series unavailable and skipped: ",
            paste(setdiff(names(macro_symbols), names(macro_raw)), collapse = ", "))
}

# ---------------------------------------------------------------------------
# 3. Helpers
# ---------------------------------------------------------------------------
finite_or_na <- function(x) { x[!is.finite(x)] <- NA_real_; x }
lag_vec      <- function(x, k = 1) if (k <= 0) x else c(rep(NA, k), head(x, -k))
lead_vec     <- function(x, k = 1) c(tail(x, -k), rep(NA, k))
roll_mean    <- function(x, n) as.numeric(zoo::rollapplyr(x, n, mean, na.rm = FALSE, fill = NA))
roll_sum     <- function(x, n) as.numeric(zoo::rollapplyr(x, n, sum,  na.rm = FALSE, fill = NA))
roll_sd      <- function(x, n) as.numeric(zoo::rollapplyr(x, n, sd,   fill = NA))

# ---------------------------------------------------------------------------
# 4. Feature engineering (54 coin-level features, 7 categories)
#    Every feature in row t uses data dated <= t only (right-aligned windows).
# ---------------------------------------------------------------------------
engineer_features <- function(df) {
  df <- df %>% arrange(Date)
  # fill isolated missing quotes FORWARD only (never with future values)
  for (cn in c("Open", "High", "Low", "Close", "Volume"))
    df[[cn]] <- zoo::na.locf(df[[cn]], na.rm = FALSE)

  o  <- df$Open; h <- df$High; l <- df$Low; cl <- df$Close
  v  <- pmax(df$Volume, 0)
  hlc <- cbind(High = h, Low = l, Close = cl)
  lr  <- c(NA, diff(log(cl)))                       # log return of day t
  ret <- cl / lag_vec(cl) - 1                       # simple return of day t
  rel <- function(x) finite_or_na(log(x / cl))      # log distance from Close_t
  atr <- ATR(hlc, n = 14)[, "atr"]

  out <- data.frame(Date = df$Date,
                    Open = o, High = h, Low = l, Close = cl, Volume = v)

  ## Target (day t+1) and bookkeeping -- NEVER used as predictors
  out$Target_Date      <- lead_vec(df$Date)
  out$Close_next       <- lead_vec(cl)
  ## Volatility target (Revision 3): next-day log Parkinson (high-low) volatility,
  ## sigma_P = |log(H/L)| / sqrt(4 ln 2). The range estimator is far less noisy
  ## than |r| or r^2 as a proxy of daily volatility; the log makes it close to
  ## Gaussian, which suits a Huber regression.
  lpv <- finite_or_na(log(abs(log(h / l))) - 0.5 * log(4 * log(2)))
  out$Target_LogVol <- lead_vec(lpv)

  ## ---- Category 1: Market data (4) --------------------------------------
  out$Open_rel  <- rel(o)                           # log(O_t / C_t)
  out$High_rel  <- rel(h)                           # log(H_t / C_t)
  out$Low_rel   <- rel(l)                           # log(L_t / C_t)
  out$LogVolume <- log1p(v)

  ## ---- Category 2: Temporal (4) -- calendar of the TARGET date ----------
  td <- out$Target_Date
  out$Year      <- year(td)
  out$Month     <- month(td)
  out$DayOfWeek <- wday(td)                         # 1 = Sunday ... 7 = Saturday
  out$Quarter   <- quarter(td)

  ## ---- Category 3: Price-based (13) ------------------------------------
  out$Return        <- finite_or_na(ret)
  out$LogReturn     <- finite_or_na(lr)
  out$PriceChange   <- finite_or_na((cl - o) / atr)           # candle body in ATR units
  out$HL_Range      <- finite_or_na((h - l) / atr)            # range in ATR units
  out$CO_Ratio      <- finite_or_na((cl - o) / (h - l))         # candle body / range (log(C/O) would duplicate -Open_rel)
  out$SMA_5         <- rel(SMA(cl, n = 5))
  out$SMA_10        <- rel(SMA(cl, n = 10))
  out$SMA_20        <- rel(SMA(cl, n = 20))
  out$SMA_50        <- rel(SMA(cl, n = 50))
  out$EMA_12        <- rel(EMA(cl, n = 12))
  out$EMA_26        <- rel(EMA(cl, n = 26))
  sma20             <- SMA(cl, n = 20)
  out$SMA20_Slope   <- finite_or_na(log(sma20 / lag_vec(sma20, 5)))   # replaces Price_to_SMA20 (now a duplicate of SMA_20)
  out$TypicalPrice  <- rel((h + l + cl) / 3)

  ## ---- Category 4: Volatility (8) ---------------------------------------
  out$RollSD_5  <- roll_sd(lr, 5)
  out$RollSD_10 <- roll_sd(lr, 10)
  out$RollSD_20 <- roll_sd(lr, 20)
  out$ATR_14    <- finite_or_na(atr / cl)
  bb <- BBands(hlc, n = 20, sd = 2)
  out$BB_Upper  <- rel(bb[, "up"])
  out$BB_Lower  <- rel(bb[, "dn"])
  out$BB_Width  <- finite_or_na((bb[, "up"] - bb[, "dn"]) / bb[, "mavg"])
  park <- tryCatch(volatility(cbind(Open = o, High = h, Low = l, Close = cl), n = 10,
                              calc = "parkinson", N = 365),
                   error = function(e) rep(NA_real_, length(cl)))
  out$ParkinsonVol <- as.numeric(park)

  ## ---- Volatility (HAR) components (3), Corsi (2009) -------------------
  ## daily, weekly (5-day) and monthly (22-day) averages of log Parkinson vol
  out$LogRV_d <- lpv
  out$LogRV_w <- as.numeric(zoo::rollapplyr(lpv, 5, mean, na.rm = TRUE, fill = NA))
  out$LogRV_m <- as.numeric(zoo::rollapplyr(lpv, 22, mean, na.rm = TRUE, fill = NA))

  ## ---- Category 5: Momentum (10) ----------------------------------------
  out$RSI_14 <- RSI(cl, n = 14)
  macd <- MACD(cl, nFast = 12, nSlow = 26, nSig = 9, percent = TRUE)  # percent => scale-free
  out$MACD        <- macd[, "macd"]
  out$MACD_Signal <- macd[, "signal"]
  out$MACD_Hist   <- macd[, "macd"] - macd[, "signal"]
  st <- stoch(hlc, nFastK = 14, nFastD = 3, nSlowD = 3)
  out$Stoch_K     <- st[, "fastK"]
  out$Stoch_D     <- st[, "slowD"]
  out$ROC_10      <- ROC(cl, n = 10, type = "discrete")
  out$Momentum_10 <- finite_or_na(momentum(cl, n = 10) / cl)
  out$WilliamsR   <- WPR(hlc, n = 14)
  out$CCI         <- CCI(hlc, n = 20)

  ## ---- Category 6: Volume-based (8) -------------------------------------
  vs5  <- SMA(v, n = 5); vs20 <- SMA(v, n = 20)
  out$Volume_SMA_5  <- finite_or_na(log((v + 1) / (vs5 + 1)))
  out$Volume_SMA_20 <- finite_or_na(log((vs5 + 1) / (vs20 + 1)))
  out$Volume_Ratio  <- finite_or_na(v / vs20)
  obv <- as.numeric(OBV(cl, v))
  vsum10 <- roll_sum(v, 10)
  out$OBV <- finite_or_na((obv - lag_vec(obv, 10)) / vsum10)          # 10-day OBV flow in [-1, 1]
  vpt <- cumsum(ifelse(is.na(ret), 0, v * ret))
  out$VPT <- finite_or_na((vpt - lag_vec(vpt, 10)) / vsum10)          # volume-weighted 10-day return
  mfm <- ((cl - l) - (h - cl)) / (h - l)
  mfm[!is.finite(mfm)] <- 0
  out$CMF <- finite_or_na(roll_sum(mfm * v, 20) / roll_sum(v, 20))
  out$Volume_ROC   <- finite_or_na(log((v + 1) / (lag_vec(v, 10) + 1)))
  dv <- cl * v
  out$DollarVolume <- log1p(dv)

  ## ---- Category 7: Market microstructure (7) ----------------------------
  out$HL_Spread <- finite_or_na((h - l) / cl)
  amihud_d <- finite_or_na(abs(lr) / dv)
  out$Amihud      <- finite_or_na(log(roll_mean(amihud_d, 20) + 1e-20))   # 20-day Amihud illiquidity (log)
  # Roll (1984) effective spread from return autocovariance; set to 0 when the
  # autocovariance is non-negative (standard convention, avoids dropping rows)
  out$RollSpread <- as.numeric(zoo::rollapplyr(lr, 20, fill = NA, FUN = function(x) {
    if (any(is.na(x))) return(NA_real_)
    cv <- stats::cov(x[-1], x[-length(x)])
    if (cv < 0) 2 * sqrt(-cv) else 0
  }))
  pimp_d <- finite_or_na(abs(lr) / v)
  out$PriceImpact <- finite_or_na(log(roll_mean(pimp_d, 20) + 1e-20))
  # Kyle's lambda: 20-day rolling slope of r_t on signed sqrt dollar volume
  sdv <- sign(lr) * sqrt(dv)
  sdv[is.na(sdv)] <- 0
  lr0 <- ifelse(is.na(lr), 0, lr)
  kl <- runCov(lr0, sdv, n = 20) / runVar(sdv, n = 20)
  kl[seq_len(20)] <- NA
  out$KyleLambda  <- finite_or_na(as.numeric(kl) * 1e4)
  out$IntradayVol <- finite_or_na((h - l) / o)
  out$CLV         <- finite_or_na(((cl - l) - (h - cl)) / (h - l))

  ## Unscaled volatility used by the pipeline to normalise conformal scores
  out$Sigma_raw <- out$RollSD_20
  out
}

# ---------------------------------------------------------------------------
# 5. Macro / cross-asset features (12)
# ---------------------------------------------------------------------------
build_macro_features <- function(macro_raw, calendar) {
  if (length(macro_raw) == 0) return(data.frame(Date = calendar))
  out <- data.frame(Date = calendar)
  for (nm in names(macro_raw)) {
    m <- macro_raw[[nm]][, c("Date", "Close")]
    full <- data.frame(Date = calendar) %>% left_join(m, by = "Date")
    px <- zoo::na.locf(full$Close, na.rm = FALSE)          # forward fill only
    px <- lag_vec(px, MACRO_LAG_DAYS)
    out[[nm]]                     <- finite_or_na(log(px / SMA(px, n = 20)))
    out[[paste0(nm, "_Return")]]  <- finite_or_na(c(NA, diff(log(px))))
  }
  out
}

# ---------------------------------------------------------------------------
# 6. Feature dictionary (Supplementary Table S3.1)
# ---------------------------------------------------------------------------
feature_dictionary <- data.frame(rbind(
  c("Open_rel", "Market data", "log(Open_t / Close_t)"),
  c("High_rel", "Market data", "log(High_t / Close_t)"),
  c("Low_rel", "Market data", "log(Low_t / Close_t)"),
  c("LogVolume", "Market data", "log(1 + Volume_t)"),
  c("Year", "Temporal", "calendar year of target date t+1 (excluded from predictor pool: deterministic trend)"),
  c("Month", "Temporal", "month of target date t+1"),
  c("DayOfWeek", "Temporal", "day of week of target date t+1 (1 = Sunday)"),
  c("Quarter", "Temporal", "quarter of target date t+1"),
  c("Return", "Price-based", "Close_t / Close_{t-1} - 1"),
  c("LogReturn", "Price-based", "log(Close_t / Close_{t-1})"),
  c("PriceChange", "Price-based", "(Close_t - Open_t) / ATR14_t"),
  c("HL_Range", "Price-based", "(High_t - Low_t) / ATR14_t"),
  c("CO_Ratio", "Price-based", "(Close_t - Open_t) / (High_t - Low_t), candle body ratio"),
  c("SMA_5", "Price-based", "log(SMA5_t / Close_t)"),
  c("SMA_10", "Price-based", "log(SMA10_t / Close_t)"),
  c("SMA_20", "Price-based", "log(SMA20_t / Close_t)"),
  c("SMA_50", "Price-based", "log(SMA50_t / Close_t)"),
  c("EMA_12", "Price-based", "log(EMA12_t / Close_t)"),
  c("EMA_26", "Price-based", "log(EMA26_t / Close_t)"),
  c("SMA20_Slope", "Price-based", "log(SMA20_t / SMA20_{t-5})"),
  c("TypicalPrice", "Price-based", "log(((High_t + Low_t + Close_t)/3) / Close_t)"),
  c("RollSD_5", "Volatility", "sd of daily log returns, days t-4..t"),
  c("RollSD_10", "Volatility", "sd of daily log returns, days t-9..t"),
  c("RollSD_20", "Volatility", "sd of daily log returns, days t-19..t"),
  c("ATR_14", "Volatility", "ATR14_t / Close_t"),
  c("BB_Upper", "Volatility", "log(BB_up_t / Close_t), n = 20, 2 sd"),
  c("BB_Lower", "Volatility", "log(BB_dn_t / Close_t), n = 20, 2 sd"),
  c("BB_Width", "Volatility", "(BB_up_t - BB_dn_t) / BB_mid_t"),
  c("ParkinsonVol", "Volatility", "Parkinson high-low volatility, 10 days, annualised (365)"),
  c("LogRV_d", "Volatility (HAR)", "log Parkinson volatility of day t: log(|log(H_t/L_t)| / sqrt(4 ln 2))"),
  c("LogRV_w", "Volatility (HAR)", "mean of LogRV_d over days t-4..t"),
  c("LogRV_m", "Volatility (HAR)", "mean of LogRV_d over days t-21..t"),
  c("RSI_14", "Momentum", "RSI, 14 days"),
  c("MACD", "Momentum", "MACD(12, 26) in percent of price"),
  c("MACD_Signal", "Momentum", "9-day signal of MACD (percent)"),
  c("MACD_Hist", "Momentum", "MACD - signal (percent); exact linear combination of MACD and MACD_Signal, so subsets holding all three are aliased and rejected/dropped"),
  c("Stoch_K", "Momentum", "fast %K, 14 days"),
  c("Stoch_D", "Momentum", "slow %D (3, 3)"),
  c("ROC_10", "Momentum", "Close_t / Close_{t-10} - 1"),
  c("Momentum_10", "Momentum", "(Close_t - Close_{t-10}) / Close_t"),
  c("WilliamsR", "Momentum", "Williams %R, 14 days"),
  c("CCI", "Momentum", "Commodity Channel Index, 20 days"),
  c("Volume_SMA_5", "Volume-based", "log((V_t + 1) / (SMA5(V)_t + 1))"),
  c("Volume_SMA_20", "Volume-based", "log((SMA5(V)_t + 1) / (SMA20(V)_t + 1))"),
  c("Volume_Ratio", "Volume-based", "V_t / SMA20(V)_t"),
  c("OBV", "Volume-based", "(OBV_t - OBV_{t-10}) / sum_{t-9..t} V"),
  c("VPT", "Volume-based", "(VPT_t - VPT_{t-10}) / sum_{t-9..t} V"),
  c("CMF", "Volume-based", "Chaikin money flow, 20 days"),
  c("Volume_ROC", "Volume-based", "log((V_t + 1) / (V_{t-10} + 1))"),
  c("DollarVolume", "Volume-based", "log(1 + Close_t * V_t)"),
  c("HL_Spread", "Market microstructure", "(High_t - Low_t) / Close_t"),
  c("Amihud", "Market microstructure", "log of 20-day mean |r| / dollar volume"),
  c("RollSpread", "Market microstructure", "2*sqrt(-cov(r_s, r_{s-1})) over 20 days (0 if cov >= 0)"),
  c("PriceImpact", "Market microstructure", "log of 20-day mean |r| / volume"),
  c("KyleLambda", "Market microstructure", "20-day slope of r on sign(r)*sqrt(dollar volume), x1e4"),
  c("IntradayVol", "Market microstructure", "(High_t - Low_t) / Open_t"),
  c("CLV", "Market microstructure", "((C - L) - (H - C)) / (H - L), day t")
), stringsAsFactors = FALSE)
names(feature_dictionary) <- c("Feature", "Category", "Definition")
for (nm in names(macro_symbols)) {
  feature_dictionary <- rbind(feature_dictionary,
    data.frame(Feature = nm, Category = "Macro/Cross-asset",
               Definition = paste0("log(P / SMA20(P)) of ", macro_symbols[[nm]],
                                   ", forward-filled to crypto calendar, lagged ", MACRO_LAG_DAYS, " day(s)")),
    data.frame(Feature = paste0(nm, "_Return"), Category = "Macro/Cross-asset",
               Definition = paste0("daily log return of ", macro_symbols[[nm]],
                                   " (0 on non-trading days), lagged ", MACRO_LAG_DAYS, " day(s)")))
}
feature_dictionary$Information_Set <- "known at the close of forecast origin t (target is log volatility of day t+1)"

# ---------------------------------------------------------------------------
# 7. Apply to every coin, merge macro, save
# ---------------------------------------------------------------------------
calendar <- seq(start_date, end_date, by = "day")
macro_features <- build_macro_features(macro_raw, calendar)

feature_data_list <- lapply(names(raw_data_list), function(nm) {
  message("Engineering features for: ", nm)
  df <- engineer_features(raw_data_list[[nm]])
  df <- df %>% left_join(macro_features, by = "Date")
  df$Symbol <- nm
  df %>% relocate(Symbol, .after = Date)
})
names(feature_data_list) <- names(raw_data_list)

META_COLUMNS    <- c("Date", "Symbol", "Open", "High", "Low", "Close", "Volume",
                     "Target_Date", "Close_next", "Target_LogVol", "Sigma_raw")
FEATURE_COLUMNS <- intersect(feature_dictionary$Feature, names(feature_data_list[[1]]))
feature_dictionary <- feature_dictionary[feature_dictionary$Feature %in% FEATURE_COLUMNS, ]

for (nm in names(feature_data_list)) {
  fp <- file.path(out_dir, paste0(nm, "_features.csv"))
  write.csv(feature_data_list[[nm]], fp, row.names = FALSE)
}
master_df <- bind_rows(feature_data_list)
write.csv(master_df, file.path(out_dir, "all_coins_features.csv"), row.names = FALSE)
write.csv(feature_dictionary, file.path(out_dir, "00_feature_dictionary.csv"), row.names = FALSE)

# ---------------------------------------------------------------------------
# 8. Summary
# ---------------------------------------------------------------------------
cat("\n================ FEATURE ENGINEERING SUMMARY ================\n")
cat("Coins collected        :", paste(names(feature_data_list), collapse = ", "), "\n")
cat("Macro series           :", if (length(macro_raw)) paste(names(macro_raw), collapse = ", ") else "none", "\n")
cat("Date range requested   :", as.character(start_date), "to", as.character(end_date), "\n")
cat("Total rows (all coins) :", nrow(master_df), "\n")
cat("Engineered features    :", length(FEATURE_COLUMNS),
    "(54 coin-level + 3 HAR volatility + ", length(FEATURE_COLUMNS) - 57, " macro)\n")
cat("Target                 : Target_LogVol = log Parkinson volatility of day t+1\n")
cat("==============================================================\n")
