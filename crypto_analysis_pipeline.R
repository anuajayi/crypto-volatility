#############################################################################
# Cryptocurrency Analysis Pipeline 
# Optimization for Robust Regression in High-Dimensional Cryptocurrency Data"
#
# Run order:  source("crypto_analysis_pipeline.R")  (it sources  crypto_feature_engineering.R itself).
#
# Quick test: options(crypto.pipeline.mode = "fast") before sourcing runs
#             every section with very small search budgets (minutes).
#
# #############################################################################

# ---------------------------------------------------------------------------
# 0. Setup
# ---------------------------------------------------------------------------
core_packages <- c("quantmod", "TTR", "dplyr", "tidyr", "lubridate", "zoo", "e1071",
                   "tseries", "car", "MASS", "lmtest", "sandwich", "rpart", "ranger",
                   "gbm", "randomForest", "glmnet", "caret")
optional_packages <- c("xgboost", "rBayesianOptimization", "signal", "ncvreg")
to_install <- setdiff(c(core_packages, optional_packages), rownames(installed.packages()))
if (length(to_install)) try(install.packages(to_install, repos = "https://cloud.r-project.org"), silent = TRUE)

suppressPackageStartupMessages({
  for (p in core_packages) library(p, character.only = TRUE)
})
HAS <- vapply(optional_packages, requireNamespace, logical(1), quietly = TRUE)
if (!all(HAS)) message("Optional packages not available (affected steps are skipped or use fallbacks): ",
                       paste(names(HAS)[!HAS], collapse = ", "))
# MASS / caret mask dplyr verbs -- pin them explicitly
select <- dplyr::select; filter <- dplyr::filter; summarise <- dplyr::summarise
mutate <- dplyr::mutate; arrange <- dplyr::arrange

if (!dir.exists("crypto_output")) dir.create("crypto_output")

# ---------------------------------------------------------------------------
# 0b. Configuration (every value is exported to 00_config.csv)
# ---------------------------------------------------------------------------
PIPELINE_MODE <- getOption("crypto.pipeline.mode", "full")

CFG <- list(
  seed            = 2026,
  # TARGET: next-day log Parkinson volatility.
  # One-day target
  pf_constructions = c("Daily", "Band", "Weekly"),
  pf_hold_days     = 5,              # "Weekly": rebalance every pf_hold_days days, positions drift in between
  vm_band          = 0.25,           # "Band": trade a coin only if |target - current exposure| > vm_band
  # Fitness objective of the feature search: "mse" = per-coin
  # averaged CV mean squared error (default); "rank_ic" = minus the mean daily
  # rank IC across coins between CV forecasts and outcomes.
  fitness_objective = getOption("crypto.fitness", "mse"),
  coins           = c("BTC", "ETH", "BCH", "DASH", "XLM", "XRP", "XMR", "LTC"),
  # chronological split -- ALL coins appear in every split
  train_end       = as.Date("2024-09-30"),
  valid_end       = as.Date("2025-09-30"),
  test_end        = as.Date("2026-06-30"),
  # preprocessing
  scaling         = "robust",        # "robust" (median/IQR), "zscore", "minmax"
  clip_scaled     = 10,              # clip scaled predictors at +/- this value (NULL = none)
  # features in these log-volatility units are centred per coin
  # but divided by ONE scale shared by all coins (the pooled spread of the
  # within-coin deviations). With per-coin scales a pooled coefficient meant a
  # different pass-through of volatility for each coin (e.g. BTC vs DASH),
  # which left per-coin level biases. Set to character(0) for the old scaling.
  common_scale_cols = c("LogRV_d", "LogRV_w", "LogRV_m"),
  # Coin fixed effects. Predictors are scaled per coin, which
  # removes each coin's typical level, so a pooled model with one intercept
  # forecasts the same level for every coin (BTC too high, DASH too low for
  # volatility). With fixed effects every model is fitted to the target minus
  # the coin's TRAINING median and the median is added back to its forecasts.
  coin_fixed_effects = getOption("crypto.coin_fe", TRUE),
  use_bw_feature  = FALSE,           # add causal Butterworth-filtered return as predictor
  bw_order        = 3, bw_W = 0.05,  # W relative to Nyquist (0.5 cycles/day)
  # multi-strategy search (Sec. 7)
  ms = list(pop_size = 10, max_iter = 25, lambda2 = 0.1, lambda3 = 1, lambda4 = 0.1,
            vif_threshold = 10, corr_threshold = 0.9, cv_folds = 3, pc = 0.8,
            guide_top_frac = 0.10, guide_rate = 0.15, diversity_delta = 0.15,
            qid_theta = 0.10 * pi, qid_frac = 0.3,
            adaptive_gamma = 2, init_prob = 0.3,         # k gene: index into CFG$huber_k_grid
            ## lean configuration -- screen + seeding, penalties,
            ## GA operators, GSM and QID. OBL and adaptive mutation had no
            ## effect in the ablation and are off (still switchable).
            use_obl = FALSE, use_gsm = TRUE, use_qid = TRUE, use_adaptive_pm = FALSE,
            ## sequential k -- features searched with k = 1.345,
            ## then k chosen on CFG$huber_k_grid by forward-chaining CV.
            tune_k = FALSE),
  n_runs          = 15,              # search runs; with ms_final_rule = "stability" each run uses a date-subsample
  # --- cost controls
  early_stop_patience = 8,           # stop a run when the best fitness has not improved for 8 generations
  rlm_maxit_search  = 20,            # IRLS iterations inside the search (final models use 100)
  # Plain joint GA benchmark, after Huang & Wang (2006, ESWA 31:
  # 231-240): ONE binary chromosome holds the feature genes and the model's
  # parameter genes (there SVM C and gamma, here the Huber k), evolved by
  # selection, crossover and mutation. Faithful to the paper it searches ALL
  # features and its fitness is accuracy plus a feature-count term only. Deviation, to
  # avoid look-ahead: accuracy is forward-chaining CV on the training sample,
  # not accuracy on the test set. Search budget = ours (fair comparison).
  plain_ga_prescreen = FALSE,         # TRUE = same 12-feature LASSO screen as ours (matched-pool comparison)
  # the GA settings of Huang & Wang (2006): population 500; stop
  # at 600 generations or after 100 generations without improvement; two-point
  # crossover (rate 0.7); bit mutation (rate 0.02); roulette-wheel selection;
  # elitist replacement. The Huber k is binary-coded (k_bits bits mapped
  # linearly onto k_bounds), as their C and gamma are their fitness, maximised:
  #   fitness = W_A x accuracy + W_F x (sum_i C_i F_i)^(-1)
  # F_i = 1 if feature i is selected, C_i = its cost (1 for every feature
  # here: no feature is costlier to obtain). Their accuracy is SVM
  # classification accuracy in [0, 1]; for regression we use the
  # cross-validated R2 relative to the training-mean forecast, clipped at 0.
  # learner = "svr": as in the paper, an SVM (eps-regression, RBF kernel)
  # with C and gamma in the chromosome; "huber": our forecasting model, with
  # the Huber k in the chromosome. W_A, W_F and the C / gamma ranges must be
  # set to the paper's values.
  # Population, generations and the C range are REDUCED from the
  # paper's 500 / 600 / 100 and C <= 35000 (set for small classification data
  # sets) to keep run time practical on this panel (~70 features, ~12,000
  # rows); operators, rates and fitness are unchanged. State this in the paper.
  # Paper values: pop_size = 500, max_gen = 600, patience = 100, c_range = c(0.01, 35000).
  hw_ga = list(pop_size = 50, max_gen = 100, patience = 20, pc = 0.7, pm = 0.02,
               w_a = 0.8, w_f = 0.2, feature_cost = 1, learner = getOption("crypto.hw_learner", "huber"),
               k_bits = 10, k_bounds = c(0.25, 4.0),          # range of CFG$huber_k_grid
               c_bits = 20, c_range = c(0.01, 100), gamma_bits = 20, gamma_range = c(1e-4, 32),
               svr_max_train = 3000, init_prob = 0.5),
  # NOTE learner = "svr": one SVR fit on 3000 rows takes ~1-2 s for C <= 100
  # (up to ~9 s for C in the thousands), i.e. a few seconds per fitness
  # evaluation over 3 folds -- still hours at population 50 x 100 generations.
  hw_ga_stability_settings = "same",   # "same" = hw_ga settings in the 30 stability replicates;
                                       # "reduced" = population 30, 60 generations, patience 15
  screen_top        = 12,            # search only the 12 features that enter the LASSO path first (0 = no screen)
  # --- search refinements (every one can be switched off for comparison)
  one_se_rule       = FALSE,         # OFF by default. The validation ablation showed the rule
                                     # made single runs sparser but significantly less accurate and less
                                     # reproducible across seeds.
  seed_with_lasso   = TRUE,          # put LASSO-path supports into the initial population
  lasso_seed_frac   = 0.25,          # share of the initial population seeded from the LASSO path
  ms_final_rule     = "stability",   # "stability" (M&B subsample selection), "consensus" or "best_valid"
  consensus_pi      = 0.5,
  stability_empty_action = "intercept",  # no feature reaches pi: "intercept" or "top1"
  stability_final_pi = 0.6,          # keep features selected in >= 60% of subsample runs
  subsample_frac    = 0.5,           # Meinshausen & Buhlmann (2010): half-samples without replacement
  # options aimed at a more stable final feature set (all OFF by
  # default = the reported procedure; compare them with the exact measure below)
  stab_screen_once  = FALSE,         # LASSO pre-screen once on the whole training sample, not per half-sample
  stab_pairs        = FALSE,         # complementary pairs: half-sample A and its complement (Shah & Samworth, 2013)
  stab_cluster_r    = NA,            # e.g. 0.9: count frequencies per cluster of features with |Spearman| >= r;
                                     # a selected cluster is represented by its most frequently chosen member
  # Exact stability of OUR procedure: the WHOLE stability
  # procedure (n_runs searches + frequency rule) is repeated on the same
  # stability_B outer half-samples used for every benchmark selector, and the
  # Jaccard similarity of the resulting FINAL sets is reported. Cost: about
  # stability_B x the main selection time.
  exact_stability   = getOption("crypto.exact_stability", TRUE),
  exact_stability_variants = getOption("crypto.stab_variants", "all"),   # "reported" or "all"
  corr_screen_threshold = 0.95,      # drop one of each feature pair with |r| > 0.95 (training data) + exact aliases
  add_market_features = TRUE,        # market return, BTC return, market vol, market trend
  # stability selection (Sec. 7, 14)
  stability_B     = 30,
  stability_ms    = list(pop_size = 10, max_iter = 25),   # same budget as the main search
  stability_pi    = 0.6,
  # bootstrap
  block_length    = 20,              # days, moving-block bootstrap of dates
  coef_boot_B     = 500,
  metric_boot_B   = 1000,
  # Economic value of volatility forecasts (Sec. 19b, volatility target only):
  # volatility-managed portfolios (Moreira & Muir, 2017; Fleming, Kirby &
  # Ostdiek, 2001)
  vm_max_leverage = 2,               # cap on each coin's position (1 = no leverage)
  vm_cost_bps     = c(0, 5, 10, 25, 50),  # one-way cost per unit of turnover, basis points (cost curve)
  vm_main_cost_bps = 10,             # cost level used for tests and plots
  vm_gamma        = c(3, 10),        # relative risk aversion for certainty-equivalent returns
  vm_ann          = 365,             # crypto trades every day
  vm_boot_B       = 1000,            # circular block bootstrap of strategy differences
  # Model Confidence Set (Hansen, Lunde & Nason, 2011), Sec. 11 and 17
  mcs_B           = 1000, mcs_alpha = c(0.10, 0.25),
  vm_target       = "own",           # default: "own" = w_t = (1/forecast_t) / trailing mean of
                                     # (1/forecast) over the strategy's OWN past forecasts (validation +
                                     # test, up to vm_target_days, known at t) -> average exposure ~1 for
                                     # every strategy, so only the TIMING of the forecasts differs.
                                     # "trailing" = each coin's volatility over the past
                                     # vm_target_days (known at t), so exposure averages ~1 in any period;
                                     # "train" = training-period level (gave exposure > 1 when the test
                                     # period was calmer than training, confounding the comparison)
  vm_target_days  = 365, vm_target_min_obs = 120,
  # tuning (Sec. 10)
  tune_init       = 4, tune_iter = 6,
  # ONE grid for k, used by both stages -- the k gene of the
  # multi-strategy search is an index into this grid, and the final k of the
  # selected set is chosen on the same grid by the same CV criterion. Finer
  # at the low end (heavy tails); 5 and 6 dropped (k >= 4 is practically OLS).
  huber_k_grid    = c(0.25, 0.4, 0.5, 0.6, 0.75, 0.9, 1, 1.345, 1.5, 2, 2.5, 3, 4),
  # DM tests
  dm_losses       = c("squared", "absolute"),
  # conformal
  conformal_alpha = 0.05,
  # ablation (Sec. 15)
  ablation_seeds  = 20,              # 20 seeds, paired by seed across variants
  # robustness (Sec. 16)
  robust_seeds    = 3,
  robust_grids    = list(lambda2 = c(0.05, 0.1, 0.2), lambda3 = c(0.25, 0.5, 1, 2),
                         lambda4 = c(0.05, 0.1, 0.2), pop_size = c(5, 10, 20),
                         max_iter = c(15, 25, 50), vif_threshold = c(5, 10, 20),
                         corr_threshold = c(0.8, 0.9, 0.95), cv_folds = c(3, 5),
                         screen_top = c(8, 12, 16, 20, 24)),   # size of the LASSO pre-screen
  robust_windows  = c(Full = NA, Last730 = 730, Last365 = 365),
  # walk-forward (Sec. 17)
  wf_test_starts  = as.Date(c("2023-07-01", "2024-01-01", "2024-07-01",
                              "2025-01-01", "2025-07-01", "2026-01-01")),
  wf_test_months  = 6, wf_valid_months = 6,
  wf_n_runs       = 15,
  wf_ms           = list(pop_size = 10, max_iter = 25),
  wf_include_svm  = TRUE,
  # explainability (Sec. 18)
  explain_M          = 100,          
  explain_valid_rows = 2000,
  explain_include_svm = FALSE,       # SVM was ~72% of explainability compute and the least accurate model; set TRUE to include
  # coin-specific models (Sec. 19)
  coin_n_runs     = 20,             # subsample runs per coin
  coin_ms         = list(pop_size = 10, max_iter = 25),
  coin_stability_pi = 0.5,          # coin-level threshold (single-coin samples are small and noisy)
  coin_min_features = 0,            # Only features with frequency >= coin_stability_pi
                                    # enter; an empty set gives an intercept-only coin model. Set > 0 to restore the
                                    # earlier top-up (topped-up features are not covered by the stability bound).
  coin_max_features = 8,            # ... and at most this many
  fig_res         = 600
)

if (identical(PIPELINE_MODE, "fast")) {
  CFG$hw_ga <- utils::modifyList(CFG$hw_ga, list(pop_size = 12, max_gen = 6, patience = 3))
  CFG$ms$pop_size <- 8; CFG$ms$max_iter <- 4; CFG$n_runs <- 2
  CFG$stability_B <- 3; CFG$stability_ms <- list(pop_size = 6, max_iter = 3)
  CFG$coef_boot_B <- 20; CFG$metric_boot_B <- 30
  CFG$tune_init <- 3; CFG$tune_iter <- 1
  CFG$ablation_seeds <- 1; CFG$robust_seeds <- 1
  CFG$robust_grids <- list(lambda3 = c(0.5, 1), max_iter = c(3, 4), pop_size = c(6, 8), screen_top = c(8, 12))
  CFG$wf_test_starts <- as.Date(c("2025-07-01", "2026-01-01")); CFG$wf_n_runs <- 1
  CFG$wf_ms <- list(pop_size = 6, max_iter = 3)
  CFG$explain_M <- 4; CFG$explain_valid_rows <- 300
  CFG$n_runs <- 4
  CFG$coin_n_runs <- 3; CFG$coin_ms <- list(pop_size = 6, max_iter = 3)
  CFG$fig_res <- 100
}
user_cfg <- getOption("crypto.pipeline.cfg", NULL)        # optional overrides
if (!is.null(user_cfg)) CFG <- utils::modifyList(CFG, user_cfg)
CFG$target <- "volatility"                     # used only in labels
CFG$response <- "Target_LogVol"
if (identical(CFG$fitness_objective, "auto")) CFG$fitness_objective <- "mse"
stopifnot(CFG$fitness_objective %in% c("mse", "rank_ic"))
FITNESS_OBJECTIVE <- CFG$fitness_objective
## forecast horizon of the target (overlap of h-day targets) and purge length
FC_H <- 1L                                     # forecast horizon (days)
PURGE_DAYS <- 0L                               # no overlap for a one-day target
set.seed(CFG$seed)
RESULTS_DIR <- file.path("crypto_output", "results_volatility")
out_dir <- RESULTS_DIR
fig_dir <- file.path(out_dir, "figures")
dir.create(fig_dir, recursive = TRUE, showWarnings = FALSE)

flatten_cfg <- function(x, prefix = "") {
  bind_rows(lapply(names(x), function(nm) {
    val <- x[[nm]]; key <- if (nzchar(prefix)) paste0(prefix, ".", nm) else nm
    if (is.list(val)) return(flatten_cfg(val, key))
    data.frame(Parameter = key, Value = paste(format(val), collapse = ", "), stringsAsFactors = FALSE)
  }))
}
write.csv(flatten_cfg(CFG), file.path(out_dir, "00_config.csv"), row.names = FALSE)

# ---- stage timer (computational cost of the whole pipeline) ----------
STAGE_TIMES <- data.frame(Stage = character(0), Elapsed_sec = numeric(0))
.stage_t0 <- NULL; .stage_name <- NULL
stage_start <- function(name) { cat("\n", name, "\n", sep = ""); .stage_name <<- name; .stage_t0 <<- proc.time()[["elapsed"]] }
stage_end <- function() {
  if (is.null(.stage_t0)) return(invisible())
  STAGE_TIMES <<- rbind(STAGE_TIMES, data.frame(Stage = .stage_name,
                                                Elapsed_sec = proc.time()[["elapsed"]] - .stage_t0))
  .stage_t0 <<- NULL
}
## wall-clock seconds and CPU seconds (own process + forked children)
cpu_now <- function() { p <- proc.time(); sum(p[c("user.self", "sys.self", "user.child", "sys.child")], na.rm = TRUE) }
elapsed_of <- function(expr) { t0 <- proc.time()[["elapsed"]]; c0 <- cpu_now(); val <- expr
  list(value = val, sec = proc.time()[["elapsed"]] - t0, cpu = cpu_now() - c0) }

save_plot <- function(name, width, height, draw) {
  pdf(file.path(fig_dir, paste0(name, ".pdf")), width = width, height = height, pointsize = 12)
  try(draw(), silent = FALSE); dev.off()
  png(file.path(fig_dir, paste0(name, ".png")), width = width, height = height, units = "in",
      res = CFG$fig_res, pointsize = 12)
  try(draw(), silent = FALSE); dev.off()
}

# ---- parallel map: forks on macOS/Linux, sequential on Windows.
# Workers never fork again (nested calls run sequentially), and every task
# sets its own seed, so results do not depend on the number of cores.
N_CORES <- getOption("crypto.cores", max(1, parallel::detectCores() - 1))
if (.Platform$OS.type != "unix") N_CORES <- 1
message("Parallel workers: ", N_CORES)
par_lapply <- function(X, FUN) {
  if (N_CORES > 1 && !isTRUE(getOption("crypto.in_worker"))) {
    ## one BLAS thread per worker: N_CORES forks x multithreaded BLAS would
    ## oversubscribe the CPU and inflate every per-run time
    res <- parallel::mclapply(X, function(i) { options(crypto.in_worker = TRUE)
                                               if (requireNamespace("RhpcBLASctl", quietly = TRUE)) RhpcBLASctl::blas_set_num_threads(1)
                                               FUN(i) },
                              mc.cores = N_CORES, mc.preschedule = FALSE)
    bad <- vapply(res, inherits, logical(1), what = "try-error")
    if (any(bad)) stop("parallel task failed: ", as.character(res[[which(bad)[1]]]))
    res
  } else lapply(X, FUN)
}

`%||%` <- function(a, b) if (is.null(a)) b else a

# ---------------------------------------------------------------------------
# 1. Data collection + feature engineering
# ---------------------------------------------------------------------------
stage_start("1. Loading data and engineered features...")
if (file.exists("crypto_feature_engineering.R")) {
  source("crypto_feature_engineering.R")
} else stop("crypto_feature_engineering.R not found in working directory.")
out_dir <- RESULTS_DIR     # the feature script resets out_dir to crypto_output/
## Version check: the volatility target and HAR features come from the crypto_feature_engineering.R.
fe_cols <- names(feature_data_list[[1]])
need <- c("Target_LogVol", "LogRV_d", "LogRV_w", "LogRV_m")
if (length(setdiff(need, fe_cols)))
  stop("crypto_feature_engineering.R is an older version: missing column(s) ", paste(setdiff(need, fe_cols), collapse = ", "),
       ". Replace it with the latest crypto_feature_engineering.R (it builds Target_LogVol and the HAR features LogRV_d/_w/_m).")
if (!all(c("LogRV_d", "LogRV_w", "LogRV_m") %in% fe_cols))
  message("NOTE: HAR volatility features not found; they are left out of the predictor pool.")

missing_coins <- setdiff(CFG$coins, names(feature_data_list))
if (length(missing_coins)) {
  message("WARNING: coins not available and dropped: ", paste(missing_coins, collapse = ", "))
  CFG$coins <- intersect(CFG$coins, names(feature_data_list))
}
RESP <- CFG$response
## The no-change ("random walk") forecast is today's log volatility
## (persistence), kept unscaled in RW_pred; it is also the AR(1) variable.
AR_VAR <- "LogRV_d"
TARGET_LABEL <- "Next-day log Parkinson volatility"
panel_all <- bind_rows(feature_data_list[CFG$coins]) %>% arrange(Date, Symbol)
panel_all$RW_pred <- panel_all$LogRV_d
stage_end()

#############################################################################
# 2. Descriptive statistics and stationarity: levels vs returns
#############################################################################
stage_start("2. Descriptive statistics and stationarity tests (levels and returns)...")
describe_series <- function(x) {
  x <- suppressWarnings(as.numeric(x)); x <- x[is.finite(x)]
  if (length(x) < 3) return(data.frame(N = length(x), Mean = NA_real_, SD = NA_real_, Median = NA_real_, Skewness = NA_real_,
                                       Kurtosis = NA_real_, Shapiro_W = NA_real_, Shapiro_p = NA_real_,
                                       JarqueBera = NA_real_, JarqueBera_p = NA_real_))
  sw <- tryCatch(shapiro.test(if (length(x) > 5000) sample(x, 5000) else x), error = function(e) NULL)
  jb <- tryCatch(tseries::jarque.bera.test(x), error = function(e) NULL)
  data.frame(N = length(x), Mean = mean(x), SD = sd(x), Median = median(x),
             Skewness = e1071::skewness(x, type = 2), Kurtosis = e1071::kurtosis(x, type = 2),
             Shapiro_W = if (is.null(sw)) NA else unname(sw$statistic),
             Shapiro_p = if (is.null(sw)) NA else sw$p.value,
             JarqueBera = if (is.null(jb)) NA else unname(jb$statistic),
             JarqueBera_p = if (is.null(jb)) NA else jb$p.value)
}
stationarity_tests <- function(x) {
  x <- x[is.finite(x)]
  adf  <- tryCatch(suppressWarnings(tseries::adf.test(x)), error = function(e) NULL)
  kpss <- tryCatch(suppressWarnings(tseries::kpss.test(x, null = "Level")), error = function(e) NULL)
  data.frame(ADF_stat = if (is.null(adf)) NA else unname(adf$statistic),
             ADF_p = if (is.null(adf)) NA else adf$p.value,
             ADF_lag = if (is.null(adf)) NA else unname(adf$parameter),
             KPSS_stat = if (is.null(kpss)) NA else unname(kpss$statistic),
             KPSS_p = if (is.null(kpss)) NA else kpss$p.value)
}
desc_stats_table <- bind_rows(lapply(CFG$coins, function(cn) {
  d <- feature_data_list[[cn]]
  bind_rows(cbind(Symbol = cn, Series = "Close (level, USD)", describe_series(d$Close), stationarity_tests(d$Close)),
            cbind(Symbol = cn, Series = "Daily log return", describe_series(d$LogReturn), stationarity_tests(d$LogReturn)),
            if ("LogRV_d" %in% names(d))
              cbind(Symbol = cn, Series = "Daily log Parkinson volatility", describe_series(d$LogRV_d), stationarity_tests(d$LogRV_d)))
}))
desc_stats_table$Interpretation <- with(desc_stats_table, ifelse(
  ADF_p < 0.05 & KPSS_p > 0.05, "stationary (ADF rejects unit root, KPSS does not reject stationarity)",
  ifelse(ADF_p >= 0.05 & KPSS_p <= 0.05, "non-stationary (unit root not rejected, stationarity rejected)",
         "mixed evidence")))
write.csv(desc_stats_table, file.path(out_dir, "02_descriptive_and_stationarity.csv"), row.names = FALSE)
stage_end()

#############################################################################
# 3. Noise filtering: CAUSAL Butterworth low-pass filter
#    W is normalised to the Nyquist frequency of daily data (0.5 cycles/day):
#    f_c = W * 0.5 cycles/day; W = 0.05 -> f_c = 0.025 cycles/day (40-day period).
#############################################################################
stage_start("3. Causal Butterworth filter and ACF comparison...")
bw_cutoff_info <- data.frame(
  Order = CFG$bw_order, W_normalised = CFG$bw_W,
  Nyquist_cycles_per_day = 0.5, Cutoff_cycles_per_day = CFG$bw_W * 0.5,
  Cutoff_period_days = 1 / (CFG$bw_W * 0.5), Filter_type = "causal (one-sided) IIR, signal::filter",
  Used_in_modelling = CFG$use_bw_feature)
write.csv(bw_cutoff_info, file.path(out_dir, "03_butterworth_specification.csv"), row.names = FALSE)

causal_butterworth <- function(x, order = CFG$bw_order, W = CFG$bw_W) {
  if (!HAS[["signal"]]) return(rep(NA_real_, length(x)))
  x0 <- x; x0[!is.finite(x0)] <- 0
  bf <- signal::butter(order, W, type = "low")
  as.numeric(signal::filter(bf, x0))          # one-sided: y_t depends on x_s, s <= t only
}
acf_at <- function(x, lags) { a <- acf(x[is.finite(x)], lag.max = max(lags), plot = FALSE); a$acf[lags + 1] }
acf_summary_table <- bind_rows(lapply(CFG$coins, function(cn) {
  r <- feature_data_list[[cn]]$LogReturn
  r_c <- causal_butterworth(r)
  lags <- c(1, 2, 5, 10, 20)
  burn <- 60
  data.frame(Symbol = cn, Lag = lags,
             Lag_Type = ifelse(lags <= 2, "short (noise)", "long (structure)"),
             ACF_Unfiltered = acf_at(r[-seq_len(burn)], lags),
             ACF_Causal_Filtered = if (HAS[["signal"]]) acf_at(r_c[-seq_len(burn)], lags) else NA)
}))
write.csv(acf_summary_table, file.path(out_dir, "03_acf_comparison_summary.csv"), row.names = FALSE)

if (CFG$use_bw_feature && HAS[["signal"]]) {
  panel_all <- panel_all %>% group_by(Symbol) %>% arrange(Date, .by_group = TRUE) %>%
    mutate(LogReturn_BW = causal_butterworth(LogReturn)) %>% ungroup() %>% arrange(Date, Symbol)
  FEATURE_COLUMNS <- c(FEATURE_COLUMNS, "LogReturn_BW")
}
stage_end()

#############################################################################
# 4. Panel construction, chronological split (all 8 coins), robust scaling
#############################################################################
stage_start("4. Splitting by calendar date (all coins) and robust scaling...")
## Market-wide / regime features. All are known at the close of
## day t. HighVol is a CAUSAL regime flag: market volatility above its own
## expanding median (using dates <= t only).
if (CFG$add_market_features) {
  mkt <- panel_all %>% group_by(Date) %>%
    summarise(Mkt_Return = mean(LogReturn, na.rm = TRUE),
              BTC_Return = if (any(Symbol == "BTC")) LogReturn[Symbol == "BTC"][1] else NA_real_, .groups = "drop") %>%
    arrange(Date)
  mkt$Mkt_Return[!is.finite(mkt$Mkt_Return)] <- NA
  mkt$Mkt_Vol20 <- as.numeric(zoo::rollapplyr(mkt$Mkt_Return, 20, sd, fill = NA))
  mkt_index <- exp(cumsum(ifelse(is.na(mkt$Mkt_Return), 0, mkt$Mkt_Return)))
  mkt$Mkt_Trend50 <- log(mkt_index / TTR::SMA(mkt_index, 50))
  v <- mkt$Mkt_Vol20
  mkt$HighVol <- vapply(seq_along(v), function(i) if (is.na(v[i])) NA_real_ else as.numeric(v[i] > median(v[seq_len(i)], na.rm = TRUE)), numeric(1))
  panel_all <- panel_all %>% dplyr::select(-dplyr::any_of(c("Mkt_Return", "BTC_Return", "Mkt_Vol20", "Mkt_Trend50", "HighVol"))) %>%
    left_join(mkt, by = "Date") %>% arrange(Date, Symbol)
  new_mkt <- c("Mkt_Return", "BTC_Return", "Mkt_Vol20", "Mkt_Trend50")
  FEATURE_COLUMNS <- unique(c(FEATURE_COLUMNS, new_mkt))
  feature_dictionary <- rbind(feature_dictionary[, c("Feature", "Category", "Definition", "Information_Set")], data.frame(
    Feature = new_mkt, Category = "Market-wide / regime",
    Definition = c("equal-weighted mean log return of the coins on day t", "BTC log return on day t (systematic factor)",
                   "20-day SD of the market return", "log(market index / its 50-day SMA): bull/bear trend"),
    Information_Set = "known at the close of forecast origin t"))
  write.csv(feature_dictionary, file.path(out_dir, "00_feature_dictionary.csv"), row.names = FALSE)
}
CFG$no_scale_cols <- character(0)
if (exists("feature_dictionary")) {          # dictionary = the final predictor pool
  feature_dictionary <- feature_dictionary[!duplicated(feature_dictionary$Feature) & feature_dictionary$Feature %in% FEATURE_COLUMNS, ]
  feature_dictionary$Information_Set <- sub(" \\(target is log return t -> t\\+1\\)", "", feature_dictionary$Information_Set)
  write.csv(feature_dictionary, file.path(out_dir, "00_feature_dictionary.csv"), row.names = FALSE)
}
predictor_cols <- setdiff(FEATURE_COLUMNS, "Year")   # Year = deterministic trend, outside training range in test
message("Predictor pool: ", length(predictor_cols), " candidate features")

panel <- panel_all[complete.cases(panel_all[, c(predictor_cols, RESP, "Sigma_raw", "RW_pred", if (CFG$add_market_features) "HighVol")]), ]
panel <- panel[panel$Date <= CFG$test_end, ]
##with overlapping h-day targets the last PURGE_DAYS (= h - 1)
## days before each boundary are labelled "purged" and used nowhere: their
## targets would overlap the next sample's target window.
assign_split <- function(dates, train_end, valid_end, test_end, purge = PURGE_DAYS) {
  ifelse(dates <= train_end - purge, "train", ifelse(dates <= train_end, "purged",
         ifelse(dates <= valid_end - purge, "valid", ifelse(dates <= valid_end, "purged",
         ifelse(dates <= test_end, "test", NA_character_)))))
}
panel$Split <- assign_split(panel$Date, CFG$train_end, CFG$valid_end, CFG$test_end)

fit_scaler <- function(train_df, cols, method = "robust") {
  bind_rows(lapply(split(train_df, train_df$Symbol), function(d) {
    bind_rows(lapply(cols, function(cn) {
      x <- d[[cn]]
      if (method == "robust") {
        ctr <- median(x, na.rm = TRUE); sc <- IQR(x, na.rm = TRUE)
        if (!is.finite(sc) || sc == 0) sc <- mad(x, na.rm = TRUE)
      } else if (method == "zscore") {
        ctr <- mean(x, na.rm = TRUE); sc <- sd(x, na.rm = TRUE)
      } else if (method == "minmax") {
        ctr <- min(x, na.rm = TRUE); sc <- max(x, na.rm = TRUE) - ctr
      } else stop("unknown scaling method")
      if (!is.finite(sc) || sc == 0) sc <- sd(x, na.rm = TRUE)
      if (!is.finite(sc) || sc == 0) sc <- 1
      data.frame(Symbol = d$Symbol[1], Feature = cn, Center = ctr, Scale = sc)
    }))
  })) -> params
  ## common scale for log-volatility features (training rows only)
  for (cn in intersect(CFG$common_scale_cols %||% character(0), cols)) {
    ctr <- params$Center[params$Feature == cn]; names(ctr) <- params$Symbol[params$Feature == cn]
    dev <- train_df[[cn]] - ctr[train_df$Symbol]
    sc <- switch(method, robust = IQR(dev, na.rm = TRUE), zscore = sd(dev, na.rm = TRUE), NA_real_)
    if (is.finite(sc) && sc > 0) params$Scale[params$Feature == cn] <- sc
  }
  ## ranked (within-date) features: identity transform
  nsc <- intersect(CFG$no_scale_cols %||% character(0), cols)
  if (length(nsc)) { params$Center[params$Feature %in% nsc] <- 0; params$Scale[params$Feature %in% nsc] <- 1 }
  params
}
apply_scaler <- function(df, params, cols, clip = CFG$clip_scaled) {
  for (sym in unique(df$Symbol)) {
    idx <- which(df$Symbol == sym); pp <- params[params$Symbol == sym, ]
    for (cn in cols) {
      j <- match(cn, pp$Feature)
      z <- (df[[cn]][idx] - pp$Center[j]) / pp$Scale[j]
      if (!is.null(clip)) z <- pmin(pmax(z, -clip), clip)
      df[[cn]][idx] <- z
    }
  }
  df
}
## Coin fixed effects: offsets = each coin's TRAINING median of
## the target (training rows only, so no look-ahead; re-estimated in every
## walk-forward window). The response and the no-change benchmark are both
## shifted by the offset, so every model learns deviations from the coin's
## level; compare_models() adds the offset back, so all reported forecasts,
## metrics and plots are on the original scale.
add_coin_fe <- function(df, train_mask) {
  df$CoinOffset <- 0
  if (!isTRUE(CFG$coin_fixed_effects)) return(df)
  off <- tapply(df[[RESP]][train_mask], df$Symbol[train_mask], median, na.rm = TRUE)
  df$CoinOffset <- as.numeric(off[df$Symbol])
  df$CoinOffset[!is.finite(df$CoinOffset)] <- 0
  df[[RESP]] <- df[[RESP]] - df$CoinOffset
  df$RW_pred <- df$RW_pred - df$CoinOffset
  df
}
make_scaled_splits <- function(panel_df, cols, train_mask, method = CFG$scaling) {
  params <- fit_scaler(panel_df[train_mask, ], cols, method)
  list(data = add_coin_fe(apply_scaler(panel_df, params, cols), train_mask), params = params)
}
sc <- make_scaled_splits(panel, predictor_cols, panel$Split == "train", CFG$scaling)
panel_s <- sc$data
write.csv(sc$params, file.path(out_dir, "04_scaling_parameters_train_only.csv"), row.names = FALSE)
if (isTRUE(CFG$coin_fixed_effects))
  write.csv(panel_s %>% filter(Split == "train") %>% group_by(Symbol) %>% summarise(Coin_Offset_Train_Median = first(CoinOffset), .groups = "drop"),
            file.path(out_dir, "04_coin_fixed_effects_train_only.csv"), row.names = FALSE)

train_d <- panel_s %>% filter(Split == "train") %>% arrange(Date, Symbol)
valid_d <- panel_s %>% filter(Split == "valid") %>% arrange(Date, Symbol)
test_d  <- panel_s %>% filter(Split == "test")  %>% arrange(Date, Symbol)
split_summary <- panel_s %>% filter(!is.na(Split)) %>% group_by(Split, Symbol) %>%
  summarise(N = n(), From = min(Date), To = max(Date), .groups = "drop")
write.csv(split_summary, file.path(out_dir, "04_split_summary.csv"), row.names = FALSE)
print(as.data.frame(split_summary %>% group_by(Split) %>% summarise(N = sum(N), From = min(From), To = max(To))))

# equal weight per coin in the pooled fit (rows per coin can differ slightly)
coin_weights <- function(sym) { w <- as.numeric(1 / table(sym)[sym]); w / mean(w) }
w_train <- coin_weights(train_d$Symbol)
## Data diagnostic -- is there ANY univariate signal? For each
## candidate predictor: pooled Spearman correlation with the target in the
## training and validation samples, and a Newey-West t-statistic of the
## standardised slope in training (lag covers the h-day overlap across coins).
## A feature the selector should keep must show a sizeable, significant
## training correlation with the SAME sign in validation.
univ_diag <- bind_rows(lapply(predictor_cols, function(f) {
  x <- train_d[[f]]; y <- train_d[[RESP]]; ok <- is.finite(x) & is.finite(y)
  if (sum(ok) < 50 || sd(x[ok]) == 0) return(NULL)
  fit <- lm(y[ok] ~ as.numeric(scale(x[ok])))
  se <- tryCatch(sqrt(sandwich::NeweyWest(fit, lag = max(FC_H, 1) * length(CFG$coins) + length(CFG$coins), prewhite = FALSE)[2, 2]),
                 error = function(e) NA_real_)
  xv <- valid_d[[f]]; yv <- valid_d[[RESP]]; okv <- is.finite(xv) & is.finite(yv)
  rt <- suppressWarnings(cor(x[ok], y[ok], method = "spearman"))
  rv <- if (sum(okv) > 20 && sd(xv[okv]) > 0) suppressWarnings(cor(xv[okv], yv[okv], method = "spearman")) else NA_real_
  data.frame(Feature = f, Spearman_TRAIN = rt, Slope_t_HAC_TRAIN = coef(fit)[2] / se,
             Spearman_VALID = rv, Same_Sign = sign(rt) == sign(rv))
})) %>% mutate(p_HAC_TRAIN = 2 * pnorm(-abs(Slope_t_HAC_TRAIN)), p_BH = p.adjust(p_HAC_TRAIN, "BH"),
               R2_univariate_TRAIN_pct = 100 * Spearman_TRAIN^2) %>% arrange(p_HAC_TRAIN)
write.csv(univ_diag, file.path(out_dir, "07c_univariate_predictability_TRAIN_VALID.csv"), row.names = FALSE)
message("Univariate predictability: ", sum(univ_diag$p_BH < 0.05, na.rm = TRUE), " of ", nrow(univ_diag),
        " predictors significant in training (BH 5%); of these ", sum(univ_diag$p_BH < 0.05 & univ_diag$Same_Sign, na.rm = TRUE),
        " keep their sign in validation")

## Collinearity pre-screen, TRAINING data only. Features are
## ranked by |Spearman| with the target. A feature is dropped if |r| > threshold
## with a better-ranked feature already kept. Exact linear dependences among
## more than two columns (e.g. MACD_Hist = MACD - MACD_Signal,
## WilliamsR = 100 * (Stoch_K - 1)) are then removed by a pivoted QR. Every
## method (ours and all benchmarks) uses the same screened pool.
prescreen_collinear <- function(df, cols, thr) {
  cols <- cols[vapply(cols, function(f) sd(df[[f]]) > 0, logical(1))]
  rho <- vapply(cols, function(f) abs(suppressWarnings(cor(df[[f]], df[[RESP]], method = "spearman"))), numeric(1))
  rho[!is.finite(rho)] <- 0
  ord <- cols[order(-rho)]
  C <- abs(suppressWarnings(cor(as.matrix(df[, ord]))))
  keep <- character(0); dropped <- list()
  for (f in ord) {
    hit <- keep[C[f, keep] > thr]
    if (length(hit)) dropped[[f]] <- data.frame(Dropped = f, Reason = paste0("|r| > ", thr), Correlated_With = hit[1], Abs_r = C[f, hit[1]])
    else keep <- c(keep, f)
  }
  q <- qr(scale(as.matrix(df[, keep])), tol = 1e-7)
  if (q$rank < length(keep)) {
    al <- keep[q$pivot[(q$rank + 1):length(keep)]]
    dropped[["alias"]] <- data.frame(Dropped = al, Reason = "exact linear combination of kept features", Correlated_With = NA, Abs_r = NA)
    keep <- setdiff(keep, al)
  }
  list(keep = intersect(cols, keep), dropped = bind_rows(dropped))
}
screen <- prescreen_collinear(train_d, predictor_cols, CFG$corr_screen_threshold)
write.csv(screen$dropped, file.path(out_dir, "04b_collinearity_prescreen_dropped.csv"), row.names = FALSE)
message("Collinearity pre-screen: ", length(predictor_cols), " -> ", length(screen$keep), " candidate features (dropped: ",
        paste(screen$dropped$Dropped, collapse = ", "), ")")
predictor_cols <- screen$keep
stage_end()

#############################################################################
# 5. Outliers, correlations, VIF and PCA -- TRAINING data only
#############################################################################
stage_start("5. Outliers, correlation, VIF and PCA on training data...")
detect_outliers_iqr <- function(x, k = 1.5) {
  q <- quantile(x, c(0.25, 0.75), na.rm = TRUE); i <- q[2] - q[1]
  which(x < q[1] - k * i | x > q[2] + k * i)
}
raw_train <- panel %>% filter(Split == "train")
outlier_table <- bind_rows(lapply(CFG$coins, function(cn) {
  d <- raw_train[raw_train$Symbol == cn, ]
  bind_rows(lapply(c(RESP, setdiff(predictor_cols, c("Month", "DayOfWeek", "Quarter"))), function(f) {
    data.frame(Symbol = cn, Feature = f, N_Outliers = length(detect_outliers_iqr(d[[f]])),
               Pct_Outliers = 100 * length(detect_outliers_iqr(d[[f]])) / nrow(d))
  }))
}))
write.csv(outlier_table, file.path(out_dir, "05_outliers_iqr_train.csv"), row.names = FALSE)

correlation_table <- bind_rows(lapply(c("Pooled", CFG$coins), function(cn) {
  d <- if (cn == "Pooled") train_d else train_d[train_d$Symbol == cn, ]
  data.frame(Symbol = cn, Feature = predictor_cols,
             Pearson = sapply(predictor_cols, function(f) suppressWarnings(cor(d[[f]], d[[RESP]]))),
             Spearman = sapply(predictor_cols, function(f) suppressWarnings(cor(d[[f]], d[[RESP]], method = "spearman"))))
}))
write.csv(correlation_table, file.path(out_dir, "05_correlation_with_target_train.csv"), row.names = FALSE)

vif_from_cor <- function(Xs) {
  if (ncol(Xs) < 2) return(setNames(rep(1, ncol(Xs)), colnames(Xs)))
  R <- suppressWarnings(cor(Xs))
  v <- tryCatch(diag(solve(R)), error = function(e) setNames(rep(Inf, ncol(Xs)), colnames(Xs)))
  setNames(as.numeric(v), colnames(Xs))
}
vif_analysis <- function(df, predictors) {
  if (!length(predictors)) return(data.frame(Feature = character(0), VIF = numeric(0), Aliased = logical(0)))
  Xs <- as.matrix(df[, predictors, drop = FALSE])
  keep <- apply(Xs, 2, function(z) sd(z) > 0)
  v <- setNames(rep(NA_real_, length(predictors)), predictors)
  if (sum(keep) >= 2) {
    qrx <- qr(scale(Xs[, keep, drop = FALSE]))
    indep <- colnames(Xs[, keep, drop = FALSE])[qrx$pivot[seq_len(qrx$rank)]]
    v[indep] <- vif_from_cor(Xs[, indep, drop = FALSE])
  } else if (sum(keep) == 1) v[keep] <- 1
  data.frame(Feature = predictors, VIF = as.numeric(v), Aliased = is.na(v)) %>% arrange(desc(VIF))
}
vif_pool <- vif_analysis(train_d, predictor_cols)
write.csv(vif_pool, file.path(out_dir, "05_vif_candidate_pool_train.csv"), row.names = FALSE)

pca <- prcomp(as.matrix(train_d[, predictor_cols]), center = TRUE, scale. = TRUE)
var_exp <- pca$sdev^2 / sum(pca$sdev^2)
pca_table <- data.frame(Component = seq_along(var_exp), VarExplained = var_exp, CumVar = cumsum(var_exp))
pca_table$N_Components_95pct <- which(cumsum(var_exp) >= 0.95)[1]
write.csv(pca_table, file.path(out_dir, "05_pca_train.csv"), row.names = FALSE)
stage_end()

#############################################################################
# 6. Evaluation metrics: MSE, Spearman, RGA, ...
#############################################################################
# Rank Graduation Accuracy (Giudici & Raffinetti; Babaei, Giudici & Raffinetti
# 2025). Observations are ordered by the PREDICTED values and the resulting
# concordance curve of the observed values is compared with the Lorenz
# (best ordering) and dual Lorenz (worst ordering) curves:
#   RGA = (C - L') / (L - L'),  C = sum_i i * y_[order(yhat)]_i ,
#   L = sum_i i * y_(i) (ascending), L' = sum_i i * y_(n+1-i) (descending).
# RGA = 1: predictions rank the outcomes perfectly; 0: reverse order;
# a constant forecast (e.g. random walk r_hat = 0) gives RGA = 0.5. Ties in
# yhat are handled by averaging y within tie groups. RGA is invariant to
# adding a constant to y, so it is well defined for returns.
rga <- function(y, yhat) {
  ok <- is.finite(y) & is.finite(yhat); y <- y[ok]; yhat <- yhat[ok]
  n <- length(y); if (n < 2) return(NA_real_)
  ystar <- ave(y, factor(yhat), FUN = mean)
  i <- seq_len(n)
  conc <- sum(i * ystar[order(yhat)])
  inc <- sum(i * sort(y)); dec <- sum(i * sort(y, decreasing = TRUE))
  if (inc == dec) return(NA_real_)
  (conc - dec) / (inc - dec)
}
safe_spearman <- function(a, p) {
  ok <- is.finite(a) & is.finite(p)
  if (sum(ok) < 3 || sd(p[ok]) == 0 || sd(a[ok]) == 0) return(NA_real_)
  suppressWarnings(cor(a[ok], p[ok], method = "spearman"))
}
# rw = the no-change forecast (0 for returns; today's log vol for volatility).
# R2_OOS_vs_RW = 1 - SSE(model) / SSE(no-change). Directional accuracy = share
# of days on which the model gets the SIGN OF THE CHANGE relative to the
# no-change forecast right (for returns: the sign of the return).
## off: coin fixed-effect offsets of the rows. Data frames used
## for fitting hold the target and benchmark minus the offset; adding it back
## leaves every error-based metric unchanged but keeps pooled rank metrics
## (Spearman, RGA) on the original scale, comparable with Sec. 10.
forecast_metrics <- function(a, p, rw = 0, off = 0) {
  off <- rep_len(off, length(a)); a <- a + off; p <- p + off
  rw <- rep_len(rw, length(a)) + off
  ok <- is.finite(a) & is.finite(p) & is.finite(rw); a <- a[ok]; p <- p[ok]; rw <- rw[ok]
  dp <- p - rw; da <- a - rw; nz <- dp != 0
  c(N = length(a), MSE = mean((a - p)^2), RMSE = sqrt(mean((a - p)^2)), MAE = mean(abs(a - p)),
    R2_OOS_vs_RW = 1 - sum((a - p)^2) / sum((a - rw)^2),
    Spearman = safe_spearman(a, p), RGA = rga(a, p),
    Directional_Accuracy = if (any(nz)) mean(sign(dp[nz]) == sign(da[nz])) else NA_real_)
}
# moving-block bootstrap over DATES (all coins of a date move together)
block_bootstrap_dates <- function(dates, block_length = CFG$block_length) {
  ud <- sort(unique(dates)); n <- length(ud); bl <- min(block_length, n)
  nb <- ceiling(n / bl)
  starts <- sample.int(n - bl + 1, nb, replace = TRUE)
  ud[as.vector(vapply(starts, function(s) s:(s + bl - 1), numeric(bl)))[seq_len(n)]]
}
rows_for_dates <- function(df_dates, chosen_dates) {
  idx_by_date <- split(seq_along(df_dates), as.character(df_dates))
  unlist(idx_by_date[as.character(chosen_dates)], use.names = FALSE)
}

#############################################################################
# 7. Multi-Strategy Integration: joint feature selection + Huber k
#############################################################################
# Forward-chaining CV over DATES: dates are cut into (cv_folds + 1)
# contiguous blocks. Fold j trains on blocks 1..j and validates on block j+1,
# so the model never trains on data later than the data it is scored on.
## Purged folds -- training dates within PURGE_DAYS of the start of
## the validation block are dropped (overlapping h-day targets).
make_cv_folds <- function(dates, cv_folds, purge = PURGE_DAYS) {
  ud <- sort(unique(dates)); di <- match(dates, ud)
  blk <- cut(seq_along(ud), cv_folds + 1, labels = FALSE)[di]
  lapply(seq_len(cv_folds), function(j) {
    first_test <- min(di[blk == j + 1])
    list(train = which(blk <= j & di < first_test - purge), test = which(blk == j + 1)) })
}
## Huber M-estimator used INSIDE the search. Same algorithm as
## MASS::rlm(psi = psi.huber, scale.est = "MAD", wt.method = "case", init =
## "ls"): weighted LS start, weighted-MAD scale re-estimated each iteration,
## IRLS until the relative change of the residuals is < 1e-4 (rlm's rule).
## Identical coefficients (checked to 1e-15) at ~1.5x the speed: no formula /
## object overhead, normal equations instead of QR (p <= 13 columns).
## When all weights are equal (balanced panel with coin weights)
## the cumulative weight curve does not depend on the sort order, so the two
## order statistics needed are found with a partial sort (quickselect) instead
## of a full sort -- the same arithmetic, so the same value bit for bit.
wmad_fast <- function(r, w, ax = abs(r)) {
  N <- length(ax)
  if (w[1L] == w[N] && all(w == w[1L])) {
    pw <- cumsum(rep.int(w[1L], N)); pw <- pw / pw[N]; n <- sum(pw < 0.5)
    if (pw[n + 1L] > 0.5) return(sort.int(ax, partial = n + 1L)[n + 1L] / 0.6745)
    v <- sort.int(ax, partial = c(n + 1L, n + 2L))
    return((v[n + 1L] + v[n + 2L]) / (2 * 0.6745))
  }
  o <- order(ax, method = "radix"); ax <- ax[o]
  pw <- cumsum(w[o]); pw <- pw / pw[length(pw)]; n <- sum(pw < 0.5)
  if (pw[n + 1L] > 0.5) ax[n + 1L] / 0.6745 else (ax[n + 1L] + ax[n + 2L]) / (2 * 0.6745) }
rlm_fit_matrix <- function(Xtr, ytr, k, w, maxit = CFG$rlm_maxit_search, acc = 1e-4) {
  X1 <- cbind(1, Xtr); XW <- X1 * w
  b <- solve(crossprod(XW, X1), crossprod(XW, ytr)); r <- drop(ytr - X1 %*% b)
  for (it in seq_len(maxit)) {
    ar <- abs(r); sc <- wmad_fast(r, w, ar); if (!is.finite(sc) || sc <= 0) break
    XW <- X1 * (w * pmin(1, k * sc / pmax(ar, 1e-300)))
    b <- solve(crossprod(XW, X1), crossprod(XW, ytr)); rn <- drop(ytr - X1 %*% b)
    d <- sqrt(sum((r - rn)^2) / max(1e-20, sum(r^2))); r <- rn
    if (d < acc) break
  }
  list(coefficients = drop(b))
}

compute_fitness_ms <- function(bin_vec, X, y, feature_names, k = 1.345, folds,
                               lambda2 = 0.1, lambda3 = 1, lambda4 = 0.1,
                               vif_threshold = 10, corr_threshold = 0.9,
                               weights = NULL, groups = NULL, sigma = NULL, return_components = FALSE,
                               dates = NULL, objective = FITNESS_OBJECTIVE,
                               .y_var = NULL, ...) {
  if (identical(objective, "rank_ic") && is.null(dates)) objective <- "mse"   # IC needs dates
  inf_ret <- if (return_components) list(fitness = Inf, mse_cv = NA_real_, mse_se = NA_real_, vif_penalty = NA_real_,
                                         corr_penalty = NA_real_, complexity_penalty = NA_real_) else Inf
  S <- which(bin_vec == 1)
  if (length(S) == 0) return(inf_ret)
  p <- length(feature_names)
  Xs <- X[, S, drop = FALSE]
  w <- if (is.null(weights)) rep(1, length(y)) else weights
  g <- if (is.null(groups)) rep("ALL", length(y)) else as.character(groups)
  if (nrow(Xs) < ncol(Xs) + 10) return(inf_ret)
  vif_pen <- 0; corr_pen <- 0
  if (length(S) > 1) {
    cm <- suppressWarnings(cor(Xs)); diag(cm) <- 0
    if (any(abs(cm) > 0.9999, na.rm = TRUE)) return(inf_ret)  # exact duplicate pair
    viol <- pmax(abs(cm) - corr_threshold, 0); corr_pen <- sum(viol) / 2
  }
  ## VIF only adds information beyond the pairwise penalty when |S| >= 3
  ## (for two features VIF = 1 / (1 - r^2) is a function of r alone).
  if (length(S) >= 3) {
    v <- vif_from_cor(Xs)
    if (any(!is.finite(v))) return(inf_ret)                    # exactly collinear subset
    if (max(v) > vif_threshold) vif_pen <- max(v) - vif_threshold
  }

  ## MSE_cv: forward-chaining folds; within each fold the per-COIN weighted
  ## MSE is averaged with equal weight per coin
  ## If sigma is given, Huber is fitted to the volatility-standardised target
  ## y / sigma_t and forecasts are rescaled by sigma_t; the MSE is always
  ## measured on the original return scale.
  mse_folds <- vapply(folds, function(f) {
    ytr <- if (is.null(sigma)) y[f$train] else y[f$train] / sigma[f$train]
    fit <- tryCatch(rlm_fit_matrix(Xs[f$train, , drop = FALSE], ytr, k, w[f$train]),
                    error = function(e) NULL)
    if (is.null(fit) || any(!is.finite(coef(fit)))) return(NA_real_)
    pred <- as.numeric(cbind(1, Xs[f$test, , drop = FALSE]) %*% coef(fit))
    if (!is.null(sigma)) pred <- pred * sigma[f$test]
    if (identical(objective, "rank_ic")) {
      ## minus the mean daily cross-sectional Spearman correlation (rank IC)
      yt <- y[f$test]; dt <- dates[f$test]
      ic <- vapply(split(seq_along(yt), dt), function(ix) {
        if (length(ix) < 3 || sd(pred[ix]) == 0 || sd(yt[ix]) == 0) NA_real_
        else suppressWarnings(cor(pred[ix], yt[ix], method = "spearman")) }, numeric(1))
      return(if (sum(is.finite(ic)) < 10) NA_real_ else -mean(ic, na.rm = TRUE))
    }
    se <- (y[f$test] - pred)^2; wt <- w[f$test]
    mean(rowsum(se * wt, g[f$test], reorder = FALSE)[, 1L] / rowsum(wt, g[f$test], reorder = FALSE)[, 1L])
  }, numeric(1))
  if (any(!is.finite(mse_folds))) return(inf_ret)
  mse_cv <- mean(mse_folds)
  mse_se <- if (length(mse_folds) > 1) sd(mse_folds) / sqrt(length(mse_folds)) else 0

  ## degenerate-fit guard (kept; with a return target it should never bind)
  yv <- if (is.null(.y_var)) var(y) else .y_var
  if (!identical(objective, "rank_ic") && is.finite(yv) && yv > 0 && mse_cv / yv < 1e-6) return(inf_ret)
  ## The MSE is measured in squared daily-return units (~1e-3). Penalties are
  ## multiplied by var(y) so that the lambda weights keep the same meaning
  ## whatever the scale of the target.
  scale_pen <- if (is.finite(yv) && yv > 0) yv else 1
  ## With the rank-IC objective the penalties are put on the IC scale: the SD
  ## of one day's Spearman correlation across n coins under no signal is about
  ## 1 / sqrt(n - 1) (0.38 for 8 coins), so lambda keeps a comparable meaning.
  if (identical(objective, "rank_ic")) scale_pen <- 1 / sqrt(max(mean(table(dates)) - 1, 1))
  comp_pen <- length(S) / p
  fit_val <- mse_cv + scale_pen * (lambda2 * vif_pen + lambda3 * corr_pen + lambda4 * comp_pen)
  if (return_components)
    list(fitness = fit_val, mse_cv = mse_cv, mse_se = mse_se, vif_penalty = scale_pen * lambda2 * vif_pen,
         corr_penalty = scale_pen * lambda3 * corr_pen, complexity_penalty = scale_pen * lambda4 * comp_pen)
  else structure(fit_val, mse_se = mse_se)
}

population_hamming_diversity <- function(pop_bits) {   
  n <- nrow(pop_bits); if (n < 2) return(0)
  rs <- rowSums(pop_bits)
  d <- outer(rs, rs, "+") - 2 * tcrossprod(pop_bits)      # Hamming distance for 0/1 rows
  mean(d[upper.tri(d)]) / ncol(pop_bits)
}

# Component switches allow the ablation study of Sec. 15:
#   use_obl, use_gsm, use_qid, use_adaptive_pm, tune_k
#   -> all FALSE except tune_k = TRUE is a plain joint GA in the spirit of
#      Huang & Wang (2006): features + hyperparameter in one chromosome.
multi_strategy_feature_selection <- function(X, y, feature_names, dates,
                                             pop_size = 20, max_iter = 60,
                                             lambda2 = 0.1, lambda3 = 1, lambda4 = 0.1,
                                             vif_threshold = 10, corr_threshold = 0.9, cv_folds = 3,
                                             pc = 0.8, pm = NULL, guide_top_frac = 0.10, guide_rate = 0.15,
                                             diversity_delta = 0.15, qid_theta = 0.10 * pi, qid_frac = 0.3,
                                             k_grid = CFG$huber_k_grid, adaptive_gamma = 2,
                                             init_prob = 0.3,
                                             use_obl = FALSE, use_gsm = TRUE, use_qid = TRUE,
                                             use_adaptive_pm = FALSE, tune_k = TRUE, k_fixed = 1.345,
                                             one_se_rule = FALSE, seed_with_lasso = FALSE, lasso_seed_frac = 0.25,
                                             patience = NULL,
                                             sigma = NULL,
                                             weights = NULL, groups = NULL, seed = 42, verbose = FALSE) {
  set.seed(seed)
  t_start <- proc.time()[["elapsed"]]
  X <- as.matrix(X); p <- length(feature_names)
  if (is.null(pm)) pm <- 1 / p
  ## The k gene holds an INDEX into k_grid (the same grid used to
  ## choose the final k), so both stages search the same domain with the same
  ## criterion. Genetic moves on k are steps along the grid.
  k_col <- p + 1; nK <- length(k_grid)
  k_of <- function(ch) if (tune_k) k_grid[ch[k_col]] else k_fixed
  folds <- make_cv_folds(dates, cv_folds)
  n_evals <- 0
  ## archive of every evaluated (subset, k): needed for the one-standard-error rule
  ## (preallocated, doubled when full, trimmed at the end)
  n_arch <- 0L; cap <- 256L
  arch_key <- character(cap); arch_fit <- numeric(cap); arch_se <- numeric(cap)
  arch_size <- integer(cap); arch_k <- numeric(cap)
  y_var_const <- var(y)
  ## Memoization: a (subset, k rounded to 0.01) pair already evaluated is
  ## returned from the cache instead of refitting (elites, OBL opposites and
  ## guided-search offspring revisit the same subsets often).
  cache <- new.env(hash = TRUE); n_cache_hits <- 0
  fitness_of <- function(ch) {
    kk <- k_of(ch); bits <- paste(ch[1:p], collapse = "")
    key <- paste0(bits, "|", kk)
    if (!is.null(cache[[key]])) { n_cache_hits <<- n_cache_hits + 1; return(cache[[key]]) }
    n_evals <<- n_evals + 1
    f <- compute_fitness_ms(ch[1:p], X, y, feature_names, k = kk,
                            folds = folds, lambda2 = lambda2, lambda3 = lambda3, lambda4 = lambda4,
                            vif_threshold = vif_threshold, corr_threshold = corr_threshold,
                            weights = weights, groups = groups, sigma = sigma, dates = dates,
                            .y_var = y_var_const)
    if (is.finite(f)) {
      if (n_arch == cap) {
        cap <<- 2L * cap; length(arch_key) <<- cap; length(arch_fit) <<- cap
        length(arch_se) <<- cap; length(arch_size) <<- cap; length(arch_k) <<- cap
      }
      n_arch <<- n_arch + 1L
      arch_key[n_arch] <<- bits; arch_fit[n_arch] <<- as.numeric(f)
      arch_se[n_arch] <<- attr(f, "mse_se"); arch_size[n_arch] <<- as.integer(sum(ch[1:p]))
      arch_k[n_arch] <<- kk
    }
    assign(key, as.numeric(f), envir = cache)
    as.numeric(f)
  }
  clip_i <- function(i) as.integer(min(max(round(i), 1), nK))          # keep the k index on the grid

  ## Phase 1: initialisation (+ opposition-based learning)
  pop <- matrix(NA_real_, pop_size, p + 1)
  pop[, 1:p] <- matrix(rbinom(pop_size * p, 1, init_prob), pop_size, p)
  for (i in seq_len(pop_size)) if (sum(pop[i, 1:p]) == 0) pop[i, sample(p, 1)] <- 1
  pop[, k_col] <- if (tune_k) sample.int(nK, pop_size, replace = TRUE) else k_fixed
  ## LASSO-path seeding: distinct supports along the regularisation path are
  ## placed in part of the initial population, so the search starts from
  ## (at least) the solutions a convex sparse method would find and refines
  ## them jointly with k. The rest of the population stays random.
  if (seed_with_lasso) {
    ylas <- if (is.null(sigma)) y else y / sigma
    path <- tryCatch(glmnet::glmnet(X, ylas, alpha = 1, nlambda = 60), error = function(e) NULL)
    if (!is.null(path)) {
      B <- as.matrix(path$beta) != 0
      sizes <- colSums(B)
      sup <- unique(lapply(which(sizes >= 1 & sizes <= max(3, p / 4)), function(j) as.numeric(B[, j])))
      n_seed <- min(length(sup), max(1, floor(lasso_seed_frac * pop_size)))
      if (n_seed > 0) {
        pick <- unique(round(seq(1, length(sup), length.out = n_seed)))
        for (i in seq_along(pick)) pop[i, 1:p] <- sup[[pick[i]]]
      }
    }
  }
  if (use_obl) {
    opp <- pop; opp[, 1:p] <- 1 - pop[, 1:p]
    if (tune_k) opp[, k_col] <- nK + 1 - pop[, k_col]                # opposite grid point
    full <- rbind(pop, opp); ff <- apply(full, 1, fitness_of)
    keep <- order(ff)[seq_len(pop_size)]; pop <- full[keep, , drop = FALSE]; fitness_vals <- ff[keep]
  } else fitness_vals <- apply(pop, 1, fitness_of)

  best_idx <- which.min(fitness_vals)
  best_solution <- pop[best_idx, ]; best_fitness <- fitness_vals[best_idx]
  history <- numeric(max_iter); pm_history <- numeric(max_iter); qid_events <- 0
  current_diversity <- population_hamming_diversity(pop[, 1:p, drop = FALSE])
  adaptive_pm <- function(div) if (use_adaptive_pm) pm * (1 + adaptive_gamma * max(0, 1 - div / diversity_delta)) else pm
  tournament_select <- function() { idx <- sample(seq_len(pop_size), min(3, pop_size)); idx[which.min(fitness_vals[idx])] }

  qid_p1 <- min(max(sin(asin(sqrt(0.5)) - qid_theta)^2, 0.01), 0.99)   # QID constants
  qid_p0 <- min(max(sin(asin(sqrt(0.5)) + qid_theta)^2, 0.01), 0.99)
  no_improve <- 0; generations_used <- 0
  for (gen in seq_len(max_iter)) {
    K <- max(1, round(guide_top_frac * pop_size))
    top_idx <- order(fitness_vals)[seq_len(K)]
    p_guide <- colMeans(pop[top_idx, 1:p, drop = FALSE]); k_guide <- mean(pop[top_idx, k_col])
    pm_gen <- adaptive_pm(current_diversity); pm_history[gen] <- pm_gen

    new_pop <- matrix(NA_real_, pop_size, p + 1); new_pop[1, ] <- best_solution   # elitism
    for (i in 2:pop_size) {
      p1 <- pop[tournament_select(), ]; p2 <- pop[tournament_select(), ]
      if (runif(1) < pc) {                                    # uniform (bits) + blend (k index) crossover
        mask <- runif(p) < 0.5
        cb <- p2[1:p]; cb[mask] <- p1[1:p][mask]
        lo <- min(p1[k_col], p2[k_col]); hi <- max(p1[k_col], p2[k_col])
        ck <- if (lo == hi) lo else sample(lo:hi, 1)
      } else { cb <- p1[1:p]; ck <- p1[k_col] }
      flip <- runif(p) < pm_gen; cb[flip] <- 1 - cb[flip]     # bit-flip mutation
      if (tune_k && runif(1) < pm_gen) ck <- clip_i(ck + sample(c(-1, 1), 1))   # one grid step
      if (use_gsm) {                                          # guided search mechanism
        gi <- runif(p) < guide_rate
        if (any(gi)) cb[gi] <- rbinom(sum(gi), 1, p_guide[gi])
        if (tune_k && runif(1) < guide_rate) ck <- clip_i(k_guide + rnorm(1, 0, 0.5))
      }
      if (sum(cb) == 0) cb[sample(p, 1)] <- 1
      new_pop[i, ] <- c(cb, if (tune_k) ck else k_fixed)
    }
    pop <- new_pop; fitness_vals <- apply(pop, 1, fitness_of)
    cb_i <- which.min(fitness_vals)
    if (fitness_vals[cb_i] < best_fitness) { best_fitness <- fitness_vals[cb_i]; best_solution <- pop[cb_i, ] }

    diversity <- population_hamming_diversity(pop[, 1:p, drop = FALSE]); current_diversity <- diversity
    if (use_qid && diversity < diversity_delta) {            # quantum-inspired diversification
      qid_events <- qid_events + 1
      n_t <- max(1, round(qid_frac * pop_size)); elite_row <- which.min(fitness_vals)
      targets <- sample(setdiff(seq_len(pop_size), elite_row), min(n_t, pop_size - 1))
      for (ti in targets) {
        for (j in seq_len(p)) if (pop[ti, j] == best_solution[j]) {
          pop[ti, j] <- rbinom(1, 1, if (best_solution[j] == 1) qid_p1 else qid_p0)
        }
        if (sum(pop[ti, 1:p]) == 0) pop[ti, sample(p, 1)] <- 1
        if (tune_k && pop[ti, k_col] == best_solution[k_col])      # move one grid step away from the best k
          pop[ti, k_col] <- if (pop[ti, k_col] < nK) pop[ti, k_col] + 1 else pop[ti, k_col] - 1
      }
      fitness_vals <- apply(pop, 1, fitness_of)
      cb_i <- which.min(fitness_vals)
      if (fitness_vals[cb_i] < best_fitness) { best_fitness <- fitness_vals[cb_i]; best_solution <- pop[cb_i, ] }
      ## Adaptive mutation now reacts to the PRE-QID diversity.
      ## Previously diversity was re-measured after QID had restored it, so
      ## the adaptive rate never rose above pm and "Without adaptive mutation"
      ## reproduced the full method exactly.
      if (verbose) message("  Gen ", gen, ": diversity ", round(diversity, 3), " -> QID on ", length(targets))
    }
    history[gen] <- best_fitness
    ## Early stopping: no improvement of the best fitness for `patience` generations
    if (gen > 1 && best_fitness < history[gen - 1] - 1e-12) no_improve <- 0 else no_improve <- no_improve + 1
    if (!is.null(patience) && patience > 0 && no_improve >= patience && gen < max_iter) {
      history[(gen + 1):max_iter] <- best_fitness; generations_used <- gen; break
    }
    generations_used <- gen
  }
  ## One-standard-error rule (Breiman et al., 1984; as in glmnet's lambda.1se):
  ## the CV-MSE differences between subsets are mostly noise when the target
  ## is a daily return, so among all evaluated subsets whose fitness is within
  ## one fold-standard-error of the best, return the SMALLEST (ties: lowest
  ## fitness). This trades a statistically negligible loss in CV fit for a
  ## sparser and much more reproducible subset.
  chosen_bits <- best_solution[1:p]; chosen_k <- k_of(best_solution)
  one_se_used <- FALSE
  ia <- seq_len(n_arch)
  arch_key <- arch_key[ia]; arch_fit <- arch_fit[ia]; arch_se <- arch_se[ia]; arch_size <- arch_size[ia]; arch_k <- arch_k[ia]
  if (one_se_rule && length(arch_fit)) {
    ib <- which.min(arch_fit)
    ok <- which(arch_fit <= arch_fit[ib] + arch_se[ib])
    ok <- ok[order(arch_size[ok], arch_fit[ok])]
    j <- ok[1]
    chosen_bits <- as.numeric(strsplit(arch_key[j], "")[[1]]); chosen_k <- arch_k[j]
    one_se_used <- arch_size[j] < sum(best_solution[1:p])
  }
  list(selected_features = feature_names[chosen_bits == 1],
       best_k = chosen_k,
       best_fitness = best_fitness, best_fitness_subset = feature_names[best_solution[1:p] == 1],
       one_se_applied = one_se_used, history = history, pm_history = pm_history,
       n_fitness_evals = n_evals, n_model_fits = n_evals * cv_folds, qid_events = qid_events,
       n_cache_hits = n_cache_hits, generations_used = generations_used, base_pm = pm,
       elapsed_sec = proc.time()[["elapsed"]] - t_start)
}

#############################################################################
# Plain joint GA after Huang & Wang (2006)
#############################################################################
## Huang, C.-L. & Wang, C.-J. (2006). A GA-based feature selection and
## parameters optimization for support vector machines. Expert Systems with
## Applications 31(2), 231-240.
## Chromosome (Fig. 3 of the paper, parameter genes first, then
## the feature mask -- [C bits | gamma bits | F_1 ... F_nf] for the SVR learner
## and [k bits | F_1 ... F_nf] for the Huber learner. Parameter genes are
## decoded linearly (Eq. 22): p = min + (max - min) / (2^l - 1) x d. The order
## matters only through two-point crossover, which tends to keep genes that
## are close on the string together. Roulette-wheel selection on the
## (positive) fitness, two-point crossover, bit-flip mutation, elitist
## replacement; stop at max_gen or after `patience` generations without
## improvement. Fitness (maximised):
##   fitness = W_A x accuracy + W_F x (sum_i C_i F_i)^(-1)
## Adaptations for forecasting: (i) accuracy = forward-chaining CV R2 ON THE
## TRAINING SAMPLE vs the training-mean forecast, clipped to [0, 1] (the paper
## scores the testing set; that would let test data steer the selection);
## (ii) learner "svr" = SVM eps-regression with C and gamma genes, as in the
## paper (fold training sets subsampled to svr_max_train rows for tractability);
## learner "huber" = our model, with the Huber k genes.
huang_wang_ga <- function(X, y, feature_names, dates, weights = NULL, groups = NULL, sigma = NULL, seed = 42,
                          pop_size = 50, max_gen = 100, patience = 20, pc = 0.7, pm = 0.02,
                          w_a = 0.8, w_f = 0.2, feature_cost = 1, learner = "huber",
                          k_bits = 10, k_bounds = c(0.25, 4.0),
                          c_bits = 20, c_range = c(0.01, 100), gamma_bits = 20, gamma_range = c(1e-4, 32),
                          svr_max_train = 3000, init_prob = 0.5, cv_folds = CFG$ms$cv_folds, parallel_eval = TRUE) {
  set.seed(seed); t_start <- proc.time()[["elapsed"]]
  stopifnot(learner %in% c("huber", "svr"))
  X <- as.matrix(X); p <- length(feature_names)
  cost <- rep_len(feature_cost, p)
  par_bits <- if (learner == "huber") k_bits else c(c_bits, gamma_bits)
  nP <- sum(par_bits); L <- nP + p
  P_IDX <- seq_len(nP); M_IDX <- nP + seq_len(p)          # parameter genes, then feature mask
  folds <- make_cv_folds(dates, cv_folds)
  w <- if (is.null(weights)) rep(1, length(y)) else weights
  g <- if (is.null(groups)) rep("ALL", length(y)) else as.character(groups)
  fold_mse <- function(f, pred) { se <- (y[f$test] - pred)^2
    mean(tapply(seq_along(se), g[f$test], function(ix) stats::weighted.mean(se[ix], w[f$test][ix]))) }
  ## benchmark for the accuracy: training-fold mean forecast, same CV folds and loss
  mse0 <- mean(vapply(folds, function(f) fold_mse(f, rep(stats::weighted.mean(y[f$train], w[f$train]), length(f$test))), numeric(1)))
  dec <- function(bits, rng) rng[1] + sum(bits * 2^((length(bits) - 1):0)) / (2^length(bits) - 1) * diff(rng)
  decode <- function(ch) {
    pb <- ch[P_IDX]
    if (learner == "huber") list(k = dec(pb, k_bounds))
    else list(C = dec(pb[seq_len(c_bits)], c_range), gamma = dec(pb[c_bits + seq_len(gamma_bits)], gamma_range))
  }
  sub_rows <- lapply(folds, function(f) if (length(f$train) > svr_max_train)
    sort(f$train[round(seq(1, length(f$train), length.out = svr_max_train))]) else f$train)
  eval_one <- function(ch) {
    S <- which(ch[M_IDX] == 1); if (!length(S)) return(0)
    par <- decode(ch)
    mse <- if (learner == "huber") {
      m <- compute_fitness_ms(ch[M_IDX], X, y, feature_names, k = par$k, folds = folds,
                              lambda2 = 0, lambda3 = 0, lambda4 = 0, vif_threshold = Inf, corr_threshold = 1,
                              weights = weights, groups = groups, sigma = sigma, dates = dates, objective = "mse")
      as.numeric(m)
    } else {
      mean(vapply(seq_along(folds), function(j) { f <- folds[[j]]; tr <- sub_rows[[j]]
        m <- tryCatch(e1071::svm(x = X[tr, S, drop = FALSE], y = y[tr], type = "eps-regression", kernel = "radial",
                                 cost = par$C, gamma = par$gamma, scale = FALSE), error = function(e) NULL)
        if (is.null(m)) return(Inf)
        fold_mse(f, as.numeric(predict(m, X[f$test, S, drop = FALSE]))) }, numeric(1)))
    }
    acc <- if (is.finite(mse)) min(max(1 - mse / mse0, 0), 1) else 0
    w_a * acc + w_f / sum(cost[S])
  }
  cache <- new.env(hash = TRUE); n_evals <- 0; n_hits <- 0
  key_of <- function(ch) paste(ch, collapse = "")
  eval_pop <- function(P) {
    keys <- apply(P, 1, key_of); todo <- unique(keys[!vapply(keys, exists, logical(1), envir = cache, inherits = FALSE)])
    n_hits <<- n_hits + sum(!keys %in% todo)
    if (length(todo)) {
      rows <- match(todo, keys)
      vals <- if (parallel_eval && N_CORES > 1 && !isTRUE(getOption("crypto.in_worker")) && length(rows) >= 4 * N_CORES) {
        chunks <- split(rows, cut(seq_along(rows), N_CORES, labels = FALSE))
        unlist(par_lapply(chunks, function(ix) vapply(ix, function(r) eval_one(P[r, ]), numeric(1))))
      } else vapply(rows, function(r) eval_one(P[r, ]), numeric(1))
      for (j in seq_along(todo)) assign(todo[j], vals[j], envir = cache)
      n_evals <<- n_evals + length(todo)
    }
    vapply(keys, function(k) get(k, envir = cache), numeric(1), USE.NAMES = FALSE)
  }
  fix_empty <- function(P) { e <- which(rowSums(P[, M_IDX, drop = FALSE]) == 0); for (i in e) P[i, M_IDX[sample(p, 1)]] <- 1; P }
  pop <- fix_empty(cbind(matrix(rbinom(pop_size * nP, 1, 0.5), pop_size, nP),
                         matrix(rbinom(pop_size * p, 1, init_prob), pop_size, p)))
  fit <- eval_pop(pop)
  best_i <- which.max(fit); best <- pop[best_i, ]; best_f <- fit[best_i]
  history <- numeric(0); no_imp <- 0; gen <- 0
  while (gen < max_gen && no_imp < patience) {
    gen <- gen + 1
    wts <- pmax(fit, 0) + 1e-12                                              # roulette wheel (fitness >= 0)
    newp <- matrix(0, pop_size, L); newp[1, ] <- best                       # elitist replacement
    i <- 2
    while (i <= pop_size) {
      par_ix <- sample.int(pop_size, 2, replace = TRUE, prob = wts); c1 <- pop[par_ix[1], ]; c2 <- pop[par_ix[2], ]
      if (runif(1) < pc) {                                                   # two-point crossover
        cp <- sort(sample.int(L - 1, 2)); seg <- (cp[1] + 1):cp[2]
        tmp <- c1[seg]; c1[seg] <- c2[seg]; c2[seg] <- tmp
      }
      for (ch in list(c1, c2)) {
        if (i > pop_size) break
        flip <- runif(L) < pm; ch[flip] <- 1 - ch[flip]                       # bit mutation
        newp[i, ] <- ch; i <- i + 1
      }
    }
    pop <- fix_empty(newp); fit <- eval_pop(pop)
    bi <- which.max(fit)
    if (fit[bi] > best_f + 1e-12) { best_f <- fit[bi]; best <- pop[bi, ]; no_imp <- 0 } else no_imp <- no_imp + 1
    history <- c(history, best_f)
    if (!isTRUE(getOption("crypto.in_worker")) && (gen == 1 || gen %% 10 == 0))   # progress (full-sample run only)
      message(sprintf("    plain GA: generation %d/%d, best fitness %.4f, %d features, %d evaluations, %.0f s",
                      gen, max_gen, best_f, sum(best[M_IDX]), n_evals, proc.time()[["elapsed"]] - t_start))
  }
  par <- decode(best)
  list(selected_features = feature_names[best[M_IDX] == 1],
       best_k = if (learner == "huber") par$k else NA_real_, svr_C = par$C %||% NA_real_, svr_gamma = par$gamma %||% NA_real_,
       best_fitness = best_f, history = history, generations_used = gen,
       stopped_by = if (no_imp >= patience) "no improvement" else "max generations",
       n_fitness_evals = n_evals, n_model_fits = n_evals * cv_folds, n_cache_hits = n_hits,
       elapsed_sec = proc.time()[["elapsed"]] - t_start)
}

# convenience wrapper: run MS on a data frame with CFG-style argument lists
## Pre-screen: the search runs over the screen_top features that
## enter the LASSO path first ON THIS RUN'S TRAINING DATA (ties and features
## that never enter are ranked by |Spearman| with the target). This shrinks
## the search space from 2^p to 2^screen_top. Every run screens on its own
## data, so no information from outside the training sample is used.
screen_features <- function(df, features, n_keep) {
  if (!n_keep || length(features) <= n_keep) return(features)
  X <- as.matrix(df[, features]); y <- df[[RESP]]
  entry <- setNames(rep(Inf, length(features)), features)
  path <- tryCatch(glmnet::glmnet(X, y, alpha = 1, nlambda = 100), error = function(e) NULL)
  if (!is.null(path)) {
    B <- as.matrix(path$beta) != 0
    first <- apply(B, 1, function(r) if (any(r)) which(r)[1] else Inf)
    entry[names(first)] <- first
  }
  rho <- vapply(features, function(f) abs(suppressWarnings(cor(df[[f]], y, method = "spearman"))), numeric(1))
  rho[!is.finite(rho)] <- 0
  features[order(entry, -rho)][seq_len(n_keep)]
}
run_ms_on <- function(df, features, ms_args, seed, extra = list()) {
  n_screen <- extra$screen_top %||% CFG$screen_top; extra$screen_top <- NULL
  post_k <- extra$post_k_tune %||% TRUE; extra$post_k_tune <- NULL
  features <- screen_features(df, features, n_screen)
  refinements <- list(one_se_rule = CFG$one_se_rule, seed_with_lasso = CFG$seed_with_lasso,
                      lasso_seed_frac = CFG$lasso_seed_frac, patience = CFG$early_stop_patience)
  args <- utils::modifyList(utils::modifyList(utils::modifyList(CFG$ms, refinements), ms_args), extra)
  r <- do.call(multi_strategy_feature_selection,
               c(list(X = as.matrix(df[, features]), y = df[[RESP]], feature_names = features,
                      dates = df$Date, weights = coin_weights(df$Symbol), groups = df$Symbol, seed = seed,
                      sigma = NULL), args))
  ## Sequential k -- the search ran with k fixed; choose k on the
  ## grid by forward-chaining CV on the same sample (cost included in timing).
  if (isFALSE(args$tune_k) && post_k) {
    t0 <- proc.time()[["elapsed"]]
    r$search_k <- r$best_k
    r$best_k <- tune_k_cv(df, r$selected_features)
    r$n_model_fits <- r$n_model_fits + length(CFG$huber_k_grid) * CFG$ms$cv_folds
    r$elapsed_sec <- r$elapsed_sec + (proc.time()[["elapsed"]] - t0)
  }
  r
}

# Huber fit with automatic removal of aliased features
rhs <- function(x) if (length(x)) paste(x, collapse = " + ") else "1"   # empty set -> intercept-only
fit_huber <- function(train_df, response, predictors, k = 1.345, maxit = 100, weights = NULL,
                      psi = MASS::psi.huber, max_drop_attempts = 5) {
  active <- predictors
  for (attempt in 0:max_drop_attempts) {
    form <- as.formula(paste(response, "~", rhs(active)))
    args <- list(formula = form, data = train_df, psi = psi, maxit = maxit)
    if (identical(psi, MASS::psi.huber)) args$k <- k
    if (!is.null(weights)) { args$weights <- weights; args$wt.method <- "case" }
    fit <- tryCatch(do.call(MASS::rlm, args), error = function(e) e)
    if (!inherits(fit, "error")) {
      fit$active_predictors <- active
      return(fit)
    }
    if (!grepl("singular", conditionMessage(fit), ignore.case = TRUE) || length(active) <= 1) stop(fit)
    v <- vif_analysis(train_df, active)
    drop_feat <- if (any(v$Aliased)) v$Feature[v$Aliased][1] else v$Feature[which.max(v$VIF)]
    message("  fit_huber: singular fit, dropping '", drop_feat, "'")
    active <- setdiff(active, drop_feat)
  }
  stop("fit_huber: could not obtain a non-singular fit")
}

eval_huber_on <- function(train_df, eval_df, features, k, weights = NULL) {
  fit <- tryCatch(fit_huber(train_df, RESP, features, k = k, weights = weights), error = function(e) NULL)
  if (is.null(fit)) return(c(MSE = Inf, Spearman = NA, RGA = NA))
  forecast_metrics(eval_df[[RESP]], predict(fit, newdata = eval_df), eval_df$RW_pred, off = eval_df$CoinOffset)
}

# Huber k for a FIXED feature set, chosen by forward-chaining CV inside the
# training data.
## CV profile of k for a FIXED feature set: the search's fitness with the
## penalties switched off. The penalties depend only on the feature set, so for
## a fixed set the k that minimises the search's fitness is exactly the k that
## minimises this profile: stage 1 (k gene in the search) and stage 2 (final
## k of the selected set) optimise the same criterion over the same grid. They
## differ only in the data -- each search run sees a half-sample, the final
## set is refitted on the full training sample.
k_profile_cv <- function(df, feats, grid = CFG$huber_k_grid) {
  X <- as.matrix(df[, feats, drop = FALSE]); folds <- make_cv_folds(df$Date, CFG$ms$cv_folds)
  vapply(grid, function(k) as.numeric(compute_fitness_ms(rep(1, length(feats)), X, df[[RESP]], feats, k = k, folds = folds,
                                                         lambda2 = 0, lambda3 = 0, lambda4 = 0, vif_threshold = Inf,
                                                         weights = coin_weights(df$Symbol), groups = df$Symbol,
                                                         sigma = NULL, dates = df$Date,
                                                         objective = "mse")), numeric(1))
}
tune_k_cv <- function(df, feats, grid = CFG$huber_k_grid) {
  if (!length(feats)) return(1.345)
  grid[which.min(k_profile_cv(df, feats, grid))]
}

# Stability selection with the multi-strategy search as base selector
# (Meinshausen & Buhlmann, 2010). B runs, each on a random half of the training
# DATES (all coins of a date kept together). Inside each run the one-SE rule
# is off: the base selector should be liberal, and the frequency threshold
# supplies the sparsity. Features selected in >= pi_thr of runs are kept, and k
# is re-tuned for that set by forward-chaining CV. Upper bound on the expected
# number of falsely selected features: E[V] <= q^2 / ((2 pi - 1) p), with q =
# the average number of features per run.
ms_stability_procedure <- function(df, B, ms_args = list(), seed = 42, extra = list(), pi_thr = CFG$stability_final_pi,
                                   features = predictor_cols, verbose = FALSE,
                                   min_features = 0, max_features = Inf, corr_max = CFG$ms$corr_threshold,
                                   screen_once = CFG$stab_screen_once, pairs = CFG$stab_pairs, cluster_r = CFG$stab_cluster_r) {
  all_features <- features
  ## (a) screen once on the sample handed to the procedure; the half-sample
  ##     searches then all start from the same candidate pool
  if (isTRUE(screen_once)) {
    features <- screen_features(df, features, extra$screen_top %||% CFG$screen_top)
    extra$screen_top <- 0
  }
  ## (b) complementary pairs: each half-sample is paired with its complement
  ud <- unique(df$Date)
  sub_dates <- if (isTRUE(pairs)) {
    set.seed(seed); n_pairs <- ceiling(B / 2)
    sets <- unlist(lapply(seq_len(n_pairs), function(j) { a <- subsample_dates(ud, CFG$subsample_frac); list(a, sort(ud[!ud %in% a])) }),          # (setdiff() would drop the Date class)
                   recursive = FALSE)
    sets[seq_len(B)]
  } else NULL
  runs <- par_lapply(seq_len(B), function(i) {
    set.seed(seed + i)
    sd_i <- if (is.null(sub_dates)) subsample_dates(df$Date, CFG$subsample_frac) else sub_dates[[i]]
    sub <- df[rows_for_dates(df$Date, sd_i), ]
    r <- run_ms_on(sub, features, ms_args, seed = seed + i, extra = utils::modifyList(list(one_se_rule = FALSE), extra))
    if (verbose) message("  Subsample run ", i, "/", B, ": k = ", round(r$best_k, 3), ", n_features = ", length(r$selected_features),
                         ", ", round(r$elapsed_sec, 1), " s")
    r
  })
  features <- all_features
  freq <- colMeans(do.call(rbind, lapply(runs, function(r) as.numeric(features %in% r$selected_features))))
  names(freq) <- features
  sel <- names(freq)[freq >= pi_thr]
  ## (c) cluster-level frequencies: near-interchangeable features (|Spearman|
  ##     >= cluster_r, complete linkage) share one frequency = share of runs
  ##     choosing ANY member; a cluster passing pi_thr enters through its most
  ##     frequently chosen member (ties: higher |Spearman| with the target).
  clusters <- NULL
  if (is.finite(cluster_r %||% NA)) {
    cand <- names(freq)[freq > 0]
    if (length(cand) > 1) {
      R <- abs(suppressWarnings(cor(as.matrix(df[, cand]), method = "spearman"))); R[!is.finite(R)] <- 0
      cl <- stats::cutree(stats::hclust(stats::as.dist(1 - R), method = "complete"), h = 1 - cluster_r)
    } else cl <- setNames(1L, cand)
    rho_y <- vapply(cand, function(f) abs(suppressWarnings(cor(df[[f]], df[[RESP]], method = "spearman"))), numeric(1))
    clusters <- bind_rows(lapply(split(cand, cl), function(m) {
      cf <- mean(vapply(runs, function(r) any(m %in% r$selected_features), logical(1)))
      rep_f <- m[order(-freq[m], -rho_y[m])][1]
      data.frame(Members = paste(m, collapse = "; "), Cluster_Frequency = cf, Representative = rep_f)
    }))
    sel <- clusters$Representative[clusters$Cluster_Frequency >= pi_thr]
    freq_sel <- setNames(clusters$Cluster_Frequency, clusters$Representative)
    sel <- sel[order(-freq_sel[sel])]
  }
  ## Nothing reaches the threshold -> by default an INTERCEPT-ONLY model (the
  ## procedure's honest answer: no feature is reliably predictive). "top1"
  ## restores the earlier behaviour (keep the most frequent feature).
  fallback <- !length(sel)
  top_feature <- names(which.max(freq))
  if (fallback && CFG$stability_empty_action == "top1" && min_features == 0) sel <- top_feature
  if (is.null(clusters)) sel <- sel[order(-freq[sel])]
  stable <- sel
  ## Minimum model size (used for the coin-specific models). When fewer than
  ## min_features pass the threshold, the set is topped up with the next most
  ## frequently selected features, in order of frequency. A candidate is skipped
  ## if |r| > corr_max with a feature already in the set (no near-duplicates).
  ## Topped-up features are flagged: they are NOT covered by the M&B bound.
  topped <- character(0)
  if (length(sel) < min_features) {
    cand <- names(sort(freq[freq > 0 & !(names(freq) %in% sel)], decreasing = TRUE))
    for (f in cand) {
      if (length(sel) >= min_features) break
      if (length(sel)) {
        r_abs <- suppressWarnings(abs(cor(df[[f]], as.matrix(df[, sel, drop = FALSE]))))
        if (any(r_abs > corr_max, na.rm = TRUE)) next
      }
      sel <- c(sel, f); topped <- c(topped, f)
    }
  }
  ## Still short (too few features were ever selected): rank the remaining
  ## features by |Spearman| with the target on this training sample.
  if (length(sel) < min_features) {
    rest <- setdiff(features, sel)
    rho <- vapply(rest, function(f) abs(suppressWarnings(cor(df[[f]], df[[RESP]], method = "spearman"))), numeric(1))
    for (f in names(sort(rho[is.finite(rho)], decreasing = TRUE))) {
      if (length(sel) >= min_features) break
      if (length(sel)) {
        r_abs <- suppressWarnings(abs(cor(df[[f]], as.matrix(df[, sel, drop = FALSE]))))
        if (any(r_abs > corr_max, na.rm = TRUE)) next
      }
      sel <- c(sel, f); topped <- c(topped, f)
    }
  }
  if (length(sel) > max_features) sel <- sel[seq_len(max_features)]      # keep the most frequent
  stable <- intersect(stable, sel); topped <- intersect(topped, sel)
  q_bar <- mean(vapply(runs, function(r) length(r$selected_features), numeric(1)))
  list(selected_features = sel, stable_features = stable, topped_up_features = topped,
       best_k = tune_k_cv(df, sel), freq = freq, runs = runs, q_bar = q_bar,
       mb_bound_false_selections = if (pi_thr > 0.5) q_bar^2 / ((2 * pi_thr - 1) * length(features)) else NA_real_,
       fallback_top1 = fallback, empty_selection = !length(sel), top_feature = top_feature, clusters = clusters,
       best_fitness = NA_real_, history = runs[[1]]$history)
}

subsample_dates <- function(dates, frac = 0.5) { ud <- unique(dates); sort(sample(ud, floor(frac * length(ud)))) }

run_ms_multiple <- function(train_df, valid_df, features, n_runs, ms_args = list(), base_seed = 42, extra = list(),
                            pi_thr = CFG$stability_final_pi, min_features = 0, max_features = Inf,
                            rule = CFG$ms_final_rule) {
  stab <- NULL
  if (rule == "stability") {
    stab <- ms_stability_procedure(train_df, n_runs, ms_args, seed = base_seed, extra = extra, features = features, verbose = TRUE,
                                   pi_thr = pi_thr, min_features = min_features, max_features = max_features)
    runs <- stab$runs
  } else {
    runs <- par_lapply(seq_len(n_runs), function(i) run_ms_on(train_df, features, ms_args, seed = base_seed + i, extra = extra))
  }
  for (i in seq_along(runs)) message("  Run ", i, "/", n_runs, ": k = ", round(runs[[i]]$best_k, 3),
                                     ", n_features = ", length(runs[[i]]$selected_features), ", ", round(runs[[i]]$elapsed_sec, 1), " s")
  w <- coin_weights(train_df$Symbol)
  val <- t(sapply(runs, function(r) eval_huber_on(train_df, valid_df, r$selected_features, r$best_k, w)))
  folds <- make_cv_folds(train_df$Date, utils::modifyList(CFG$ms, ms_args)$cv_folds)
  comp <- lapply(runs, function(r) {
    a <- utils::modifyList(CFG$ms, ms_args)
    compute_fitness_ms(as.numeric(features %in% r$selected_features), as.matrix(train_df[, features]),
                       train_df[[RESP]], features, k = r$best_k, folds = folds,
                       lambda2 = a$lambda2, lambda3 = a$lambda3, lambda4 = a$lambda4,
                       vif_threshold = a$vif_threshold, corr_threshold = a$corr_threshold,
                       weights = w, groups = train_df$Symbol, return_components = TRUE, dates = train_df$Date,
                       sigma = NULL)
  })
  fitness_vals <- sapply(runs, `[[`, "best_fitness")
  best_run_idx <- which.min(val[, "MSE"]); internal_best_idx <- which.min(fitness_vals)
  sel_matrix <- t(sapply(runs, function(r) as.numeric(features %in% r$selected_features)))
  if (n_runs == 1) sel_matrix <- matrix(sel_matrix, nrow = 1)
  colnames(sel_matrix) <- features
  sel_freq <- colMeans(sel_matrix)

  ## Final rule. "best_valid": the single run with the lowest validation MSE
  ## (picking the best of n_runs noisy candidates on one validation set is
  ## prone to a winner's curse). "consensus": features chosen in at least
  ## consensus_pi of the independent runs, k = median of the runs' k -- an
  ## aggregation over the algorithm's own randomness that does not touch the
  ## validation set at all.
  cons_feats <- names(sel_freq)[sel_freq >= CFG$consensus_pi]
  if (!length(cons_feats)) cons_feats <- names(which.max(sel_freq))
  cons_k <- median(sapply(runs, `[[`, "best_k"))
  cons_val <- eval_huber_on(train_df, valid_df, cons_feats, cons_k, w)
  consensus_run <- list(selected_features = cons_feats, best_k = cons_k,
                        best_fitness = NA_real_, history = runs[[best_run_idx]]$history)
  rule_comparison <- data.frame(
    Rule = c("best_valid (single run)", paste0("consensus (pi >= ", CFG$consensus_pi, ")")),
    N_Features = c(length(runs[[best_run_idx]]$selected_features), length(cons_feats)),
    Huber_k = c(runs[[best_run_idx]]$best_k, cons_k),
    Valid_MSE = c(val[best_run_idx, "MSE"], cons_val[["MSE"]]),
    Valid_RGA = c(val[best_run_idx, "RGA"], cons_val[["RGA"]]),
    Valid_Spearman = c(val[best_run_idx, "Spearman"], cons_val[["Spearman"]]),
    Features = c(paste(runs[[best_run_idx]]$selected_features, collapse = "; "), paste(cons_feats, collapse = "; ")),
    Used = c(CFG$ms_final_rule == "best_valid", CFG$ms_final_rule == "consensus"))
  if (!is.null(stab)) {
    stab_val <- eval_huber_on(train_df, valid_df, stab$selected_features, stab$best_k, w)
    rule_comparison <- rbind(rule_comparison, data.frame(
      Rule = paste0("stability selection (", n_runs, " half-samples, pi >= ", pi_thr,
                    if (min_features > 0) paste0(", min ", min_features, " features"), ")"),
      N_Features = length(stab$selected_features), Huber_k = stab$best_k, Valid_MSE = stab_val[["MSE"]],
      Valid_RGA = stab_val[["RGA"]], Valid_Spearman = stab_val[["Spearman"]],
      Features = paste(stab$selected_features, collapse = "; "), Used = TRUE))
    rule_comparison$Used[seq_len(nrow(rule_comparison) - 1)] <- FALSE
  }
  final_run <- if (!is.null(stab)) stab else if (rule == "consensus" && n_runs > 1) consensus_run else runs[[best_run_idx]]
  summary_table <- data.frame(
    Run = seq_len(n_runs), Seed = base_seed + seq_len(n_runs),
    Best_Fitness_Internal = fitness_vals,
    MSE_cv = sapply(comp, `[[`, "mse_cv"), VIF_Penalty = sapply(comp, `[[`, "vif_penalty"),
    Corr_Penalty = sapply(comp, `[[`, "corr_penalty"), Complexity_Penalty = sapply(comp, `[[`, "complexity_penalty"),
    Valid_MSE = val[, "MSE"], Valid_Spearman = val[, "Spearman"], Valid_RGA = val[, "RGA"],
    Valid_R2_OOS_vs_RW = val[, "R2_OOS_vs_RW"],
    Generations_Used = sapply(runs, function(r) r$generations_used %||% NA),
    Cache_Hits = sapply(runs, function(r) r$n_cache_hits %||% NA),
    Best_K = sapply(runs, `[[`, "best_k"), N_Features = sapply(runs, function(r) length(r$selected_features)),
    Selected_Features = sapply(runs, function(r) paste(r$selected_features, collapse = "; ")),
    N_Fitness_Evals = sapply(runs, `[[`, "n_fitness_evals"), Elapsed_sec = sapply(runs, `[[`, "elapsed_sec"),
    One_SE_Rule_Made_Sparser = sapply(runs, function(r) isTRUE(r$one_se_applied)),
    Is_Best_By_Internal_Fitness = seq_len(n_runs) == internal_best_idx,
    Is_Best_By_Validation = seq_len(n_runs) == best_run_idx)
  list(runs = runs, best_run = final_run, best_valid_run = runs[[best_run_idx]], best_run_idx = best_run_idx,
       internal_best_idx = internal_best_idx, summary_table = summary_table, rule_comparison = rule_comparison,
       selection_freq = sel_freq, stability = stab,
       fitness_cv = if (n_runs > 1) sd(fitness_vals) / mean(fitness_vals) else NA_real_)
}

jaccard <- function(s1, s2) {
  if (length(s1) == 0 && length(s2) == 0) return(1)
  length(intersect(s1, s2)) / length(union(s1, s2))
}

stage_start("7. Multi-Strategy Integration feature selection (stability selection over date-subsamples)...")
write.csv(data.frame(Target = RESP, Fitness_Objective = FITNESS_OBJECTIVE,
                     Note = if (FITNESS_OBJECTIVE == "rank_ic") "fitness = -mean daily cross-sectional rank IC (CV) + penalties; MSE_cv columns in Sec. 7 files then hold -IC"
                            else "fitness = per-coin averaged CV MSE + penalties"),
          file.path(out_dir, "07_fitness_objective.csv"), row.names = FALSE)
message("Fitness objective of the feature search: ", FITNESS_OBJECTIVE)
ms_timer <- elapsed_of(run_ms_multiple(train_d, valid_d, predictor_cols, n_runs = CFG$n_runs, base_seed = 42))
ms_multi <- ms_timer$value
MS_WALL_SEC <- ms_timer$sec; MS_CPU_SEC <- ms_timer$cpu      # whole procedure: all runs + frequency rule + k re-tuning
qfs_result <- ms_multi$best_run
selected_features <- qfs_result$selected_features
joint_best_k <- qfs_result$best_k
message("Selected features: ", paste(selected_features, collapse = ", "), " | Huber k (grid CV) = ", round(joint_best_k, 4))
## Consistency of the two k stages (i) the CV profile of k for
## the final set on the full training sample (stage 2); (ii) the k chosen
## inside each half-sample search (stage 1), overall and for the searches that
## returned exactly the final set.
if (length(selected_features)) {
  kp <- k_profile_cv(train_d, selected_features)
  run_k <- vapply(ms_multi$stability$runs %||% list(), function(r) as.numeric(r$best_k), numeric(1))
  same_set <- vapply(ms_multi$stability$runs %||% list(), function(r) setequal(r$selected_features, selected_features), logical(1))
  k_prof <- data.frame(k = CFG$huber_k_grid, CV_MSE_full_training = kp,
                       Rel_to_best_pct = 100 * (kp / min(kp) - 1),
                       Chosen_final = CFG$huber_k_grid == joint_best_k,
                       N_search_runs_choosing_k = vapply(CFG$huber_k_grid, function(k) sum(abs(run_k - k) < 1e-9), numeric(1)),
                       N_runs_same_set_choosing_k = vapply(CFG$huber_k_grid, function(k) sum(abs(run_k[same_set] - k) < 1e-9), numeric(1)))
  write.csv(k_prof, file.path(out_dir, "07_k_profile_and_search_agreement.csv"), row.names = FALSE)
  message(sprintf("k consistency: final k = %s; median search-run k = %s (%d of %d runs within one grid step; %d runs returned the final set)",
                  joint_best_k, if (length(run_k)) median(run_k) else NA,
                  sum(abs(match(run_k, CFG$huber_k_grid) - match(joint_best_k, CFG$huber_k_grid)) <= 1, na.rm = TRUE),
                  length(run_k), sum(same_set)))
}
write.csv(ms_multi$summary_table, file.path(out_dir, "07_multirun_summary.csv"), row.names = FALSE)
write.csv(ms_multi$rule_comparison, file.path(out_dir, "07_final_rule_comparison_VALIDATION.csv"), row.names = FALSE)
print(ms_multi$rule_comparison[, c("Rule", "N_Features", "Huber_k", "Valid_MSE", "Valid_RGA", "Used")])
if (!is.null(ms_multi$stability)) {
  st <- ms_multi$stability
  write.csv(data.frame(Feature = names(st$freq), Selection_Frequency = st$freq, Threshold = CFG$stability_final_pi,
                       Selected = names(st$freq) %in% st$selected_features) %>% arrange(desc(Selection_Frequency)),
            file.path(out_dir, "07_stability_selection_final.csv"), row.names = FALSE)
  write.csv(data.frame(B = CFG$n_runs, Subsample_Fraction = CFG$subsample_frac, Threshold_pi = CFG$stability_final_pi,
                       Mean_Features_per_Run_q = st$q_bar, Candidate_Features_p = length(predictor_cols),
                       MB_Bound_Expected_False_Selections = st$mb_bound_false_selections,
                       N_Selected = length(st$selected_features), No_Feature_Reached_Threshold = st$fallback_top1,
                       Action_When_Empty = CFG$stability_empty_action),
            file.path(out_dir, "07_stability_selection_errorbound.csv"), row.names = FALSE)
  message("Stability selection: ", length(st$selected_features), " features at pi >= ", CFG$stability_final_pi,
          "; q = ", round(st$q_bar, 2), ", M&B bound on expected false selections = ", signif(st$mb_bound_false_selections, 3),
          if (st$fallback_top1) paste0(" (no feature reached the threshold -> ",
                                       if (CFG$stability_empty_action == "top1") "top-1 feature kept)" else "intercept-only model)") else "")
}
write.csv(data.frame(Feature = names(ms_multi$selection_freq), Selection_Frequency_Across_Runs = ms_multi$selection_freq) %>%
            arrange(desc(Selection_Frequency_Across_Runs)),
          file.path(out_dir, "07_multirun_selection_frequency.csv"), row.names = FALSE)
all_histories <- sapply(ms_multi$runs, `[[`, "history")
if (is.null(dim(all_histories))) all_histories <- matrix(all_histories, ncol = 1)
write.csv(data.frame(Generation = seq_len(nrow(all_histories)), all_histories),
          file.path(out_dir, "07_convergence_histories.csv"), row.names = FALSE)
## Each run works on a different half-sample, so raw fitness levels are not
## comparable across runs. The plot shows each run's improvement RELATIVE TO
## ITS OWN first generation: 100 * (f_1 - f_g) / f_1, plus the median and the
## interquartile band across runs.
rel_impr <- apply(all_histories, 2, function(h) 100 * (h[1] - h) / h[1])
if (is.null(dim(rel_impr))) rel_impr <- matrix(rel_impr, ncol = 1)
write.csv(data.frame(Generation = seq_len(nrow(rel_impr)), Median_Improvement_pct = apply(rel_impr, 1, median),
                     Q1 = apply(rel_impr, 1, quantile, 0.25), Q3 = apply(rel_impr, 1, quantile, 0.75)),
          file.path(out_dir, "07_convergence_relative_improvement.csv"), row.names = FALSE)
save_plot("07_ga_convergence", 10, 6.5, function() {
  g <- seq_len(nrow(rel_impr))
  par(las = 1, mar = c(5, 6, 2, 2) + 0.1, mgp = c(4, 1, 0))
  matplot(g, rel_impr, type = "l", lty = 1, lwd = 1.2, col = adjustcolor("steelblue", 0.35),
          xlab = "Generation", ylab = "Improvement over generation 1 (%)", ylim = range(c(0, rel_impr), na.rm = TRUE))
  polygon(c(g, rev(g)), c(apply(rel_impr, 1, quantile, 0.25), rev(apply(rel_impr, 1, quantile, 0.75))),
          col = adjustcolor("firebrick", 0.18), border = NA)
  lines(g, apply(rel_impr, 1, median), lwd = 3, col = "firebrick")
  legend("bottomright", c(paste0("Individual runs (n = ", ncol(rel_impr), ")"), "Median across runs", "Interquartile range"),
         col = c("steelblue", "firebrick", adjustcolor("firebrick", 0.3)), lty = c(1, 1, NA), lwd = c(1.2, 3, NA),
         pch = c(NA, NA, 15), pt.cex = 2, bty = "n")
})

## Selection stability of the WHOLE procedure (outer date-subsampling; the
## same scheme is applied to every benchmark in Sec. 14)
stability_runner <- function(selector, B, label) {
  res <- par_lapply(seq_len(B), function(b) {
    set.seed(1000 + b)
    sub <- train_d[rows_for_dates(train_d$Date, subsample_dates(train_d$Date)), ]
    elapsed_of(tryCatch(selector(sub, b), error = function(err) character(0)))
  })
  stability_from_selections(lapply(res, `[[`, "value"), vapply(res, `[[`, numeric(1), "sec"), label)
}
## Jaccard stability from a list of selections made on date half-samples
stability_from_selections <- function(sels, times, label) {
  B <- length(sels)
  selmat <- t(sapply(sels, function(s) as.numeric(predictor_cols %in% s)))
  if (B == 1) selmat <- matrix(selmat, nrow = 1)
  colnames(selmat) <- predictor_cols
  pairs_j <- function(ss) { v <- c(); if (length(ss) > 1) for (i in 1:(length(ss) - 1)) for (j in (i + 1):length(ss)) v <- c(v, jaccard(ss[[i]], ss[[j]])); v }
  jv <- pairs_j(sels)
  ## Bootstrap of the mean pairwise Jaccard. Resampling with
  ## replacement draws some half-samples twice; a pair made of two copies of
  ## the same draw has Jaccard 1 by construction and inflates the resampled
  ## mean, so such pairs are skipped. Only pairs of distinct draws are averaged.
  jmat <- matrix(NA_real_, B, B)
  if (B > 1) for (i in 1:(B - 1)) for (j in (i + 1):B) jmat[i, j] <- jmat[j, i] <- jaccard(sels[[i]], sels[[j]])
  boot_means <- if (B > 1) replicate(500, {
    bi <- sample(seq_len(B), B, replace = TRUE)
    pr <- which(upper.tri(diag(B)), arr.ind = TRUE)
    pr <- pr[bi[pr[, 1]] != bi[pr[, 2]], , drop = FALSE]
    if (nrow(pr)) mean(jmat[cbind(bi[pr[, 1]], bi[pr[, 2]])]) else NA_real_
  }) else NA
  list(method = label, selections = sels, pi_hat = colMeans(selmat),
       avg_jaccard = if (length(jv)) mean(jv) else NA_real_,
       jaccard_se = if (B > 1) sd(boot_means, na.rm = TRUE) else NA_real_,
       jaccard_ci = if (B > 1) quantile(boot_means, c(0.025, 0.975), na.rm = TRUE) else c(NA, NA),
       mean_time_sec = mean(times))
}
## Stability of our selector WITHOUT a second, nested resampling level
## the stability-selection runs above already ARE one search per
## random half-sample of dates -- exactly the scheme stability_runner applies
## to every benchmark in Sec. 14 -- so their Jaccard similarity is reused.
## In "consensus"/"best_valid" mode (full-data runs) the outer runner is used.
ms_selector <- function(df, b) run_ms_on(df, predictor_cols, CFG$stability_ms, seed = 5000 + b)$selected_features
stability_ms <- if (!is.null(ms_multi$stability)) {
  stability_from_selections(lapply(ms_multi$stability$runs, `[[`, "selected_features"),
                            vapply(ms_multi$stability$runs, `[[`, numeric(1), "elapsed_sec"),
                            "Multi-Strategy Integration (ours)")
} else stability_runner(ms_selector, CFG$stability_B, "Multi-Strategy Integration (ours)")
write.csv(data.frame(Feature = predictor_cols, Selection_Probability = stability_ms$pi_hat),
          file.path(out_dir, "07_stability_selection_ms.csv"), row.names = FALSE)
stage_end()

#############################################################################
# 8. Final model + ONE consolidated coefficient table
#############################################################################
stage_start("8. Final Huber model, block-bootstrap coefficient inference...")
final_huber_fit <- fit_huber(train_d, RESP, selected_features, k = joint_best_k, weights = w_train)
selected_features <- final_huber_fit$active_predictors

block_bootstrap_coefs <- function(fit, df, features, k, B, block_length = CFG$block_length, seed = 123) {
  set.seed(seed)
  cn <- names(coef(fit))
  bc <- matrix(NA_real_, B, length(cn), dimnames = list(NULL, cn))
  for (b in seq_len(B)) {
    idx <- rows_for_dates(df$Date, block_bootstrap_dates(df$Date, block_length))
    fb <- tryCatch(fit_huber(df[idx, ], RESP, features, k = k, weights = coin_weights(df$Symbol[idx])),
                   error = function(e) NULL)
    if (!is.null(fb) && all(cn %in% names(coef(fb)))) bc[b, ] <- coef(fb)[cn]
  }
  bc
}
boot_coefs <- block_bootstrap_coefs(final_huber_fit, train_d, selected_features, joint_best_k, CFG$coef_boot_B)
est <- coef(final_huber_fit); bse <- apply(boot_coefs, 2, sd, na.rm = TRUE)
vif_sel <- vif_analysis(train_d, selected_features)
coef_table <- data.frame(
  Term = names(est), Estimate = as.numeric(est), Bootstrap_SE = as.numeric(bse),
  CI95_Lower = apply(boot_coefs, 2, quantile, 0.025, na.rm = TRUE),
  CI95_Upper = apply(boot_coefs, 2, quantile, 0.975, na.rm = TRUE),
  Wald_z = as.numeric(est / bse))
coef_table$Wald_p <- 2 * pnorm(-abs(coef_table$Wald_z))
coef_table$Category <- ifelse(coef_table$Term == "(Intercept)", "",
                              feature_dictionary$Category[match(coef_table$Term, feature_dictionary$Feature)])
coef_table$VIF <- vif_sel$VIF[match(coef_table$Term, vif_sel$Feature)]
pooled_cor <- correlation_table[correlation_table$Symbol == "Pooled", ]
coef_table$Pearson_with_target <- pooled_cor$Pearson[match(coef_table$Term, pooled_cor$Feature)]
coef_table$Spearman_with_target <- pooled_cor$Spearman[match(coef_table$Term, pooled_cor$Feature)]
coef_table$Selection_Freq_Across_Runs <- ms_multi$selection_freq[coef_table$Term]
coef_table$Selection_Prob_Subsampling <- stability_ms$pi_hat[coef_table$Term]
coef_table$Huber_k <- joint_best_k
coef_table$Bootstrap <- paste0("moving-block over dates, block = ", CFG$block_length, " days, B = ", CFG$coef_boot_B)
write.csv(coef_table, file.path(out_dir, "08_final_model_coefficients.csv"), row.names = FALSE)
print(coef_table[, c("Term", "Estimate", "Bootstrap_SE", "Wald_z", "Wald_p", "VIF")])
stage_end()

#############################################################################
# 9. Residual diagnostics PER COIN in date order
#############################################################################
stage_start("9. Residual diagnostics per coin...")
arch_lm_test <- function(e, lags = 12) {
  e <- e[is.finite(e)]; n <- length(e); r2 <- e^2
  dat <- data.frame(y = r2[(lags + 1):n])
  for (i in 1:lags) dat[[paste0("l", i)]] <- r2[(lags + 1 - i):(n - i)]
  s <- summary(lm(y ~ ., data = dat))$r.squared * (n - lags)
  list(statistic = s, p.value = 1 - pchisq(s, lags), parameter = lags)
}
hat_diag <- function(X) { XtXi <- solve(crossprod(X)); rowSums((X %*% XtXi) * X) }   # O(n p^2), not O(n^2)

residual_diagnostics_by_coin <- function(fit, df, label) {
  res <- df[[RESP]] - predict(fit, newdata = df)
  bind_rows(lapply(unique(df$Symbol), function(cn) {
    ix <- which(df$Symbol == cn); ix <- ix[order(df$Date[ix])]
    e <- res[ix]; fv <- df[[RESP]][ix] - e
    X <- as.matrix(df[ix, fit$active_predictors, drop = FALSE])
    tests <- list(
      "Normality: Jarque-Bera" = tryCatch(tseries::jarque.bera.test(e), error = function(z) NULL),
      "Normality: Shapiro-Wilk" = tryCatch(shapiro.test(if (length(e) > 5000) sample(e, 5000) else e), error = function(z) NULL),
      "Homoscedasticity: Breusch-Pagan" = tryCatch(lmtest::bptest(e ~ X), error = function(z) NULL),
      "Homoscedasticity: White (fitted, fitted^2)" = tryCatch(lmtest::bptest(e ~ fv + I(fv^2)), error = function(z) NULL),
      "Independence: Ljung-Box (lag 10)" = tryCatch(Box.test(e, lag = 10, type = "Ljung-Box"), error = function(z) NULL),
      "Independence: Durbin-Watson" = tryCatch(lmtest::dwtest(e ~ 1), error = function(z) NULL),
      "Conditional heteroscedasticity: ARCH-LM (12)" = tryCatch(arch_lm_test(e, 12), error = function(z) NULL))
    tb <- bind_rows(lapply(names(tests), function(nm) {
      t <- tests[[nm]]
      data.frame(Sample = label, Symbol = cn, N = length(e), Test = nm,
                 Statistic = if (is.null(t)) NA else unname(t$statistic)[1],
                 df = if (is.null(t) || is.null(t$parameter)) NA else paste(round(unname(t$parameter), 2), collapse = ", "),
                 p_value = if (is.null(t)) NA else t$p.value)
    }))
    tb$p_BH <- p.adjust(tb$p_value, "BH"); tb$p_Bonferroni <- p.adjust(tb$p_value, "bonferroni")
    tb$Conclusion_BH <- ifelse(is.na(tb$p_BH), "n/a", ifelse(tb$p_BH < 0.05, "reject H0", "fail to reject H0"))
    tb
  }))
}
res_diag_table <- bind_rows(residual_diagnostics_by_coin(final_huber_fit, train_d, "train residuals"),
                            residual_diagnostics_by_coin(final_huber_fit, test_d, "test forecast errors"))
write.csv(res_diag_table, file.path(out_dir, "09_residual_diagnostics_by_coin.csv"), row.names = FALSE)

## An intercept-only model has one fitted value, so the fitted-
## value panels collapse to a vertical line. In that case the plot shows the
## residual distribution and its behaviour over time and across coins instead,
## and says so in the title.
HUBER_INTERCEPT_ONLY <- length(coef(final_huber_fit)) == 1
save_plot("09_residual_diagnostics", 11, 9, function() {
  res <- residuals(final_huber_fit); fv <- fitted(final_huber_fit)
  if (HUBER_INTERCEPT_ONLY) {
    rs <- res / final_huber_fit$s
    par(mfrow = c(2, 2), las = 1, oma = c(0, 0, 2.5, 0))
    qqnorm(rs, main = "Normal Q-Q (standardised residuals)", pch = 1, col = adjustcolor("black", 0.4)); qqline(rs, col = "red3", lwd = 2)
    hist(rs, breaks = 100, freq = FALSE, main = "Standardised residuals vs N(0,1)", xlab = "Standardised residual", col = "grey85", border = "white")
    curve(dnorm(x), add = TRUE, col = "red3", lwd = 2)
    o <- order(train_d$Date)
    plot(train_d$Date[o], res[o], pch = 16, cex = 0.3, col = adjustcolor("black", 0.3), main = "Residuals over time (all coins)",
         xlab = "Date", ylab = "Residual"); abline(h = 0, col = "red3")
    boxplot(res ~ factor(train_d$Symbol, levels = CFG$coins), main = "Residuals by coin", xlab = "", ylab = "Residual",
            col = "grey85", outcex = 0.4); abline(h = 0, col = "red3", lty = 2)
    mtext(paste0("Intercept-only Huber model (no features selected): every fitted value = ", signif(fv[1], 3)),
          outer = TRUE, cex = 1, font = 2)
    return(invisible())
  }
  Xd <- model.matrix(final_huber_fit); H <- hat_diag(Xd)
  rs <- res / (final_huber_fit$s * sqrt(pmax(1 - H, 1e-8)))
  par(mfrow = c(2, 2), las = 1)
  qqnorm(rs, main = "Normal Q-Q (standardised residuals)", pch = 1, col = adjustcolor("black", 0.4)); qqline(rs, col = "red3", lwd = 2)
  plot(fv, res, main = "Residuals vs fitted", xlab = "Fitted", ylab = "Residual", pch = 1, col = adjustcolor("black", 0.3))
  abline(h = 0, col = "red3"); lines(lowess(fv, res), col = "blue3", lwd = 2)
  plot(fv, sqrt(abs(rs)), main = "Scale-location", xlab = "Fitted", ylab = expression(sqrt("|std. residual|")),
       pch = 1, col = adjustcolor("black", 0.3)); lines(lowess(fv, sqrt(abs(rs))), col = "blue3", lwd = 2)
  plot(H, rs, main = "Leverage vs standardised residual", xlab = "Leverage", ylab = "Std. residual",
       pch = 1, col = adjustcolor("black", 0.3)); abline(h = c(-3, 3), lty = 2, col = "red3")
})
save_plot("09_residual_acf_by_coin", 12, 6, function() {
  res <- train_d[[RESP]] - predict(final_huber_fit, newdata = train_d)
  par(mfrow = c(2, ceiling(length(CFG$coins) / 2)), las = 1, mar = c(4, 4, 2, 1))
  for (cn in CFG$coins) { ix <- which(train_d$Symbol == cn); acf(res[ix][order(train_d$Date[ix])], lag.max = 20, main = cn) }
})
stage_end()

#############################################################################
# 10. Model comparison incl. random walk, on ALL 8 coins
#############################################################################
stage_start("10. Hyperparameter tuning and model comparison...")
fit_xgboost <- function(tr, predictors, max_depth = 4, eta = 0.05, nrounds = 300) {
  dtr <- xgboost::xgb.DMatrix(as.matrix(tr[, predictors]), label = tr[[RESP]])
  xgboost::xgb.train(params = list(max_depth = max_depth, eta = eta, objective = "reg:squarederror", nthread = 2),
                     data = dtr, nrounds = nrounds, verbose = 0)
}
adaboost_r2 <- function(X, y, n_estimators = 50, max_depth = 4) {
  X <- as.data.frame(X); n <- nrow(X); w <- rep(1 / n, n); models <- list(); betas <- c()
  dat <- data.frame(y = y, X)
  for (m in seq_len(n_estimators)) {
    idx <- sample(1:n, n, replace = TRUE, prob = w)
    tree <- rpart::rpart(y ~ ., data = dat[idx, ], control = rpart::rpart.control(maxdepth = max_depth, cp = 0.001))
    err <- abs(y - predict(tree, newdata = dat)); Lmax <- max(max(err), 1e-12)
    L <- err / Lmax; avg <- sum(w * L)
    if (avg >= 0.5) break
    beta <- avg / (1 - avg); w <- w * beta^(1 - L); w <- w / sum(w)
    models[[length(models) + 1]] <- tree; betas <- c(betas, beta)
  }
  if (!length(models)) { models <- list(rpart::rpart(y ~ ., data = dat, control = rpart::rpart.control(maxdepth = max_depth))); betas <- 0.5 }
  list(models = models, betas = betas)
}
predict_adaboost_r2 <- function(ab, newdata) {
  preds <- sapply(ab$models, function(tr) predict(tr, newdata = as.data.frame(newdata)))
  if (is.null(dim(preds))) preds <- matrix(preds, ncol = length(ab$models))
  wts <- log(1 / ab$betas); wts[!is.finite(wts)] <- 0
  if (sum(wts) == 0) wts[] <- 1
  apply(preds, 1, function(r) { o <- order(r); cw <- cumsum(wts[o]); r[o][which(cw >= 0.5 * sum(wts))[1]] })
}

# ---- model registry: fit(train, predictors, hp) / predict(model, newdata) --
MODEL_REGISTRY <- list(
  RandomWalk = list(fit = function(tr, x, hp) NULL, predict = function(m, nd) nd$RW_pred, benchmark = TRUE),
  HistoricalMean = list(fit = function(tr, x, hp) tapply(tr[[RESP]], tr$Symbol, mean),
                        predict = function(m, nd) as.numeric(m[nd$Symbol]), benchmark = TRUE),
  AR1 = list(fit = function(tr, x, hp) lapply(split(tr, tr$Symbol), function(d) lm(as.formula(paste(RESP, "~", AR_VAR)), data = d)),
             predict = function(m, nd) { p <- numeric(nrow(nd)); for (s in unique(nd$Symbol)) { ix <- nd$Symbol == s; p[ix] <- predict(m[[s]], newdata = nd[ix, ]) }; p },
             benchmark = TRUE),
  OLS = list(fit = function(tr, x, hp) lm(as.formula(paste(RESP, "~", rhs(x))), data = tr, weights = coin_weights(tr$Symbol)),
             predict = function(m, nd) predict(m, newdata = nd)),
  Huber = list(fit = function(tr, x, hp) fit_huber(tr, RESP, x, k = if (is.null(hp$k)) 1.345 else hp$k, weights = coin_weights(tr$Symbol)),
               predict = function(m, nd) predict(m, newdata = nd)),
  AdaBoost_R2 = list(fit = function(tr, x, hp) adaboost_r2(tr[, x, drop = FALSE], tr[[RESP]], n_estimators = if (is.null(hp$n_estimators)) 50 else hp$n_estimators, max_depth = if (is.null(hp$max_depth)) 4 else hp$max_depth),
                     predict = function(m, nd) predict_adaboost_r2(m, nd)),
  ExtraTrees = list(fit = function(tr, x, hp) ranger::ranger(as.formula(paste(RESP, "~", paste(x, collapse = "+"))), data = tr[, c(RESP, x)],
                                                             splitrule = "extratrees", num.trees = if (is.null(hp$num.trees)) 300 else hp$num.trees,
                                                             min.node.size = if (is.null(hp$min.node.size)) 5 else hp$min.node.size, num.threads = 2),
                    predict = function(m, nd) predict(m, data = nd)$predictions),
  XGBoost = list(fit = function(tr, x, hp) { m <- fit_xgboost(tr, x, max_depth = if (is.null(hp$max_depth)) 4 else hp$max_depth, eta = if (is.null(hp$eta)) 0.05 else hp$eta); attr(m, "x") <- x; m },
                 predict = function(m, nd) predict(m, xgboost::xgb.DMatrix(as.matrix(nd[, attr(m, "x"), drop = FALSE])))),
  GBM = list(fit = function(tr, x, hp) gbm::gbm(as.formula(paste(RESP, "~", paste(x, collapse = "+"))), data = tr[, c(RESP, x)], distribution = "gaussian",
                                               n.trees = 300, interaction.depth = if (is.null(hp$interaction.depth)) 3 else hp$interaction.depth,
                                               shrinkage = if (is.null(hp$shrinkage)) 0.05 else hp$shrinkage, verbose = FALSE),
             predict = function(m, nd) predict(m, newdata = nd, n.trees = m$n.trees)),
  RandomForest = list(fit = function(tr, x, hp) ranger::ranger(as.formula(paste(RESP, "~", paste(x, collapse = "+"))), data = tr[, c(RESP, x)], num.trees = 300,
                                                               mtry = if (is.null(hp$mtry)) max(1, floor(length(x) / 3)) else min(hp$mtry, length(x)),
                                                               min.node.size = if (is.null(hp$nodesize)) 5 else hp$nodesize, num.threads = 2),
                      predict = function(m, nd) predict(m, data = nd)$predictions),
  SVM = list(fit = function(tr, x, hp) { a <- list(formula = as.formula(paste(RESP, "~", paste(x, collapse = "+"))), data = tr[, c(RESP, x)], type = "eps-regression", kernel = "radial",
                                                   cost = if (is.null(hp$cost)) 1 else hp$cost)
                                          if (!is.null(hp$gamma)) a$gamma <- hp$gamma; m <- do.call(e1071::svm, a); m$x_used <- x; m },
             ## predict.svm applies na.omit to ALL columns of newdata: pass only the predictors
             predict = function(m, nd) as.numeric(predict(m, newdata = as.data.frame(nd)[, m$x_used, drop = FALSE])))
)
`%||%` <- function(a, b) if (is.null(a)) b else a
if (!HAS[["xgboost"]]) MODEL_REGISTRY$XGBoost <- NULL
# HAR (Corsi, 2009): the standard volatility benchmark, fitted per coin
MODEL_REGISTRY$HAR <- list(
  fit = function(tr, x, hp) lapply(split(tr, tr$Symbol), function(d) lm(as.formula(paste(RESP, "~ LogRV_d + LogRV_w + LogRV_m")), data = d)),
  predict = MODEL_REGISTRY$AR1$predict, benchmark = TRUE)
# models that can run on an intercept-only (empty) feature set; the rest use x_ml
LINEAR_OR_BENCH <- c("RandomWalk", "HistoricalMean", "AR1", "HAR", "OLS", "Huber")

tune_all_models <- function(tr, va, x, fixed_huber_k) {
  best <- list(Huber = list(k = fixed_huber_k))
  eval_mse <- function(name, hp) {
    m <- tryCatch(MODEL_REGISTRY[[name]]$fit(tr, x, hp), error = function(e) NULL)
    if (is.null(m)) return(1e6)
    p <- tryCatch(MODEL_REGISTRY[[name]]$predict(m, va), error = function(e) NULL)
    if (is.null(p) || all(!is.finite(p))) 1e6 else mean((va[[RESP]] - p)^2, na.rm = TRUE)
  }
  tune <- function(name, bounds, transform) {
    obj <- function(...) list(Score = -eval_mse(name, transform(list(...))), Pred = 0)
    res <- NULL
    if (HAS[["rBayesianOptimization"]]) {
      res <- tryCatch(suppressWarnings(rBayesianOptimization::BayesianOptimization(
        FUN = obj, bounds = bounds, init_points = max(CFG$tune_init, length(bounds) + 2), n_iter = CFG$tune_iter,
        acq = "ucb", kappa = 2.576, verbose = FALSE)), error = function(e) NULL)
    }
    if (!is.null(res)) return(transform(as.list(res$Best_Par)))
    # fallback: random search with the same evaluation budget
    n_eval <- max(CFG$tune_init, length(bounds) + 2) + CFG$tune_iter
    cand <- lapply(seq_len(n_eval), function(i) lapply(bounds, function(b) runif(1, b[1], b[2])))
    sc <- sapply(cand, function(cnd) eval_mse(name, transform(cnd)))
    transform(cand[[which.min(sc)]])
  }
  best$AdaBoost_R2  <- tune("AdaBoost_R2", list(n_estimators = c(20, 100), max_depth = c(2, 8)),
                            function(h) list(n_estimators = round(h$n_estimators), max_depth = round(h$max_depth)))
  best$ExtraTrees   <- tune("ExtraTrees", list(num.trees = c(100, 600), min.node.size = c(2, 50)),
                            function(h) list(num.trees = round(h$num.trees), min.node.size = round(h$min.node.size)))
  if (!is.null(MODEL_REGISTRY$XGBoost))
    best$XGBoost    <- tune("XGBoost", list(max_depth = c(2, 8), eta = c(0.01, 0.2)),
                            function(h) list(max_depth = round(h$max_depth), eta = h$eta))
  best$GBM          <- tune("GBM", list(interaction.depth = c(1, 6), shrinkage = c(0.005, 0.1)),
                            function(h) list(interaction.depth = round(h$interaction.depth), shrinkage = h$shrinkage))
  best$RandomForest <- tune("RandomForest", list(mtry = c(1, max(2, length(x))), nodesize = c(2, 50)),
                            function(h) list(mtry = max(1, round(h$mtry)), nodesize = round(h$nodesize)))
  best$SVM          <- tune("SVM", list(cost = c(0.01, 20), gamma = c(0.001, 1)),
                            function(h) list(cost = h$cost, gamma = h$gamma))
  best
}

# Fit each model ONCE on `tr` and predict every data set in `eval_list`.
# Voting = mean(GBM, RF, SVM). Stacking = hold-out blend: base learners fit on
# the first 80% of training dates, non-negative weights estimated on the last
# 20%, base learners refit on all training data.
# x    = selected features (may be empty -> intercept-only for the linear models)
# x_ml = features for models that need at least one (trees, SVM, boosting);
#        defaults to x. Models are skipped if x_ml is empty.
compare_models <- function(tr, eval_list, x, hp = list(), models = names(MODEL_REGISTRY), stacking = TRUE,
                           x_ml = x) {
  preds <- lapply(eval_list, function(d) d[, c("Date", "Symbol", RESP, "Close", "Close_next", "Sigma_raw", "RW_pred")])
  cost <- list()
  for (nm in models) {
    t0 <- proc.time()[["elapsed"]]
    xx <- if (nm %in% LINEAR_OR_BENCH) x else x_ml
    if (!(nm %in% LINEAR_OR_BENCH) && !length(xx)) next
    m <- tryCatch(MODEL_REGISTRY[[nm]]$fit(tr, xx, hp[[nm]] %||% list()), error = function(e) { message("  ", nm, " failed: ", conditionMessage(e)); NULL })
    t1 <- proc.time()[["elapsed"]]
    if (is.null(m) && !isTRUE(MODEL_REGISTRY[[nm]]$benchmark)) next
    for (s in names(eval_list)) {
      pp <- MODEL_REGISTRY[[nm]]$predict(m, eval_list[[s]])
      if (length(pp) != nrow(eval_list[[s]])) stop("compare_models: ", nm, " returned ", length(pp), " predictions for ", nrow(eval_list[[s]]), " rows of '", s, "'")
      preds[[s]][[nm]] <- pp
    }
    t2 <- proc.time()[["elapsed"]]
    cost[[nm]] <- data.frame(Model = nm, Fit_sec = t1 - t0, Predict_sec_all_sets = t2 - t1,
                             Memory_KB = as.numeric(object.size(m)) / 1024)
  }
  if (all(c("GBM", "RandomForest", "SVM") %in% names(preds[[1]])))
    for (s in names(preds)) preds[[s]]$VotingEnsemble <- rowMeans(cbind(preds[[s]]$GBM, preds[[s]]$RandomForest, preds[[s]]$SVM))
  if (stacking && all(c("GBM", "RandomForest", "SVM") %in% names(preds[[1]]))) {
    t0 <- proc.time()[["elapsed"]]
    ud <- sort(unique(tr$Date)); cut_d <- ud[floor(0.8 * length(ud))]
    tr_a <- tr[tr$Date <= cut_d, ]; tr_b <- tr[tr$Date > cut_d, ]
    base <- c("GBM", "RandomForest", "SVM")
    hold <- sapply(base, function(b) MODEL_REGISTRY[[b]]$predict(MODEL_REGISTRY[[b]]$fit(tr_a, x_ml, hp[[b]] %||% list()), tr_b))
    wts <- tryCatch({ cf <- coef(lm(tr_b[[RESP]] ~ hold - 1)); cf[!is.finite(cf)] <- 0; cf <- pmax(cf, 0)
                      if (sum(cf) == 0) rep(1 / 3, 3) else cf / sum(cf) }, error = function(e) rep(1 / 3, 3))
    for (s in names(preds)) preds[[s]]$StackingEnsemble <- as.numeric(as.matrix(preds[[s]][, base]) %*% wts)
    cost$StackingEnsemble <- data.frame(Model = "StackingEnsemble", Fit_sec = proc.time()[["elapsed"]] - t0 +
                                          sum(sapply(cost[base], `[[`, "Fit_sec")), Predict_sec_all_sets = NA, Memory_KB = NA)
  }
  ## coin fixed effects: back to the original scale (adds 0 when switched off)
  for (s in names(preds)) {
    off <- eval_list[[s]]$CoinOffset %||% 0
    for (cn in c(RESP, "RW_pred", setdiff(names(preds[[s]]), c("Date", "Symbol", RESP, "Close", "Close_next", "Sigma_raw", "RW_pred"))))
      preds[[s]][[cn]] <- preds[[s]][[cn]] + off
  }
  list(preds = preds, cost = bind_rows(cost))
}
model_cols <- function(pred_df) setdiff(names(pred_df), c("Date", "Symbol", RESP, "Close", "Close_next", "Sigma_raw", "RW_pred", "Window"))

metrics_table <- function(pred_df, boot_B = 0) {
  ms <- model_cols(pred_df)
  pooled <- bind_rows(lapply(ms, function(m) {
    pm <- forecast_metrics(pred_df[[RESP]], pred_df[[m]], pred_df$RW_pred)
    row <- data.frame(Model = m, Symbol = "Pooled", t(pm))
    if (boot_B > 0) {
      bm <- replicate(boot_B, { ix <- rows_for_dates(pred_df$Date, block_bootstrap_dates(pred_df$Date))
                                forecast_metrics(pred_df[[RESP]][ix], pred_df[[m]][ix], pred_df$RW_pred[ix])[c("MSE", "MAE", "R2_OOS_vs_RW", "Spearman", "RGA")] })
      se <- apply(bm, 1, sd, na.rm = TRUE)
      row$MSE_SE <- se["MSE"]; row$MAE_SE <- se["MAE"]; row$R2_OOS_SE <- se["R2_OOS_vs_RW"]
      row$Spearman_SE <- se["Spearman"]; row$RGA_SE <- se["RGA"]
    }
    row
  }))
  by_coin <- bind_rows(lapply(ms, function(m) bind_rows(lapply(unique(pred_df$Symbol), function(s) {
    d <- pred_df[pred_df$Symbol == s, ]
    data.frame(Model = m, Symbol = s, t(forecast_metrics(d[[RESP]], d[[m]], d$RW_pred)))
  }))))
  list(pooled = pooled %>% arrange(MSE), by_coin = by_coin)
}

## Feature set for models that need at least one feature (trees, SVM, boosting).
##when the stable set is empty, these models get ALL candidate
## predictors (as in the explainability comparison, Sec. 18) rather than a
## single fallback feature. A single date-level fallback (a macro, market or
## calendar variable) made their forecasts identical across coins on each
## date and handicapped the benchmarks unfairly.
ml_feature_set <- function(sel) if (length(sel)) sel else predictor_cols
x_ml_main <- ml_feature_set(selected_features)
ML_FEATURE_BASIS <- if (length(selected_features)) "selected features" else "all candidate predictors (stable set empty)"
if (!length(selected_features)) message("NOTE: stable set is empty -> Huber/OLS are intercept-only; ML models use all ", length(x_ml_main), " candidate predictors")
write.csv(data.frame(Model_Group = c("Huber, OLS (selected set)", "Tree, boosting, SVM and ensemble models"),
                     Basis = c(if (length(selected_features)) "selected features" else "intercept only (stable set empty)", ML_FEATURE_BASIS),
                     N_Features = c(length(selected_features), length(x_ml_main)),
                     Features = c(paste(selected_features, collapse = "; "), paste(x_ml_main, collapse = "; "))),
          file.path(out_dir, "10_model_feature_sets.csv"), row.names = FALSE)
tuned_hyperparams <- tune_all_models(train_d, valid_d, x_ml_main, fixed_huber_k = joint_best_k)
write.csv(bind_rows(lapply(names(tuned_hyperparams), function(m) data.frame(Model = m, Parameter = names(tuned_hyperparams[[m]]),
                                                                           Value = as.character(unlist(tuned_hyperparams[[m]]))))),
          file.path(out_dir, "10_tuned_hyperparameters.csv"), row.names = FALSE)

cmp_main <- compare_models(train_d, list(valid = valid_d, test = test_d), selected_features, tuned_hyperparams, x_ml = x_ml_main)
met_valid <- metrics_table(cmp_main$preds$valid)
met_test  <- metrics_table(cmp_main$preds$test, boot_B = CFG$metric_boot_B)
write.csv(met_valid$pooled, file.path(out_dir, "10_model_comparison_VALIDATION_pooled.csv"), row.names = FALSE)
write.csv(met_test$pooled, file.path(out_dir, "10_model_comparison_TEST_pooled.csv"), row.names = FALSE)
write.csv(met_test$by_coin, file.path(out_dir, "10_model_comparison_TEST_by_coin.csv"), row.names = FALSE)
write.csv(cmp_main$cost, file.path(out_dir, "10_model_computational_cost.csv"), row.names = FALSE)
write.csv(cmp_main$preds$test, file.path(out_dir, "10_test_predictions.csv"), row.names = FALSE)
best_model_by_validation <- met_valid$pooled$Model[which.min(met_valid$pooled$MSE)]
message("Best model by VALIDATION MSE: ", best_model_by_validation)
print(met_test$pooled[, intersect(c("Model", "MSE", "MSE_SE", "R2_OOS_vs_RW", "Spearman", "RGA", "Directional_Accuracy"), names(met_test$pooled))])
stage_end()

#############################################################################
# 11. Diebold-Mariano tests
#############################################################################
stage_start("11. Diebold-Mariano tests...")
# d_t = L(e1_t) - L(e2_t). DM = dbar / sqrt(LRV/T), LRV = Newey-West (Bartlett)
# with lag max(h - 1, floor(4 (T/100)^(2/9))). HLN correction:
# DM* = DM * sqrt((T + 1 - 2h + h(h-1)/T) / T), compared with t(T - 1).
# 'p_one_sided' tests H1: model 1 is MORE accurate (E[d] < 0).
dm_on_diff <- function(d, h = FC_H, hac_lag = NULL) {
  d <- d[is.finite(d)]; Tn <- length(d)
  na_row <- data.frame(T = Tn, df = Tn - 1, h = h, HAC_lag = NA, Mean_Loss_Diff = if (Tn) mean(d) else NA,
                       DM_HLN = NA, p_two_sided = NA, p_one_sided = NA)
  if (Tn < 10) return(na_row)
  if (is.null(hac_lag)) hac_lag <- max(h - 1, floor(4 * (Tn / 100)^(2 / 9)))
  db <- mean(d); dc <- d - db
  gam <- function(k) sum(dc[(k + 1):Tn] * dc[1:(Tn - k)]) / Tn
  lrv <- gam(0) + if (hac_lag > 0) 2 * sum(sapply(seq_len(hac_lag), function(k) (1 - k / (hac_lag + 1)) * gam(k))) else 0
  if (!is.finite(lrv) || lrv <= 0) lrv <- gam(0)
  if (!is.finite(lrv) || lrv <= 0) return(na_row)          # identical forecasts
  stat <- db / sqrt(lrv / Tn) * sqrt((Tn + 1 - 2 * h + h * (h - 1) / Tn) / Tn)
  data.frame(T = Tn, df = Tn - 1, h = h, HAC_lag = hac_lag, Mean_Loss_Diff = db, DM_HLN = stat,
             p_two_sided = 2 * pt(-abs(stat), Tn - 1), p_one_sided = pt(stat, Tn - 1))
}
dm_test <- function(e1, e2, h = FC_H, loss = c("squared", "absolute"), hac_lag = NULL) {
  loss <- match.arg(loss)
  L <- if (loss == "squared") function(e) e^2 else function(e) abs(e)
  dm_on_diff(L(e1) - L(e2), h = h, hac_lag = hac_lag)
}
# Panel version: per coin (date order) and pooled. The pooled test uses the
# CROSS-SECTIONAL MEAN loss differential per date, which is a single valid time
# series, rather than back-to-back stacked coin series.
dm_panel <- function(pred_df, m1, m2, losses = CFG$dm_losses) {
  bind_rows(lapply(losses, function(ls) {
    L <- if (ls == "squared") function(e) e^2 else function(e) abs(e)
    per <- bind_rows(lapply(unique(pred_df$Symbol), function(s) {
      d <- pred_df[pred_df$Symbol == s, ]; d <- d[order(d$Date), ]
      cbind(data.frame(Model_1 = m1, Model_2 = m2, Loss = ls, Symbol = s),
            dm_test(d[[RESP]] - d[[m1]], d[[RESP]] - d[[m2]], loss = ls))
    }))
    dd <- pred_df %>% mutate(ldiff = L(.data[[RESP]] - .data[[m1]]) - L(.data[[RESP]] - .data[[m2]])) %>%
      group_by(Date) %>% summarise(ldiff = mean(ldiff), .groups = "drop") %>% arrange(Date)
    pooled <- cbind(data.frame(Model_1 = m1, Model_2 = m2, Loss = ls, Symbol = "Pooled (cross-sectional mean)"),
                    dm_on_diff(dd$ldiff))
    bind_rows(per, pooled)
  }))
}
dm_all <- function(pred_df, baseline) {
  others <- setdiff(model_cols(pred_df), baseline)
  out <- bind_rows(lapply(others, function(m) dm_panel(pred_df, baseline, m)))
  out %>% group_by(Loss, Symbol) %>% mutate(p_two_sided_BH = p.adjust(p_two_sided, "BH")) %>% ungroup() %>%
    mutate(Test = paste0("Diebold-Mariano (HLN-corrected, Newey-West HAC), h = ", FC_H, "; Conclusion_5pct uses BH-adjusted p"),
           ## the verdict uses the Benjamini-Hochberg-adjusted p-value
           Conclusion_5pct = ifelse(is.na(p_two_sided_BH), "n/a", ifelse(p_two_sided_BH < 0.05,
                                    ifelse(Mean_Loss_Diff < 0, "Model_1 significantly more accurate", "Model_2 significantly more accurate"),
                                    "no significant difference")))
}
dm_vs_huber <- dm_all(cmp_main$preds$test, "Huber")
dm_vs_rw    <- dm_all(cmp_main$preds$test, "RandomWalk")
write.csv(dm_vs_huber, file.path(out_dir, "11_diebold_mariano_vs_Huber_TEST.csv"), row.names = FALSE)
write.csv(dm_vs_rw, file.path(out_dir, "11_diebold_mariano_vs_RandomWalk_TEST.csv"), row.names = FALSE)
## For volatility the no-change forecast is a weak benchmark (daily range is
## noisy); HAR is the standard one, so every model is also tested against it.
if ("HAR" %in% model_cols(cmp_main$preds$test)) {
  dm_vs_har <- dm_all(cmp_main$preds$test, "HAR")
  write.csv(dm_vs_har, file.path(out_dir, "11_diebold_mariano_vs_HAR_TEST.csv"), row.names = FALSE)
}

## ---------------------------------------------------------------------------
## Volatility-specific evaluation
## (1) QLIKE and MSE on the VARIANCE scale. The target is log volatility y, so
##     realised variance is s2 = exp(2y). A log forecast f is converted to a
##     variance forecast with Duan's smearing estimator, h = exp(2f) * mean(exp(2e)),
##     where e are the model's VALIDATION errors (no test information); without
##     it exp(2f) systematically understates the variance. QLIKE =
##     s2/h - log(s2/h) - 1 ranks forecasts correctly even when the volatility
##     proxy is noisy (Patton, 2011); MSE on variance is the other robust loss.
## (2) Diebold-Mariano tests on QLIKE against HAR and the no-change forecast.
## (3) Mincer-Zarnowitz calibration per coin: y = a + b f + u with Newey-West
##     HAC covariance; Wald test of a = 0, b = 1 (chi-square, 2 df).
## ---------------------------------------------------------------------------
vol_loss_frame <- function(pv, pt) {
  ms <- model_cols(pt)
  smear <- vapply(ms, function(m) { e <- pv[[RESP]] - pv[[m]]; mean(exp(2 * e[is.finite(e)])) }, numeric(1))
  s2 <- exp(2 * pt[[RESP]])
  ql <- as.data.frame(lapply(ms, function(m) { h <- exp(2 * pt[[m]]) * smear[[m]]; s2 / h - log(s2 / h) - 1 }), col.names = ms)
  mv <- as.data.frame(lapply(ms, function(m) { h <- exp(2 * pt[[m]]) * smear[[m]]; (s2 - h)^2 }), col.names = ms)
  list(qlike = cbind(pt[, c("Date", "Symbol")], ql), mse_var = cbind(pt[, c("Date", "Symbol")], mv), smear = smear)
}
## DM on an arbitrary per-row loss: per coin, and pooled via the cross-sectional
## mean loss differential per date (same construction as dm_panel)
dm_loss_panel <- function(L, m1, m2, loss_name) {
  per <- bind_rows(lapply(unique(L$Symbol), function(s) {
    d <- L[L$Symbol == s, ]; d <- d[order(d$Date), ]
    cbind(data.frame(Model_1 = m1, Model_2 = m2, Loss = loss_name, Symbol = s), dm_on_diff(d[[m1]] - d[[m2]]))
  }))
  dd <- data.frame(Date = L$Date, ldiff = L[[m1]] - L[[m2]]) %>% group_by(Date) %>%
    summarise(ldiff = mean(ldiff, na.rm = TRUE), .groups = "drop") %>% arrange(Date)
  bind_rows(per, cbind(data.frame(Model_1 = m1, Model_2 = m2, Loss = loss_name, Symbol = "Pooled (cross-sectional mean)"),
                       dm_on_diff(dd$ldiff)))
}
## ---------------------------------------------------------------------------
## Model Confidence Set (Hansen, Lunde & Nason, 2011). Starting
## from all models, repeatedly test equal predictive ability with the T_max
## statistic (each model's mean loss minus the average over surviving models,
## studentised with a circular block bootstrap over dates) and eliminate the
## worst model while the test rejects. A model's MCS p-value is the largest
## elimination p-value up to its removal; models with p >= alpha form the
## (1 - alpha) confidence set of "best" models. Unlike pairwise DM tests this
## controls the error of comparing many models at once.
## L: data frame with Date, Symbol and one loss column per model.
## ---------------------------------------------------------------------------
mcs_cbb <- function(n, bl) { k <- ceiling(n / bl); st <- sample.int(n, k, replace = TRUE)
  ((as.vector(outer(0:(bl - 1), st, "+")) - 1) %% n + 1)[seq_len(n)] }
mcs_tmax <- function(Lm, B = CFG$mcs_B, bl = CFG$block_length, seed = 2028) {
  Lm <- Lm[stats::complete.cases(Lm), , drop = FALSE]; ms <- colnames(Lm); n <- nrow(Lm)
  set.seed(seed)
  Lbar <- colMeans(Lm)
  Lb <- t(vapply(seq_len(B), function(b) colMeans(Lm[mcs_cbb(n, bl), , drop = FALSE]), numeric(length(ms))))
  colnames(Lb) <- ms
  alive <- ms; pv <- setNames(rep(NA_real_, length(ms)), ms); elim <- setNames(rep(NA_integer_, length(ms)), ms)
  p_run <- 0; step <- 0
  while (length(alive) > 1) {
    di <- Lbar[alive] - mean(Lbar[alive])
    dib <- Lb[, alive, drop = FALSE] - rowMeans(Lb[, alive, drop = FALSE])
    dc <- sweep(dib, 2, di)
    se <- pmax(sqrt(colMeans(dc^2)), 1e-12)
    ti <- di / se
    Tb <- apply(sweep(dc, 2, se, "/"), 1, max)
    p <- mean(Tb >= max(ti))
    worst <- alive[which.max(ti)]; step <- step + 1
    p_run <- max(p_run, p); pv[worst] <- p_run; elim[worst] <- step
    alive <- setdiff(alive, worst)
  }
  pv[alive] <- 1
  out <- data.frame(Model = ms, Mean_Loss = Lbar[ms], MCS_p = pv[ms], Elimination_Step = elim[ms], N_Days = n, row.names = NULL)
  for (a in CFG$mcs_alpha) out[[paste0("In_MCS_", round(100 * (1 - a)), "pct")]] <- out$MCS_p >= a
  out[order(-out$MCS_p, out$Mean_Loss), ]
}
## pooled (cross-sectional mean loss per date) and per coin
mcs_panel <- function(L, loss_name) {
  ms <- setdiff(names(L), c("Date", "Symbol", "Window"))
  pooled <- L %>% group_by(Date) %>% summarise(across(all_of(ms), ~ mean(.x, na.rm = TRUE)), .groups = "drop") %>% arrange(Date)
  bind_rows(cbind(data.frame(Loss = loss_name, Symbol = "Pooled (cross-sectional mean)"), mcs_tmax(as.matrix(pooled[, ms]))),
            bind_rows(lapply(CFG$coins, function(s) {
              d <- L[L$Symbol == s, ]; d <- d[order(d$Date), ]
              cbind(data.frame(Loss = loss_name, Symbol = s), mcs_tmax(as.matrix(d[, ms])))
            })))
}
sq_loss_frame <- function(pt) { ms <- model_cols(pt); L <- pt[, c("Date", "Symbol")]
  for (m in ms) L[[m]] <- (pt[[RESP]] - pt[[m]])^2; L }

mincer_zarnowitz <- function(y, f) {
  ok <- is.finite(y) & is.finite(f); y <- y[ok]; f <- f[ok]
  if (length(y) < 20 || sd(f) == 0) return(data.frame(N = length(y), MZ_Intercept = NA, MZ_Slope = NA, SE_Intercept = NA,
                                                      SE_Slope = NA, R2 = NA, Wald_chi2 = NA, Wald_p = NA))
  fit <- lm(y ~ f); V <- sandwich::NeweyWest(fit, prewhite = FALSE); th <- coef(fit) - c(0, 1)
  W <- tryCatch(as.numeric(t(th) %*% solve(V) %*% th), error = function(e) NA_real_)
  data.frame(N = length(y), MZ_Intercept = coef(fit)[[1]], MZ_Slope = coef(fit)[[2]], SE_Intercept = sqrt(V[1, 1]),
             SE_Slope = sqrt(V[2, 2]), R2 = summary(fit)$r.squared, Wald_chi2 = W, Wald_p = pchisq(W, 2, lower.tail = FALSE))
}
{  # volatility loss (QLIKE) evaluation
  vl <- vol_loss_frame(cmp_main$preds$valid, cmp_main$preds$test)
  ms <- names(vl$smear)
  vol_loss_summary <- bind_rows(lapply(c("Pooled", CFG$coins), function(s) {
    ix <- if (s == "Pooled") TRUE else vl$qlike$Symbol == s
    bind_rows(lapply(ms, function(m) data.frame(Model = m, Symbol = s, QLIKE = mean(vl$qlike[[m]][ix], na.rm = TRUE),
                                                 MSE_Variance = mean(vl$mse_var[[m]][ix], na.rm = TRUE),
                                                 Smearing_Factor_Valid = vl$smear[[m]])))
  })) %>% group_by(Symbol) %>%
    mutate(QLIKE_Ratio_vs_RW = QLIKE / QLIKE[Model == "RandomWalk"],
           QLIKE_Ratio_vs_HAR = if ("HAR" %in% Model) QLIKE / QLIKE[Model == "HAR"] else NA_real_,
           MSE_Variance_Ratio_vs_HAR = if ("HAR" %in% Model) MSE_Variance / MSE_Variance[Model == "HAR"] else NA_real_) %>%
    ungroup() %>% arrange(Symbol != "Pooled", Symbol, QLIKE)
  write.csv(vol_loss_summary, file.path(out_dir, "11_volatility_QLIKE_and_variance_MSE_TEST.csv"), row.names = FALSE)
  dm_qlike <- bind_rows(lapply(intersect(c("HAR", "RandomWalk"), ms), function(base)
    bind_rows(lapply(setdiff(ms, base), function(m) dm_loss_panel(vl$qlike, base, m, "QLIKE"))))) %>%
    group_by(Model_1, Symbol) %>% mutate(p_two_sided_BH = p.adjust(p_two_sided, "BH")) %>% ungroup() %>%
    mutate(Test = paste0("Diebold-Mariano on QLIKE (HLN-corrected, Newey-West HAC), h = ", FC_H, "; Conclusion_5pct uses BH-adjusted p"),
           ## the verdict uses the Benjamini-Hochberg-adjusted p-value
           Conclusion_5pct = ifelse(is.na(p_two_sided_BH), "n/a", ifelse(p_two_sided_BH < 0.05,
                                    ifelse(Mean_Loss_Diff < 0, "Model_1 significantly more accurate", "Model_2 significantly more accurate"),
                                    "no significant difference")))
  write.csv(dm_qlike, file.path(out_dir, "11_diebold_mariano_QLIKE_vs_HAR_and_RW_TEST.csv"), row.names = FALSE)
  pt <- cmp_main$preds$test
  mz <- bind_rows(lapply(ms, function(m) bind_rows(lapply(CFG$coins, function(s) {
    d <- pt[pt$Symbol == s, ]; cbind(data.frame(Model = m, Symbol = s), mincer_zarnowitz(d[[RESP]], d[[m]]))
  })))) %>% mutate(Calibrated_5pct = !is.na(Wald_p) & Wald_p >= 0.05)
  write.csv(mz, file.path(out_dir, "11_mincer_zarnowitz_calibration_TEST.csv"), row.names = FALSE)
  mcs_qlike_test <- mcs_panel(vl$qlike, "QLIKE")
  print(as.data.frame(vol_loss_summary %>% filter(Symbol == "Pooled") %>%
                        dplyr::select(Model, QLIKE, QLIKE_Ratio_vs_HAR, QLIKE_Ratio_vs_RW, MSE_Variance_Ratio_vs_HAR)), row.names = FALSE)
}
## Model Confidence Set on the TEST period (squared error on the target scale
## for both targets; QLIKE added for volatility)
mcs_test <- bind_rows(mcs_panel(sq_loss_frame(cmp_main$preds$test), "Squared_error"),
                      if (exists("mcs_qlike_test")) mcs_qlike_test)
write.csv(mcs_test, file.path(out_dir, "11_model_confidence_set_TEST.csv"), row.names = FALSE)
print(as.data.frame(mcs_test %>% filter(grepl("^Pooled", Symbol)) %>% dplyr::select(Loss, Model, Mean_Loss, MCS_p, starts_with("In_MCS"))),
      row.names = FALSE)
stage_end()

## Per-coin stability selection (cached), used by Sec. 19.
COIN_SEL <- list()
coin_selection <- function(cn) {
  if (!is.null(COIN_SEL[[cn]])) return(COIN_SEL[[cn]])
  tr <- train_d[train_d$Symbol == cn, ]; va <- valid_d[valid_d$Symbol == cn, ]
  msc <- run_ms_multiple(tr, va, predictor_cols, n_runs = CFG$coin_n_runs, ms_args = CFG$coin_ms,
                         base_seed = 600 + match(cn, CFG$coins) * 10, rule = "stability",
                         pi_thr = CFG$coin_stability_pi, min_features = CFG$coin_min_features,
                         max_features = CFG$coin_max_features)
  COIN_SEL[[cn]] <<- msc
  msc
}
#############################################################################
# 12. Per-coin bias with HAC inference
#############################################################################
stage_start("12. Per-coin forecast bias...")
per_coin_bias <- function(pred_df, model) {
  bind_rows(lapply(unique(pred_df$Symbol), function(s) {
    d <- pred_df[pred_df$Symbol == s, ]; d <- d[order(d$Date), ]
    e <- d[[RESP]] - d[[model]]
    f <- lm(e ~ 1); se <- sqrt(sandwich::NeweyWest(f, prewhite = FALSE)[1, 1])
    data.frame(Model = model, Symbol = s, N = length(e), Mean_Error = mean(e), HAC_SE = se,
               t_HAC = mean(e) / se, df = length(e) - 1, p_value = 2 * pt(-abs(mean(e) / se), length(e) - 1),
               Median_Error = median(e), Pct_Underpredicted = 100 * mean(e > 0))
  }))
}
bias_table <- bind_rows(lapply(intersect(c("Huber", "OLS", "RandomWalk", "HistoricalMean", best_model_by_validation),
                                         model_cols(cmp_main$preds$test)),
                               function(m) per_coin_bias(cmp_main$preds$test, m)))
bias_table <- bias_table %>% group_by(Model) %>% mutate(p_BH = p.adjust(p_value, "BH")) %>% ungroup()
write.csv(bias_table, file.path(out_dir, "12_per_coin_bias_TEST.csv"), row.names = FALSE)

save_plot("12_actual_vs_predicted_volatility_by_coin", 13, 6.5, function() {
  d0 <- cmp_main$preds$test
  if (HUBER_INTERCEPT_ONLY) {
    ## constant forecast: a scatter would be a vertical line, so show each
    ## coin's realised distribution against the constant forecast, the
    ## no-change forecast and the realised test-period mean
    par(mfrow = c(2, ceiling(length(CFG$coins) / 2)), las = 1, mar = c(4, 4, 3.2, 1), oma = c(0, 0, 2.5, 0))
    for (s in CFG$coins) {
      d <- d0[d0$Symbol == s, ]
      hist(d[[RESP]], breaks = 40, main = s, xlab = paste("Realised", tolower(TARGET_LABEL)), col = "grey85", border = "white")
      abline(v = d$Huber[1], col = "red3", lwd = 2)
      abline(v = mean(d$RW_pred), col = "darkgreen", lwd = 2, lty = 2)
      abline(v = mean(d[[RESP]]), col = "navy", lwd = 2, lty = 3)
      mtext(sprintf("forecast %.3f | RW %.3f | realised mean %.3f",
                    d$Huber[1], mean(d$RW_pred), mean(d[[RESP]])), side = 3, line = 0.2, cex = 0.62)
      if (s == CFG$coins[1]) legend("topleft", c("Huber forecast (constant)", "Random walk", "Realised mean"),
                                    col = c("red3", "darkgreen", "navy"), lty = c(1, 2, 3), lwd = 2, bg = "white", cex = 0.7)
    }
    mtext(paste0("Intercept-only Huber model: the TEST forecast is the constant ", signif(d0$Huber[1], 3),
                 " for every coin and day"), outer = TRUE, cex = 1, font = 2)
    return(invisible())
  }
  par(mfrow = c(2, ceiling(length(CFG$coins) / 2)), las = 1, mar = c(4, 4, 2, 1))
  for (s in CFG$coins) {
    d <- d0[d0$Symbol == s, ]
    plot(d$Huber, d[[RESP]], pch = 19, cex = 0.5, col = adjustcolor("navy", 0.4), main = s,
         xlab = paste("Forecast (Huber):", tolower(TARGET_LABEL)), ylab = "Realised")
    abline(0, 1, col = "red3", lty = 2, lwd = 2)
  }
})
stage_end()

#############################################################################
# 13. Split-conformal prediction intervals
#############################################################################
stage_start("13. Conformal prediction intervals...")
# score s_i = |y_i - yhat_i|, calibrated per coin on the VALIDATION set. Log
# volatility is roughly homoscedastic, so plain (unnormalised) split-conformal
# intervals are used (conf_scale = 1).
conf_scale <- function(d) rep(1, nrow(d))
conformal_intervals <- function(calib, target, model, alpha = CFG$conformal_alpha) {
  q_by <- sapply(unique(calib$Symbol), function(s) {
    d <- calib[calib$Symbol == s, ]; sc <- abs(d[[RESP]] - d[[model]]) / conf_scale(d)
    n <- sum(is.finite(sc)); quantile(sc, min(1, ceiling((n + 1) * (1 - alpha)) / n), na.rm = TRUE, type = 1)
  })
  names(q_by) <- unique(calib$Symbol)
  q <- as.numeric(q_by[target$Symbol])
  lo <- target[[model]] - q * conf_scale(target); hi <- target[[model]] + q * conf_scale(target)
  list(lower = lo, upper = hi, q_by_coin = q_by)
}
ci <- conformal_intervals(cmp_main$preds$valid, cmp_main$preds$test, "Huber")
td <- cmp_main$preds$test
td$PI_lower <- ci$lower; td$PI_upper <- ci$upper
td$Covered <- td[[RESP]] >= td$PI_lower & td[[RESP]] <= td$PI_upper
ci_summary <- td %>% group_by(Symbol) %>% summarise(N = n(), Coverage = mean(Covered), Mean_Width_logvol = mean(PI_upper - PI_lower),
                                                    Median_Width_logvol = median(PI_upper - PI_lower), .groups = "drop") %>%
  mutate(Nominal = 1 - CFG$conformal_alpha, Conformal_q = as.numeric(ci$q_by_coin[Symbol]))
ci_summary <- bind_rows(ci_summary, data.frame(Symbol = "Pooled", N = nrow(td), Coverage = mean(td$Covered),
                                               Mean_Width_logvol = mean(td$PI_upper - td$PI_lower),
                                               Median_Width_logvol = median(td$PI_upper - td$PI_lower), Nominal = 1 - CFG$conformal_alpha))
write.csv(ci_summary, file.path(out_dir, "13_conformal_interval_coverage_TEST.csv"), row.names = FALSE)
save_plot("13_volatility_forecast_intervals_by_coin", 14, 7, function() {
  par(mfrow = c(2, ceiling(length(CFG$coins) / 2)), las = 1, mar = c(4, 5, 2.5, 1))
  for (s in CFG$coins) {
    d <- td[td$Symbol == s, ]; d <- d[order(d$Date), ]; x <- d$Date + 1
    r2 <- 100 * (1 - sum((d[[RESP]] - d$Huber)^2) / sum((d[[RESP]] - d$RW_pred)^2))
    cov_s <- 100 * mean(d$Covered)
    plot(x, d[[RESP]], type = "n", ylim = range(c(d$PI_lower, d$PI_upper, d[[RESP]]), na.rm = TRUE),
         main = sprintf("%s  (R2_OOS vs RW = %.2f%%, coverage = %.0f%%)", s, r2, cov_s), cex.main = 0.9,
         xlab = "", ylab = TARGET_LABEL)
    polygon(c(x, rev(x)), c(d$PI_upper, rev(d$PI_lower)), col = adjustcolor("grey50", 0.35), border = NA)
    lines(x, d$RW_pred, col = adjustcolor("darkgreen", 0.45), lty = 2, lwd = 0.8)   # no-change forecast
    points(x, d[[RESP]], pch = 19, cex = 0.35, col = "navy")
    lines(x, d$Huber, col = "red3", lwd = 1.6)
    if (s == CFG$coins[1]) legend("topright", c("Realised", "Huber forecast",
                                                "No-change (today's vol)", "95% interval"),
                                  col = c("navy", "red3", "darkgreen", "grey50"), pch = c(19, NA, NA, 15),
                                  lty = c(NA, 1, 2, NA), bty = "n", cex = 0.8)
  }
})
stage_end()

#############################################################################
# 14. Feature-selection methods: accuracy, stability, conditioning, COST
#############################################################################
stage_start("14. Feature-selection method comparison (accuracy, stability, cost)...")
k_top <- max(3, length(selected_features))
## feature set carrying the number of model estimations the selector made
## a "fit" = one estimation of one model on one training sample;
## for penalised paths every lambda on every CV fold counts as one fit
## (warm-started), for the random forest one tree is one fit.
with_fits <- function(feats, n) structure(feats, n_fits = n)
date_block_foldid <- function(dates, K = 5) { ud <- sort(unique(dates)); cut(seq_along(ud), K, labels = FALSE)[match(dates, ud)] }

sel_lasso <- function(df) {
  fid <- date_block_foldid(df$Date)
  X <- as.matrix(df[, predictor_cols]); cv <- glmnet::cv.glmnet(X, df[[RESP]], alpha = 1, foldid = fid)
  cf <- as.matrix(coef(cv, s = "lambda.min"))
  with_fits(setdiff(rownames(cf)[cf[, 1] != 0], "(Intercept)"), (max(fid) + 1) * length(cv$lambda))
}
sel_adalasso <- function(df) {
  X <- as.matrix(df[, predictor_cols]); fid <- date_block_foldid(df$Date)
  r <- glmnet::cv.glmnet(X, df[[RESP]], alpha = 0, foldid = fid)
  b <- as.numeric(coef(r, s = "lambda.min"))[-1]
  cv <- glmnet::cv.glmnet(X, df[[RESP]], alpha = 1, penalty.factor = 1 / (abs(b) + 1e-8), foldid = fid)
  cf <- as.matrix(coef(cv, s = "lambda.min"))
  with_fits(setdiff(rownames(cf)[cf[, 1] != 0], "(Intercept)"), (max(fid) + 1) * (length(r$lambda) + length(cv$lambda)))
}
sel_scad <- function(df) {
  if (!HAS[["ncvreg"]]) return(character(0))
  fid <- date_block_foldid(df$Date)
  X <- as.matrix(df[, predictor_cols]); cv <- ncvreg::cv.ncvreg(X, df[[RESP]], penalty = "SCAD", fold = fid)
  cf <- coef(cv); with_fits(setdiff(names(cf)[cf != 0], "(Intercept)"), (max(fid) + 1) * length(cv$lambda))
}
sel_rfe <- function(df) {
  fid <- date_block_foldid(df$Date)
  idx <- lapply(sort(unique(fid)), function(k) which(fid != k)); names(idx) <- paste0("Fold", seq_along(idx))
  ctrl <- caret::rfeControl(functions = caret::lmFuncs, method = "cv", index = idx)
  r <- caret::rfe(x = df[, predictor_cols], y = df[[RESP]], sizes = k_top, rfeControl = ctrl)
  ## per resample and on the full sample: one fit with all features (ranking) + one per subset size
  with_fits(head(caret::predictors(r), k_top), (length(idx) + 1) * (1 + length(k_top)))
}
sel_rf_imp <- function(df) {
  rf <- ranger::ranger(as.formula(paste(RESP, "~", paste(predictor_cols, collapse = "+"))), data = df[, c(RESP, predictor_cols)],
                       num.trees = 200, importance = "permutation", num.threads = 2)
  with_fits(names(sort(rf$variable.importance, decreasing = TRUE))[seq_len(k_top)], rf$num.trees)   # unit: trees
}
sel_step <- function(df, kpen) {
  dat <- df[, c(RESP, predictor_cols)]
  m0 <- lm(as.formula(paste(RESP, "~ 1")), data = dat)
  st <- stats::step(m0, scope = list(lower = ~1, upper = as.formula(paste("~", paste(predictor_cols, collapse = "+")))),
                    direction = "forward", steps = k_top, k = kpen, trace = 0)
  sel <- setdiff(names(coef(st)), "(Intercept)"); p <- length(predictor_cols)
  ## add1() fits every remaining candidate at each step; a final step is
  ## evaluated (and rejected) unless the step limit was reached
  n_steps <- if (length(sel) < k_top) length(sel) + 1 else length(sel)
  with_fits(sel, 1 + sum(p - seq_len(n_steps) + 1))
}
sel_simple_ga <- function(df, seed = 99, pop_size = CFG$ms$pop_size, max_iter = CFG$ms$max_iter) {
  # classical GA with OLS in-sample MAE (the "Genetic Algorithm" benchmark of the original submission)
  set.seed(seed); p <- length(predictor_cols); X <- as.matrix(df[, predictor_cols]); y <- df[[RESP]]
  fit_of <- function(b) { S <- which(b == 1); if (!length(S)) return(Inf)
    f <- tryCatch(lm.fit(cbind(1, X[, S, drop = FALSE]), y), error = function(e) NULL); if (is.null(f) || any(is.na(f$coefficients))) return(Inf)
    v <- if (length(S) > 1) max(vif_from_cor(X[, S, drop = FALSE])) else 1
    0.7 * mean(abs(f$residuals)) / sd(y) + 0.2 * length(S) / p + 0.1 * max(0, v - 10) }
  pop <- matrix(rbinom(pop_size * p, 1, 0.3), pop_size, p); fv <- apply(pop, 1, fit_of)
  for (g in seq_len(max_iter)) {
    el <- pop[order(fv)[1:2], ]; np <- el
    while (nrow(np) < pop_size) {
      t1 <- sample(pop_size, 3); t2 <- sample(pop_size, 3)
      a <- pop[t1[which.min(fv[t1])], ]; b <- pop[t2[which.min(fv[t2])], ]
      cpt <- sample(p - 1, 1); ch <- c(a[1:cpt], b[(cpt + 1):p]); fl <- runif(p) < 1 / p; ch[fl] <- 1 - ch[fl]
      if (!sum(ch)) ch[sample(p, 1)] <- 1; np <- rbind(np, ch)
    }
    pop <- np; fv <- apply(pop, 1, fit_of)
  }
  with_fits(predictor_cols[pop[which.min(fv), ] == 1], pop_size * (max_iter + 1))   # OLS fits, in-sample
}
PLAIN_GA_EXTRA <- c(list(use_obl = FALSE, use_gsm = FALSE, use_qid = FALSE, use_adaptive_pm = FALSE, tune_k = TRUE,
                         one_se_rule = FALSE, seed_with_lasso = FALSE, lambda2 = 0, lambda3 = 0),   # accuracy + size only
                    if (!isTRUE(CFG$plain_ga_prescreen)) list(screen_top = 0))                     # all features
## Section 14 benchmark: the faithful Huang & Wang GA (all features unless
## plain_ga_prescreen = TRUE). `settings` overrides CFG$hw_ga.
sel_plain_joint_ga <- function(df, seed = 77, settings = list()) {
  feats <- if (isTRUE(CFG$plain_ga_prescreen)) screen_features(df, predictor_cols, CFG$screen_top) else predictor_cols
  a <- utils::modifyList(CFG$hw_ga, settings)
  do.call(huang_wang_ga, c(list(X = as.matrix(df[, feats]), y = df[[RESP]], feature_names = feats, dates = df$Date,
                               weights = coin_weights(df$Symbol), groups = df$Symbol, seed = seed,
                               sigma = NULL), a))
}
HW_STAB_SETTINGS <- if (identical(CFG$hw_ga_stability_settings, "reduced"))
  list(pop_size = 30, max_gen = 60, patience = 15) else list()

N_KTUNE_FITS <- length(CFG$huber_k_grid) * CFG$ms$cv_folds     # Huber fits made by tune_k_cv()
tune_k_on_valid <- function(features) tune_k_cv(train_d, features)   # forward-chaining CV on training data (3.3)

fs_methods <- list(
  "Multi-Strategy Integration (ours)" = list(full = NULL, stab = ms_selector),
  "Plain joint GA (after Huang & Wang 2006)" = list(full = function(df) sel_plain_joint_ga(df),
                                                     stab = function(df, b) sel_plain_joint_ga(df, seed = 7000 + b, settings = HW_STAB_SETTINGS)$selected_features),
  "Classical GA (OLS, sequential)" = list(full = function(df) sel_simple_ga(df), stab = function(df, b) sel_simple_ga(df, seed = 8000 + b, pop_size = CFG$stability_ms$pop_size, max_iter = CFG$stability_ms$max_iter)),
  "LASSO (blocked CV)" = list(full = sel_lasso, stab = function(df, b) sel_lasso(df)),
  "Adaptive LASSO" = list(full = sel_adalasso, stab = function(df, b) sel_adalasso(df)),
  "SCAD" = list(full = sel_scad, stab = function(df, b) sel_scad(df)),
  "RFE (linear)" = list(full = sel_rfe, stab = function(df, b) sel_rfe(df)),
  "Random Forest importance (top-k)" = list(full = sel_rf_imp, stab = function(df, b) sel_rf_imp(df)),
  "Forward stepwise (AIC)" = list(full = function(df) sel_step(df, 2), stab = function(df, b) sel_step(df, 2)),
  "Forward stepwise (BIC)" = list(full = function(df) sel_step(df, log(nrow(df))), stab = function(df, b) sel_step(df, log(nrow(df))))
)
if (!HAS[["ncvreg"]]) fs_methods[["SCAD"]] <- NULL

## Target-specific accuracy of a forecast (used in 14b and the
## stability-vs-accuracy plot): QLIKE ratio to the no-change forecast with
## Duan smearing from the validation sample.
acc_B_fun <- function(pt, pv) {
  y <- test_d[[RESP]] + test_d$CoinOffset
  sm <- { e <- (valid_d[[RESP]] + valid_d$CoinOffset) - pv; mean(exp(2 * e[is.finite(e)])) }
  sm_rw <- { e <- valid_d[[RESP]] - valid_d$RW_pred; mean(exp(2 * e[is.finite(e)])) }
  s2 <- exp(2 * y); hh <- exp(2 * pt) * sm; hr <- exp(2 * (test_d$RW_pred + test_d$CoinOffset)) * sm_rw
  ql <- function(h) mean(s2 / h - log(s2 / h) - 1, na.rm = TRUE)
  ql(hh) / ql(hr)
}

#############################################################################
# 14b. Exact stability of our procedure
#############################################################################
## The default stability figure for our method is the Jaccard similarity of
## its INDIVIDUAL half-sample searches; the model we report is their frequency
## aggregate. With CFG$exact_stability = TRUE the whole procedure is rerun on
## the same stability_B outer half-samples that stability_runner() gives every
## benchmark (same seeds -> identical half-samples), and the Jaccard of the
## FINAL sets is used in the comparison table. Variants of the procedure
## (CFG$exact_stability_variants = "all") are measured the same way, and each
## is also fitted on the full training sample to report its test accuracy, so
## stability is never bought blindly with accuracy.
exact_stab <- NULL
if (isTRUE(CFG$exact_stability)) {
  stab_variants <- list(
    "Reported settings" = list(),
    "Screen once" = list(screen_once = TRUE),
    "Complementary pairs" = list(pairs = TRUE),
    "Clusters |r| >= 0.9" = list(cluster_r = 0.9),
    "More runs (n_runs = 30)" = list(n_runs = 30),
    "Combined (screen once + pairs + clusters + 30 runs)" = list(screen_once = TRUE, pairs = TRUE, cluster_r = 0.9, n_runs = 30))
  if (!identical(CFG$exact_stability_variants, "all")) stab_variants <- stab_variants[1]
  ## the procedure's own settings (so "Reported settings" = what CFG currently uses)
  base_opts <- list(screen_once = CFG$stab_screen_once, pairs = CFG$stab_pairs, cluster_r = CFG$stab_cluster_r, n_runs = CFG$n_runs)
  run_proc <- function(df, o, seed) ms_stability_procedure(df, o$n_runs, seed = seed, screen_once = o$screen_once,
                                                           pairs = o$pairs, cluster_r = o$cluster_r)
  exact_rows <- list(); exact_stab <- list()
  for (vn in names(stab_variants)) {
    o <- utils::modifyList(base_opts, stab_variants[[vn]])
    message("  Exact stability: ", vn, " (", CFG$stability_B, " outer half-samples x ", o$n_runs, " runs)")
    outer <- lapply(seq_len(CFG$stability_B), function(b) {
      set.seed(1000 + b)                                   # identical to stability_runner()
      sub <- train_d[rows_for_dates(train_d$Date, subsample_dates(train_d$Date)), ]
      elapsed_of(run_proc(sub, o, seed = 20000 + 100 * b)$selected_features)
    })
    st <- stability_from_selections(lapply(outer, `[[`, "value"), vapply(outer, `[[`, numeric(1), "sec"), vn)
    ## the variant on the full training sample -> its model and test accuracy
    if (vn == "Reported settings") { f_full <- selected_features; k_full <- joint_best_k }
    else { pr <- run_proc(train_d, o, seed = 42); f_full <- pr$selected_features; k_full <- pr$best_k }
    fit <- tryCatch(fit_huber(train_d, RESP, f_full, k = k_full, weights = w_train), error = function(e) NULL)
    tm <- if (is.null(fit)) rep(NA, 8) else forecast_metrics(test_d[[RESP]], predict(fit, newdata = test_d), test_d$RW_pred, off = test_d$CoinOffset)
    accb <- if (is.null(fit)) NA_real_ else acc_B_fun(predict(fit, newdata = test_d) + test_d$CoinOffset,
                                                    predict(fit, newdata = valid_d) + valid_d$CoinOffset)
    exact_stab[[vn]] <- st
    exact_rows[[vn]] <- data.frame(Variant = vn, Screen_Once = o$screen_once, Complementary_Pairs = o$pairs,
      Cluster_r = o$cluster_r, N_Runs = o$n_runs, Outer_Half_Samples = CFG$stability_B,
      Jaccard_Final_Set = st$avg_jaccard, Jaccard_CI_Lower = unname(st$jaccard_ci[1]), Jaccard_CI_Upper = unname(st$jaccard_ci[2]),
      Mean_Size_Final_Set = mean(vapply(outer, function(z) length(z$value), numeric(1))),
      Pct_Empty_Final_Set = mean(vapply(outer, function(z) !length(z$value), logical(1))),
      Mean_Wall_sec_per_Procedure = st$mean_time_sec,
      Full_Sample_Features = paste(f_full, collapse = "; "), Full_Sample_k = k_full,
      Test_MSE = tm[["MSE"]], Test_R2_OOS_vs_RW = tm[["R2_OOS_vs_RW"]], Test_Accuracy_B = accb,
      Accuracy_B_Metric = "QLIKE / QLIKE of no-change (lower = better)", stringsAsFactors = FALSE)
  }
  exact_tab <- bind_rows(exact_rows) %>%
    mutate(Jaccard_Single_Runs_Reported = stability_ms$avg_jaccard,
           Note = "Jaccard_Final_Set: whole procedure repeated on the same outer half-samples as the benchmarks; Jaccard_Single_Runs_Reported: agreement of individual half-sample searches (default measure)")
  write.csv(exact_tab, file.path(out_dir, "14b_exact_stability_ours.csv"), row.names = FALSE)
  print(as.data.frame(exact_tab[, c("Variant", "Jaccard_Final_Set", "Jaccard_CI_Lower", "Jaccard_CI_Upper", "Mean_Size_Final_Set",
                                    "Test_R2_OOS_vs_RW", "Test_Accuracy_B")]), row.names = FALSE)
}

fs_results <- list(); fs_pred_test <- list(); fs_pred_valid <- list()
for (mname in names(fs_methods)) {
  message("  Feature selection: ", mname)
  if (mname == "Multi-Strategy Integration (ours)") {
    feats <- selected_features; k_used <- joint_best_k
    t_sel <- sum(ms_multi$summary_table$Elapsed_sec)
    n_fits <- sum(ms_multi$summary_table$N_Fitness_Evals) * CFG$ms$cv_folds + N_KTUNE_FITS     # + final k re-tuning
    t_cpu <- MS_CPU_SEC; n_runs_m <- CFG$n_runs; t_wall <- MS_WALL_SEC
    t_note <- paste0(CFG$n_runs, " subsample runs on ", N_CORES, " parallel workers; Selection_Time_sec = run times summed over workers ",
                     "(inflated by CPU sharing); Wall_Clock_sec = whole procedure incl. frequency rule and k re-tuning")
    stab <- if (!is.null(exact_stab)) exact_stab[["Reported settings"]] else stability_ms
  } else {
    e <- elapsed_of(tryCatch(fs_methods[[mname]]$full(train_d), error = function(err) { message("    failed: ", conditionMessage(err)); character(0) }))
    out <- e$value; t_sel <- e$sec; t_cpu <- e$cpu; n_runs_m <- 1
    if (is.list(out)) { feats <- out$selected_features; k_used <- out$best_k; n_fits <- out$n_model_fits
                        if (!is.finite(k_used %||% NA_real_)) {          # SVR learner: Huber k tuned afterwards
                          e2 <- elapsed_of(tune_k_on_valid(feats)); k_used <- e2$value; t_sel <- t_sel + e2$sec
                          t_cpu <- t_cpu + e2$cpu; n_fits <- n_fits + N_KTUNE_FITS }
                        t_note <- paste0("single run; ", if (identical(CFG$hw_ga$learner, "svr"))
                                           "SVR fitness with C and gamma genes (Huber k tuned afterwards by CV)" else
                                           "Huber fitness with k genes", "; fitness = W_A x CV accuracy + W_F / sum(C_i F_i); GA settings of Huang & Wang (2006): ",
                                         "population ", CFG$hw_ga$pop_size, ", stopped after ", out$generations_used,
                                         " generations (", out$stopped_by, "); full sample evaluated on ", N_CORES, " workers") }
    else { n_fits <- attr(out, "n_fits") %||% NA_real_; feats <- as.character(out); e2 <- elapsed_of(tune_k_on_valid(feats))
           k_used <- e2$value; t_sel <- t_sel + e2$sec; t_cpu <- t_cpu + e2$cpu
           n_fits <- n_fits + if (length(feats)) N_KTUNE_FITS else 0
           t_note <- "selection, then k tuned by forward-chaining CV (sequential)" }
    stab <- stability_runner(fs_methods[[mname]]$stab, CFG$stability_B, mname)
  }
  if (mname != "Multi-Strategy Integration (ours)") t_wall <- t_sel
  fit <- tryCatch(fit_huber(train_d, RESP, feats, k = k_used, weights = w_train), error = function(e) NULL)
  tm <- if (is.null(fit)) rep(NA, 8) else forecast_metrics(test_d[[RESP]], predict(fit, newdata = test_d), test_d$RW_pred, off = test_d$CoinOffset)
  vm <- if (is.null(fit)) rep(NA, 8) else forecast_metrics(valid_d[[RESP]], predict(fit, newdata = valid_d), valid_d$RW_pred, off = valid_d$CoinOffset)
  ## keep forecasts (original scale) for the Diebold-Mariano comparison below
  if (!is.null(fit)) {
    fs_pred_test[[mname]] <- predict(fit, newdata = test_d) + test_d$CoinOffset
    fs_pred_valid[[mname]] <- predict(fit, newdata = valid_d) + valid_d$CoinOffset
  }
  vv <- vif_analysis(train_d, feats)
  fs_results[[mname]] <- data.frame(
    Method = mname, N_Features = length(feats), Features = paste(feats, collapse = "; "), Huber_k = k_used,
    Max_VIF = if (nrow(vv) && any(is.finite(vv$VIF))) max(vv$VIF, na.rm = TRUE) else NA_real_, N_VIF_gt_10 = sum(vv$VIF > 10, na.rm = TRUE),
    Jaccard_Stability = stab$avg_jaccard, Jaccard_SE = stab$jaccard_se,
    Jaccard_CI_Lower = unname(stab$jaccard_ci[1]), Jaccard_CI_Upper = unname(stab$jaccard_ci[2]),
    Valid_MSE = vm[["MSE"]], Test_MSE = tm[["MSE"]], Test_R2_OOS_vs_RW = tm[["R2_OOS_vs_RW"]],
    Test_Spearman = tm[["Spearman"]], Test_RGA = tm[["RGA"]], Test_MAE = tm[["MAE"]],
    Selection_Time_sec = t_sel, Mean_Time_per_Stability_Replicate_sec = stab$mean_time_sec,
    N_Model_Fits = n_fits,
    Fit_Unit = switch(mname, "Random Forest importance (top-k)" = "trees (+ Huber fits for k)",
                      "LASSO (blocked CV)" = , "Adaptive LASSO" = , "SCAD" = "path points x CV folds (+ Huber fits for k)",
                      "Classical GA (OLS, sequential)" = "OLS fits (+ Huber fits for k)",
                      "RFE (linear)" = , "Forward stepwise (AIC)" = , "Forward stepwise (BIC)" = "OLS fits (+ Huber fits for k)",
                      "Huber fits x CV folds"),
    N_Search_Runs = n_runs_m, Time_per_Search_Run_sec = t_sel / n_runs_m,
    Wall_Clock_sec = t_wall, CPU_sec = t_cpu, Timing_Note = t_note,
    Stability_Measure = if (mname == "Multi-Strategy Integration (ours)" && is.null(exact_stab))
      "agreement of the individual half-sample searches (final aggregated set not resampled; set CFG$exact_stability = TRUE)"
      else "final selected sets on the same outer half-samples", stringsAsFactors = FALSE)
  fs_results[[mname]]$Stability_pi_hat <- list(stab$pi_hat)
}
fs_comparison <- bind_rows(lapply(fs_results, function(r) r[, setdiff(names(r), "Stability_pi_hat")]))
write.csv(fs_comparison, file.path(out_dir, "14_feature_selection_method_comparison.csv"), row.names = FALSE)
## Diebold-Mariano: ours vs every other selection method. Each
## method's Huber forecasts on the TEST set; squared error on the target scale
## and, for volatility, QLIKE on the variance scale (Duan smearing from the
## method's own validation errors). Per coin and pooled (cross-sectional mean
## loss differential); Benjamini-Hochberg across methods within each coin/loss.
ours_fs <- "Multi-Strategy Integration (ours)"
if (ours_fs %in% names(fs_pred_test) && length(fs_pred_test) > 1) {
  fs_ids <- setNames(make.names(names(fs_pred_test)), names(fs_pred_test))
  mk_frame <- function(d, preds) { out <- data.frame(Date = d$Date, Symbol = d$Symbol, y = d[[RESP]] + d$CoinOffset)
    names(out)[3] <- RESP; for (m in names(preds)) out[[fs_ids[[m]]]] <- preds[[m]]; out }
  fs_pt <- mk_frame(test_d, fs_pred_test); fs_pv <- mk_frame(valid_d, fs_pred_valid)
  L_sq <- fs_pt[, c("Date", "Symbol")]; for (m in fs_ids) L_sq[[m]] <- (fs_pt[[RESP]] - fs_pt[[m]])^2
  loss_sets <- list(Squared_error = L_sq)
  loss_sets$QLIKE <- vol_loss_frame(fs_pv, fs_pt)$qlike
  fs_dm <- bind_rows(lapply(names(loss_sets), function(ln) bind_rows(lapply(setdiff(names(fs_ids), ours_fs), function(m)
    dm_loss_panel(loss_sets[[ln]], fs_ids[[ours_fs]], fs_ids[[m]], ln) %>% mutate(Model_1 = ours_fs, Model_2 = m))))) %>%
    group_by(Loss, Symbol) %>% mutate(p_two_sided_BH = p.adjust(p_two_sided, "BH")) %>% ungroup() %>%
    mutate(Conclusion_5pct_BH = ifelse(is.na(p_two_sided_BH), "n/a", ifelse(p_two_sided_BH < 0.05,
             ifelse(Mean_Loss_Diff < 0, "ours significantly more accurate", "other method significantly more accurate"),
             "no significant difference")))
  write.csv(fs_dm, file.path(out_dir, "14_diebold_mariano_ours_vs_other_selectors_TEST.csv"), row.names = FALSE)
  print(as.data.frame(fs_dm %>% filter(grepl("^Pooled", Symbol)) %>%
                        dplyr::select(Loss, Model_2, Mean_Loss_Diff, DM_HLN, p_two_sided, p_two_sided_BH)), row.names = FALSE)
}
## Stability vs accuracy. Each selector is a point: x = Jaccard
## stability of its selected set across half-samples (with 95% CI), y = test
## accuracy of the Huber model on its features. Panel A: squared-error R2_OOS
## vs the no-change forecast; panel B: the target's own loss -- QLIKE ratio to
## the no-change forecast (volatility; < 1 = better), mean daily cross-sectional
## Spearman (return). Dashed line: Pareto frontier
## (no selector is both more stable and more accurate than a point on it).
sa <- fs_comparison %>% dplyr::select(Method, N_Features, Jaccard_Stability, Jaccard_CI_Lower, Jaccard_CI_Upper, Test_R2_OOS_vs_RW, Test_Spearman)
acc_B <- setNames(rep(NA_real_, nrow(sa)), sa$Method)
for (mname in intersect(sa$Method, names(fs_pred_test))) acc_B[[mname]] <- acc_B_fun(fs_pred_test[[mname]], fs_pred_valid[[mname]])
sa$Accuracy_B <- unname(acc_B[sa$Method])
acc_B_lab <- "Test QLIKE / QLIKE of no-change (lower = better)"
sa$Accuracy_B_Metric <- acc_B_lab
pareto <- function(x, y) { ok <- which(is.finite(x) & is.finite(y))
  ok[vapply(ok, function(i) !any(x[ok] >= x[i] & y[ok] >= y[i] & (x[ok] > x[i] | y[ok] > y[i])), logical(1))] }
sa$Pareto_A <- seq_len(nrow(sa)) %in% pareto(sa$Jaccard_Stability, sa$Test_R2_OOS_vs_RW)
sa$Pareto_B <- seq_len(nrow(sa)) %in% pareto(sa$Jaccard_Stability, -sa$Accuracy_B)
write.csv(sa, file.path(out_dir, "14_stability_vs_accuracy.csv"), row.names = FALSE)
save_plot("14_stability_vs_accuracy", 13, 6.4, function() {
  par(mfrow = c(1, 2), las = 1, mar = c(4.5, 5, 3, 1), oma = c(2, 0, 0, 0))
  ours_i <- grepl("ours", sa$Method)
  cols <- ifelse(ours_i, "red3", adjustcolor("steelblue4", 0.8)); pchs <- ifelse(ours_i, 19, 21)
  cexs <- 0.9 + 0.35 * sqrt(pmax(sa$N_Features, 0))
  short_map <- c("Multi-Strategy Integration (ours)" = "Multi-Strategy (ours)", "Plain joint GA (after Huang & Wang 2006)" = "Plain GA",
                 "Classical GA (OLS, sequential)" = "Classical GA", "LASSO (blocked CV)" = "LASSO", "Random Forest importance (top-k)" = "RF importance",
                 "Forward stepwise (AIC)" = "Stepwise AIC", "Forward stepwise (BIC)" = "Stepwise BIC", "RFE (linear)" = "RFE")
  short <- ifelse(sa$Method %in% names(short_map), short_map[sa$Method], sa$Method)
  short <- paste0(short, ifelse(sa$N_Features == 0, " [0 feat.]", ""))
  panel <- function(y, ylab, main, front, lower_better = FALSE) {
    ok <- is.finite(sa$Jaccard_Stability) & is.finite(y)
    if (!any(ok)) { plot.new(); title(main = paste(main, "(not available)")); return(invisible()) }
    xr <- range(c(sa$Jaccard_CI_Lower, sa$Jaccard_CI_Upper, sa$Jaccard_Stability), na.rm = TRUE)
    yr <- range(y[ok]); yr <- yr + c(-0.12, 0.12) * max(diff(yr), 1e-6)
    plot(sa$Jaccard_Stability[ok], y[ok], type = "n", xlim = c(max(xr[1] - 0.03, -0.02), min(xr[2] + 0.25, 1.03)), ylim = yr,
         xlab = "Selection stability (mean pairwise Jaccard, 95% CI)", ylab = ylab, main = main)
    grid(col = "grey90")
    segments(sa$Jaccard_CI_Lower[ok], y[ok], sa$Jaccard_CI_Upper[ok], y[ok], col = adjustcolor(cols[ok], 0.5), lwd = 1.5)
    f <- front[front %in% which(ok)]; f <- f[order(sa$Jaccard_Stability[f])]
    if (length(f) > 1) lines(sa$Jaccard_Stability[f], y[f], lty = 2, col = "grey40")
    points(sa$Jaccard_Stability[ok], y[ok], pch = pchs[ok], bg = "white", col = cols[ok], cex = cexs[ok], lwd = 1.5)
    ## labels to the right of each point, nudged apart vertically when points overlap
    ii <- which(ok); yl <- y[ii]; o <- order(yl); gap <- 0.045 * diff(par("usr")[3:4])
    wd <- strwidth(short[ii], cex = 0.72) * 1.05; off <- 0.012 * diff(par("usr")[1:2])
    left <- sa$Jaccard_Stability[ii] + off + wd > par("usr")[2]          # no room on the right: label to the left
    x0 <- ifelse(left, sa$Jaccard_Stability[ii] - off - wd, sa$Jaccard_Stability[ii] + off); x1 <- x0 + wd
    placed <- integer(0)
    for (k in o) {
      for (it in 1:50) { clash <- placed[abs(yl[placed] - yl[k]) < 0.999 * gap & x0[placed] < x1[k] & x1[placed] > x0[k]]
               if (!length(clash)) break; yl[k] <- max(yl[clash]) + gap }
      placed <- c(placed, k)
    }
    segments(sa$Jaccard_Stability[ii], y[ii], ifelse(left, x1, x0), yl, col = ifelse(abs(yl - y[ii]) > 1e-12, "grey75", NA), lwd = 0.7)
    text(x0, yl, short[ii], adj = c(0, 0.5), cex = 0.72, xpd = NA,
         col = ifelse(ours_i[ii], "red3", "grey20"), font = ifelse(ours_i[ii], 2, 1))
    mtext(if (lower_better) "better: right and DOWN" else "better: right and UP", side = 3, line = 0.1, cex = 0.7, adj = 1, col = "grey40")
  }
  panel(sa$Test_R2_OOS_vs_RW, "Test R2_OOS vs no-change (squared error)", "A. Stability vs squared-error accuracy", which(sa$Pareto_A))
  panel(sa$Accuracy_B, acc_B_lab, "B. Stability vs QLIKE", which(sa$Pareto_B), lower_better = TRUE)
  abline(h = 1, col = "grey60")
  par(fig = c(0, 1, 0, 1), oma = c(0, 0, 0, 0), mar = c(0, 0, 0, 0), new = TRUE); plot.new()
  legend("bottom", c("ours", "other selectors", "Pareto frontier", "horizontal bar: 95% CI of stability", "point size ~ number of features"),
         pch = c(19, 21, NA, NA, NA), lty = c(NA, NA, 2, 1, NA), col = c("red3", "steelblue4", "grey40", "grey70", NA),
         horiz = TRUE, bty = "n", cex = 0.8, inset = 0.005)
})
print(fs_comparison[, c("Method", "N_Features", "Max_VIF", "Jaccard_Stability", "Test_MSE", "Test_Spearman", "Test_RGA", "Selection_Time_sec")])
stage_end()

#############################################################################
# 15. Ablation: does each component of the search matter?
#############################################################################
stage_start("15. Ablation study of search components...")
## the reference row is still the FULL search (every component
## on), so each "Without X" row removes one component from it. The two LEAN
## rows are the reported configuration (screen + seeding, penalties, GA,
## GSM, QID; no OBL, no adaptive mutation) with k searched jointly or fixed
## during the search (sequential). Every variant uses seeds 3001..3000+S, so
## rows are compared seed by seed (paired Wilcoxon signed-rank tests).
FULL_ON <- list(use_obl = TRUE, use_gsm = TRUE, use_qid = TRUE, use_adaptive_pm = TRUE, tune_k = TRUE)
full_minus <- function(...) utils::modifyList(FULL_ON, list(...))
LEAN_JOINT_LBL <- "Lean: screen + GA + GSM + QID, joint k"
LEAN_SEQ_LBL   <- "Lean, sequential k"
ablation_variants <- list(
  "Full Multi-Strategy (OBL+GA+GSM+QID+adaptive pm, joint k)" = FULL_ON,
  "Plain joint GA (after Huang & Wang 2006; no OBL/GSM/QID/adaptive pm, no LASSO screen)" = PLAIN_GA_EXTRA,
  "Sequential (k fixed 1.345 during search, tuned afterwards)" = full_minus(tune_k = FALSE),
  "Without OBL" = full_minus(use_obl = FALSE), "Without GSM" = full_minus(use_gsm = FALSE),
  "Without QID" = full_minus(use_qid = FALSE), "Without adaptive mutation" = full_minus(use_adaptive_pm = FALSE),
  "Without LASSO seeding" = full_minus(seed_with_lasso = FALSE),
  "Without LASSO pre-screen (search all features)" = full_minus(screen_top = 0))
ablation_variants[[LEAN_JOINT_LBL]] <- list(use_obl = FALSE, use_gsm = TRUE, use_qid = TRUE, use_adaptive_pm = FALSE, tune_k = TRUE)
ablation_variants[[LEAN_SEQ_LBL]]   <- list(use_obl = FALSE, use_gsm = TRUE, use_qid = TRUE, use_adaptive_pm = FALSE, tune_k = FALSE)
## the full method uses the configured one-SE setting; the ablation flips it
names(ablation_variants)[2] <- paste0("Plain joint GA, budget of ours (no OBL/GSM/QID/adaptive pm, no VIF/corr penalties, ",
                                      if (isTRUE(CFG$plain_ga_prescreen)) "same 12-feature LASSO screen)" else "no LASSO screen)")
if (isTRUE(CFG$one_se_rule)) ablation_variants[["Without one-SE rule"]] <- full_minus(one_se_rule = FALSE) else
  ablation_variants[["With one-SE rule"]] <- full_minus(one_se_rule = TRUE)
ablation_jobs <- expand.grid(Variant = names(ablation_variants), Seed = seq_len(CFG$ablation_seeds), stringsAsFactors = FALSE)
ablation_raw <- bind_rows(par_lapply(seq_len(nrow(ablation_jobs)), function(j) {
  vn <- ablation_jobs$Variant[j]; s <- ablation_jobs$Seed[j]
  r <- run_ms_on(train_d, predictor_cols, list(), seed = 3000 + s, extra = c(ablation_variants[[vn]], list(post_k_tune = FALSE)))
  ## Final k chosen as in the reported procedure (Sec. 3.3): on
  ## the k grid by forward-chaining CV on the training data, for EVERY variant,
  ## so joint and sequential rows differ only through the features they select.
  k_use <- tune_k_on_valid(r$selected_features)
  vm <- eval_huber_on(train_d, valid_d, r$selected_features, k_use, w_train)
  data.frame(Variant = vn, Seed = 3000 + s, Best_Fitness = r$best_fitness, N_Features = length(r$selected_features),
             Huber_k = k_use, Search_k = if (isFALSE(ablation_variants[[vn]]$tune_k)) NA_real_ else r$best_k, Valid_MSE = vm[["MSE"]], Valid_R2_OOS_vs_RW = vm[["R2_OOS_vs_RW"]],
             Valid_Spearman = vm[["Spearman"]], Valid_RGA = vm[["RGA"]], N_Fitness_Evals = r$n_fitness_evals,
             Elapsed_sec = r$elapsed_sec, Jaccard_vs_Reported = jaccard(r$selected_features, selected_features),
             QID_Events = r$qid_events %||% NA, Gens_Adaptive_PM_Active = sum(r$pm_history[seq_len(r$generations_used)] > r$base_pm + 1e-12, na.rm = TRUE),
             Generations_Used = r$generations_used %||% NA,
             Selected_Features = paste(r$selected_features, collapse = "; "))
}))
## Jaccard similarity of the selected sets ACROSS SEEDS within each variant:
## how reproducible each variant is on the same data.
ablation_seed_jaccard <- ablation_raw %>% group_by(Variant) %>%
  summarise(Mean_Pairwise_Jaccard_Across_Seeds = {
    ss <- strsplit(Selected_Features, "; "); v <- c()
    if (length(ss) > 1) for (i in 1:(length(ss) - 1)) for (j in (i + 1):length(ss)) v <- c(v, jaccard(ss[[i]], ss[[j]]))
    if (length(v)) mean(v) else NA_real_ }, .groups = "drop")
ablation_summary <- ablation_raw %>% group_by(Variant) %>%
  summarise(N_Seeds = n(), Mean_Fitness = mean(Best_Fitness), SD_Fitness = sd(Best_Fitness),
            Mean_Valid_MSE = mean(Valid_MSE), SD_Valid_MSE = sd(Valid_MSE), Mean_Valid_RGA = mean(Valid_RGA, na.rm = TRUE),
            Mean_N_Features = mean(N_Features), Mean_Elapsed_sec = mean(Elapsed_sec),
            Mean_Fitness_Evals = mean(N_Fitness_Evals), Mean_QID_Events = mean(QID_Events),
            Mean_Gens_Adaptive_PM_Active = mean(Gens_Adaptive_PM_Active), .groups = "drop")
full_lbl <- names(ablation_variants)[1]
## Paired Wilcoxon signed-rank test: variant vs reference,
## matched by seed. Seeds where both give the same value carry no
## information and are dropped by the test; if all are equal, p = 1.
paired_wsr <- function(v, ref, col) {
  if (v == ref || CFG$ablation_seeds < 3) return(NA_real_)
  a <- ablation_raw[ablation_raw$Variant == v, c("Seed", col)]; b <- ablation_raw[ablation_raw$Variant == ref, c("Seed", col)]
  m <- merge(a, b, by = "Seed"); d <- m[[2]] - m[[3]]
  if (!any(abs(d) > 1e-12)) return(1)
  tryCatch(suppressWarnings(wilcox.test(m[[2]], m[[3]], paired = TRUE, exact = FALSE)$p.value), error = function(e) NA_real_)
}
## fitness includes k, so it is only compared between rows that search k the same way
seq_rows <- names(ablation_variants)[vapply(ablation_variants, function(a) isFALSE(a$tune_k), logical(1))]
ablation_summary$Wilcoxon_SR_p_vs_Full_ValidMSE <- sapply(ablation_summary$Variant, paired_wsr, ref = full_lbl, col = "Valid_MSE")
ablation_summary$Wilcoxon_SR_p_vs_Full_Fitness <- sapply(ablation_summary$Variant, function(v)
  if (v %in% seq_rows) NA_real_ else paired_wsr(v, full_lbl, "Best_Fitness"))
ablation_summary$Wilcoxon_SR_p_vs_LeanJoint_ValidMSE <- sapply(ablation_summary$Variant, paired_wsr, ref = LEAN_JOINT_LBL, col = "Valid_MSE")
write.csv(ablation_raw, file.path(out_dir, "15_ablation_raw.csv"), row.names = FALSE)
ablation_summary <- ablation_summary %>% left_join(ablation_seed_jaccard, by = "Variant")
write.csv(ablation_summary, file.path(out_dir, "15_ablation_summary.csv"), row.names = FALSE)
## Joint vs sequential k in the lean configuration (the decision on k):
## seed-by-seed differences in validation MSE, selected set and k.
lj <- ablation_raw[ablation_raw$Variant == LEAN_JOINT_LBL, ]; ls_ <- ablation_raw[ablation_raw$Variant == LEAN_SEQ_LBL, ]
lk <- merge(lj, ls_, by = "Seed", suffixes = c("_joint", "_seq"))
if (nrow(lk)) {
  dmse <- lk$Valid_MSE_seq - lk$Valid_MSE_joint
  same_set <- mapply(function(a, b) setequal(strsplit(a, "; ")[[1]], strsplit(b, "; ")[[1]]), lk$Selected_Features_joint, lk$Selected_Features_seq)
  lean_k <- data.frame(
    Comparison = "Lean, sequential k  minus  Lean, joint k", N_Seeds = nrow(lk),
    Mean_Valid_MSE_joint = mean(lk$Valid_MSE_joint), Mean_Valid_MSE_seq = mean(lk$Valid_MSE_seq),
    Mean_Diff_Valid_MSE = mean(dmse), Median_Diff_Valid_MSE = median(dmse),
    Seeds_seq_better = sum(dmse < -1e-12), Seeds_joint_better = sum(dmse > 1e-12), Seeds_equal = sum(abs(dmse) <= 1e-12),
    Wilcoxon_SR_p_ValidMSE = paired_wsr(LEAN_SEQ_LBL, LEAN_JOINT_LBL, "Valid_MSE"),
    Share_Seeds_Same_Feature_Set = mean(same_set),
    Share_Seeds_Same_Final_k = mean(abs(lk$Huber_k_joint - lk$Huber_k_seq) < 1e-12),
    Mean_N_Features_joint = mean(lk$N_Features_joint), Mean_N_Features_seq = mean(lk$N_Features_seq),
    Mean_Fitness_Evals_joint = mean(lk$N_Fitness_Evals_joint), Mean_Fitness_Evals_seq = mean(lk$N_Fitness_Evals_seq),
    Mean_Elapsed_sec_joint = mean(lk$Elapsed_sec_joint), Mean_Elapsed_sec_seq = mean(lk$Elapsed_sec_seq),
    Jaccard_Across_Seeds_joint = ablation_seed_jaccard$Mean_Pairwise_Jaccard_Across_Seeds[ablation_seed_jaccard$Variant == LEAN_JOINT_LBL],
    Jaccard_Across_Seeds_seq = ablation_seed_jaccard$Mean_Pairwise_Jaccard_Across_Seeds[ablation_seed_jaccard$Variant == LEAN_SEQ_LBL],
    Note = "Final k chosen for both on the k grid by forward-chaining CV on the training data; Wilcoxon signed-rank paired by seed")
  write.csv(lean_k, file.path(out_dir, "15_ablation_lean_k_comparison.csv"), row.names = FALSE)
}
print(as.data.frame(ablation_summary[, c("Variant", "Mean_Valid_MSE", "SD_Valid_MSE", "Mean_N_Features",
                                         "Mean_Pairwise_Jaccard_Across_Seeds", "Mean_Elapsed_sec",
                                         "Wilcoxon_SR_p_vs_Full_ValidMSE", "Wilcoxon_SR_p_vs_LeanJoint_ValidMSE")]))
stage_end()

#############################################################################
# 16. Robustness to key parameter specifications
#############################################################################
stage_start("16. Robustness analysis...")
## (a) search / selection parameters: one-at-a-time, multi-seed
## All (parameter, value, seed) runs in parallel. The baseline configuration
## is run once per seed and reused for every parameter's baseline value.
robust_jobs <- bind_rows(lapply(names(CFG$robust_grids), function(pn) expand.grid(
  Parameter = pn, Value = CFG$robust_grids[[pn]], Seed = seq_len(CFG$robust_seeds), stringsAsFactors = FALSE)))
## screen_top is a top-level CFG setting handled by run_ms_on (passed in `extra`);
## all other parameters are search settings in CFG$ms (passed in `ms_args`).
robust_base_value <- function(pn) if (pn == "screen_top") CFG$screen_top else CFG$ms[[pn]]
robust_jobs$Is_Baseline <- mapply(function(pn, v) isTRUE(all.equal(v, robust_base_value(pn))), robust_jobs$Parameter, robust_jobs$Value)
robust_jobs$Key <- ifelse(robust_jobs$Is_Baseline, paste0("BASE|", robust_jobs$Seed),
                          paste(robust_jobs$Parameter, robust_jobs$Value, robust_jobs$Seed, sep = "|"))
uniq <- robust_jobs[!duplicated(robust_jobs$Key), ]
robust_runs <- setNames(par_lapply(seq_len(nrow(uniq)), function(j) {
  cfg <- list(); ext <- list()
  if (!uniq$Is_Baseline[j]) {
    if (uniq$Parameter[j] == "screen_top") ext$screen_top <- uniq$Value[j] else cfg[[uniq$Parameter[j]]] <- uniq$Value[j]
  }
  r <- run_ms_on(train_d, predictor_cols, cfg, seed = 9000 + uniq$Seed[j], extra = ext)
  list(r = r, vm = eval_huber_on(train_d, valid_d, r$selected_features, r$best_k, w_train))
}), uniq$Key)
robust_a <- bind_rows(lapply(seq_len(nrow(robust_jobs)), function(j) {
  rr <- robust_runs[[robust_jobs$Key[j]]]; r <- rr$r; vm <- rr$vm
  data.frame(Parameter = robust_jobs$Parameter[j], Value = robust_jobs$Value[j], Is_Baseline = robust_jobs$Is_Baseline[j],
             Seed = 9000 + robust_jobs$Seed[j], N_Features = length(r$selected_features), Huber_k = r$best_k,
             Valid_MSE = vm[["MSE"]], Valid_R2_OOS_vs_RW = vm[["R2_OOS_vs_RW"]], Valid_Spearman = vm[["Spearman"]],
             Valid_RGA = vm[["RGA"]], Jaccard_vs_Reported = jaccard(r$selected_features, selected_features),
             N_Fitness_Evals = r$n_fitness_evals %||% NA_real_, Elapsed_sec = r$elapsed_sec %||% NA_real_,
             Selected_Features = paste(r$selected_features, collapse = "; "))
}))
robust_a_summary <- robust_a %>% group_by(Parameter, Value, Is_Baseline) %>%
  summarise(N = n(), Mean_Valid_MSE = mean(Valid_MSE), SD_Valid_MSE = sd(Valid_MSE), Mean_Valid_RGA = mean(Valid_RGA, na.rm = TRUE),
            Mean_N_Features = mean(N_Features), Mean_k = mean(Huber_k), SD_k = sd(Huber_k),
            Mean_Jaccard_vs_Reported = mean(Jaccard_vs_Reported),
            Mean_Fitness_Evals = mean(N_Fitness_Evals), Mean_Elapsed_sec = mean(Elapsed_sec), .groups = "drop")
robust_a_tests <- bind_rows(lapply(unique(robust_a$Parameter), function(pn) {
  d <- robust_a[robust_a$Parameter == pn, ]
  kw <- tryCatch(kruskal.test(Valid_MSE ~ factor(Value), data = d), error = function(e) NULL)
  data.frame(Parameter = pn, N_Values = length(unique(d$Value)), Seeds_per_Value = CFG$robust_seeds,
             Kruskal_Wallis_chi2 = if (is.null(kw)) NA else unname(kw$statistic),
             df = if (is.null(kw)) NA else unname(kw$parameter), p_value = if (is.null(kw)) NA else kw$p.value,
             Range_of_Mean_Valid_MSE_pct = 100 * diff(range(tapply(d$Valid_MSE, d$Value, mean))) / mean(d$Valid_MSE))
}))
write.csv(robust_a, file.path(out_dir, "16a_robustness_search_parameters_raw.csv"), row.names = FALSE)
write.csv(robust_a_summary, file.path(out_dir, "16a_robustness_search_parameters_summary.csv"), row.names = FALSE)
write.csv(robust_a_tests, file.path(out_dir, "16a_robustness_search_parameters_tests.csv"), row.names = FALSE)

## (b) parameter ESTIMATION: Huber k grid, Tukey bisquare, OLS (selected features fixed)
est_specs <- c(setNames(as.list(CFG$huber_k_grid), paste0("Huber k=", CFG$huber_k_grid)),
               setNames(list(joint_best_k, "bisquare", "ols"),
                        c("Huber k (selected)", "Tukey bisquare (c=4.685)", "OLS")))
robust_b <- bind_rows(lapply(names(est_specs), function(nm) {
  s <- est_specs[[nm]]
  fit <- tryCatch({
    if (identical(s, "ols")) lm(as.formula(paste(RESP, "~", rhs(selected_features))), data = train_d, weights = w_train)
    else if (identical(s, "bisquare")) fit_huber(train_d, RESP, selected_features, psi = MASS::psi.bisquare, weights = w_train)
    else fit_huber(train_d, RESP, selected_features, k = s, weights = w_train)
  }, error = function(e) NULL)
  if (is.null(fit)) return(NULL)
  vm <- forecast_metrics(valid_d[[RESP]], predict(fit, newdata = valid_d), valid_d$RW_pred, off = valid_d$CoinOffset)
  tm <- forecast_metrics(test_d[[RESP]], predict(fit, newdata = test_d), test_d$RW_pred, off = test_d$CoinOffset)
  cf <- coef(fit)
  cbind(data.frame(Estimator = nm, Valid_MSE = vm[["MSE"]], Valid_RGA = vm[["RGA"]], Test_MSE = tm[["MSE"]],
                   Test_R2_OOS_vs_RW = tm[["R2_OOS_vs_RW"]], Test_Spearman = tm[["Spearman"]], Test_RGA = tm[["RGA"]]),
        t(setNames(as.numeric(cf), paste0("coef_", names(cf)))))
}))
write.csv(robust_b, file.path(out_dir, "16b_robustness_estimator_and_k.csv"), row.names = FALSE)

## (c) scaling method: re-scale, re-select (1 run), refit
robust_c <- bind_rows(par_lapply(c("robust", "zscore", "minmax"), function(meth) {
  scm <- make_scaled_splits(panel, predictor_cols, panel$Split == "train", meth)$data
  tr <- scm[scm$Split == "train", ]; va <- scm[scm$Split == "valid", ]; te <- scm[scm$Split == "test", ]
  r <- run_ms_on(tr, predictor_cols, list(), seed = 4242)
  w <- coin_weights(tr$Symbol)
  vm <- eval_huber_on(tr, va, r$selected_features, r$best_k, w); tm <- eval_huber_on(tr, te, r$selected_features, r$best_k, w)
  data.frame(Scaling = meth, N_Features = length(r$selected_features), Huber_k = r$best_k,
             Valid_MSE = vm[["MSE"]], Test_MSE = tm[["MSE"]], Test_R2_OOS_vs_RW = tm[["R2_OOS_vs_RW"]],
             Test_Spearman = tm[["Spearman"]], Test_RGA = tm[["RGA"]],
             Jaccard_vs_Reported = jaccard(r$selected_features, selected_features),
             Selected_Features = paste(r$selected_features, collapse = "; "))
}))
write.csv(robust_c, file.path(out_dir, "16c_robustness_scaling_method.csv"), row.names = FALSE)

## (d) training-window length
robust_d <- bind_rows(lapply(names(CFG$robust_windows), function(wn) {
  L <- CFG$robust_windows[[wn]]
  tr <- if (is.na(L)) train_d else train_d[train_d$Date > CFG$train_end - L, ]
  fit <- tryCatch(fit_huber(tr, RESP, selected_features, k = joint_best_k, weights = coin_weights(tr$Symbol)), error = function(e) NULL)
  if (is.null(fit)) return(NULL)
  tm <- forecast_metrics(test_d[[RESP]], predict(fit, newdata = test_d), test_d$RW_pred, off = test_d$CoinOffset)
  data.frame(Window = wn, Train_From = min(tr$Date), Train_Rows = nrow(tr), Test_MSE = tm[["MSE"]],
             Test_R2_OOS_vs_RW = tm[["R2_OOS_vs_RW"]], Test_Spearman = tm[["Spearman"]], Test_RGA = tm[["RGA"]])
}))
write.csv(robust_d, file.path(out_dir, "16d_robustness_training_window.csv"), row.names = FALSE)
stage_end()

#############################################################################
# 17. Walk-forward evaluation: all 8 coins, several test periods
#############################################################################
stage_start("17. Expanding-window walk-forward evaluation...")
wf_models <- c("RandomWalk", "HistoricalMean", "AR1", "HAR", "OLS", "Huber",
               "ExtraTrees", "GBM", "RandomForest",
               if (!is.null(MODEL_REGISTRY$XGBoost)) "XGBoost", if (CFG$wf_include_svm) "SVM")
wf_preds <- list(); wf_preds_valid <- list(); wf_info <- list()
for (wi in seq_along(CFG$wf_test_starts)) {
  ts <- CFG$wf_test_starts[wi]
  te_end <- min(seq(ts, by = paste(CFG$wf_test_months, "months"), length.out = 2)[2] - 1, CFG$test_end)
  va_start <- seq(ts, by = paste(-CFG$wf_valid_months, "months"), length.out = 2)[2]
  sp <- assign_split(panel$Date, va_start - 1, ts - 1, te_end)
  if (!any(sp == "test", na.rm = TRUE)) next
  scw <- make_scaled_splits(panel, predictor_cols, sp == "train" & !is.na(sp), CFG$scaling)$data
  scw$Split <- sp
  tr <- scw[scw$Split %in% "train", ]; va <- scw[scw$Split %in% "valid", ]; te <- scw[scw$Split %in% "test", ]
  message("  Window ", wi, ": train to ", va_start - 1, " (", nrow(tr), " rows), valid ", va_start, "..", ts - 1, ", test ", ts, "..", te_end)
  msw <- run_ms_multiple(tr, va, predictor_cols, n_runs = CFG$wf_n_runs, ms_args = CFG$wf_ms, base_seed = 100 * wi)
  fw <- msw$best_run$selected_features
  hp_w <- list(Huber = list(k = msw$best_run$best_k))     # ML models: DEFAULT hyperparameters (no tuning on overlapping data)
  fw_ml <- ml_feature_set(fw)   # all candidate predictors when the window's selection is empty
  cw <- compare_models(tr, list(valid = va, test = te), fw, hp_w, models = wf_models, stacking = FALSE, x_ml = fw_ml)
  pdw <- cw$preds$test; pdw$Window <- wi
  wf_preds[[wi]] <- pdw
  pvw <- cw$preds$valid; pvw$Window <- wi; wf_preds_valid[[wi]] <- pvw
  wf_info[[wi]] <- data.frame(Window = wi, Train_End = va_start - 1, Valid = paste(va_start, ts - 1, sep = " to "),
                              Test = paste(ts, te_end, sep = " to "), Train_Rows = nrow(tr), Test_Rows = nrow(te),
                              Huber_k = msw$best_run$best_k, N_Features = length(fw), Selected_Features = paste(fw, collapse = "; "),
                              N_ML_Features = length(fw_ml),
                              Selection_sec = sum(msw$summary_table$Elapsed_sec))
}
wf_info <- bind_rows(wf_info)
wf_all <- bind_rows(wf_preds)
wf_by_window <- bind_rows(lapply(split(wf_all, wf_all$Window), function(d) metrics_table(d)$pooled %>% mutate(Window = d$Window[1])))
wf_overall <- metrics_table(wf_all, boot_B = CFG$metric_boot_B)
wf_dm_rw <- dm_all(wf_all[, c("Date", "Symbol", RESP, "Close", "Close_next", "Sigma_raw", "RW_pred", intersect(wf_models, names(wf_all)))], "RandomWalk")
wf_dm_huber <- dm_all(wf_all[, c("Date", "Symbol", RESP, "Close", "Close_next", "Sigma_raw", "RW_pred", intersect(wf_models, names(wf_all)))], "Huber")
write.csv(wf_info, file.path(out_dir, "17_walkforward_windows.csv"), row.names = FALSE)
write.csv(wf_by_window, file.path(out_dir, "17_walkforward_metrics_by_window.csv"), row.names = FALSE)
write.csv(wf_overall$pooled, file.path(out_dir, "17_walkforward_metrics_overall_pooled.csv"), row.names = FALSE)
write.csv(wf_overall$by_coin, file.path(out_dir, "17_walkforward_metrics_overall_by_coin.csv"), row.names = FALSE)
write.csv(wf_dm_rw, file.path(out_dir, "17_walkforward_DM_vs_RandomWalk.csv"), row.names = FALSE)
write.csv(wf_dm_huber, file.path(out_dir, "17_walkforward_DM_vs_Huber.csv"), row.names = FALSE)
## Walk-forward QLIKE: each window's variance forecasts use that
## window's own validation errors for the smearing factor; losses are then
## stacked over all windows and tested as one long sample (more test days,
## so more power than the single test period of Sec. 11).
wf_qlike <- NULL
{  # walk-forward QLIKE
  wf_qlike <- bind_rows(lapply(seq_along(wf_preds), function(wi) {
    if (is.null(wf_preds[[wi]])) return(NULL)
    pt <- wf_preds[[wi]][, setdiff(names(wf_preds[[wi]]), "Window")]
    pv <- wf_preds_valid[[wi]][, setdiff(names(wf_preds_valid[[wi]]), "Window")]
    vl <- vol_loss_frame(pv, pt); vl$qlike$Window <- wi; vl$qlike
  }))
  wf_qms <- setdiff(names(wf_qlike), c("Date", "Symbol", "Window"))
  wf_qlike_summary <- bind_rows(lapply(c("Pooled", CFG$coins), function(s) {
    ix <- if (s == "Pooled") TRUE else wf_qlike$Symbol == s
    data.frame(Model = wf_qms, Symbol = s, QLIKE = sapply(wf_qms, function(m) mean(wf_qlike[[m]][ix], na.rm = TRUE)))
  })) %>% group_by(Symbol) %>%
    mutate(QLIKE_Ratio_vs_RW = QLIKE / QLIKE[Model == "RandomWalk"],
           QLIKE_Ratio_vs_HAR = if ("HAR" %in% Model) QLIKE / QLIKE[Model == "HAR"] else NA_real_) %>% ungroup()
  write.csv(wf_qlike_summary, file.path(out_dir, "17_walkforward_QLIKE.csv"), row.names = FALSE)
  wf_dm_qlike <- bind_rows(lapply(intersect(c("HAR", "Huber", "RandomWalk"), wf_qms), function(base)
    bind_rows(lapply(setdiff(wf_qms, base), function(m) dm_loss_panel(wf_qlike, base, m, "QLIKE"))))) %>%
    group_by(Model_1, Symbol) %>% mutate(p_two_sided_BH = p.adjust(p_two_sided, "BH")) %>% ungroup() %>%
    mutate(Test = "Diebold-Mariano on QLIKE over all walk-forward test days; Conclusion_5pct uses BH-adjusted p",
           Conclusion_5pct = ifelse(is.na(p_two_sided_BH), "n/a", ifelse(p_two_sided_BH < 0.05,
                                    ifelse(Mean_Loss_Diff < 0, "Model_1 significantly more accurate", "Model_2 significantly more accurate"),
                                    "no significant difference")))
  write.csv(wf_dm_qlike, file.path(out_dir, "17_walkforward_DM_QLIKE.csv"), row.names = FALSE)
}
wf_mcs <- bind_rows(mcs_panel(sq_loss_frame(wf_all[, setdiff(names(wf_all), "Window")]), "Squared_error"),
                    if (!is.null(wf_qlike)) mcs_panel(wf_qlike[, setdiff(names(wf_qlike), "Window")], "QLIKE"))
write.csv(wf_mcs, file.path(out_dir, "17_walkforward_model_confidence_set.csv"), row.names = FALSE)
print(as.data.frame(wf_mcs %>% filter(grepl("^Pooled", Symbol)) %>% dplyr::select(Loss, Model, Mean_Loss, MCS_p, starts_with("In_MCS"))),
      row.names = FALSE)
if ("HAR" %in% names(wf_all))
  write.csv(dm_all(wf_all[, c("Date", "Symbol", RESP, "Close", "Close_next", "Sigma_raw", "RW_pred", intersect(wf_models, names(wf_all)))], "HAR"),
            file.path(out_dir, "17_walkforward_DM_vs_HAR.csv"), row.names = FALSE)
save_plot("17_walkforward_mse_ratio", 10, 6, function() {
  rw <- wf_by_window %>% filter(Model == "RandomWalk") %>% select(Window, MSE_RW = MSE)
  d <- wf_by_window %>% left_join(rw, by = "Window") %>% mutate(Ratio = MSE / MSE_RW) %>% filter(Model != "RandomWalk")
  mods <- unique(d$Model); cols <- grDevices::hcl.colors(length(mods), "Dark 3")
  par(las = 1, mar = c(5, 5, 2, 10), xpd = FALSE)
  plot(NA, xlim = range(d$Window), ylim = range(c(d$Ratio, 1), na.rm = TRUE), xlab = "Walk-forward window", ylab = "MSE / MSE(random walk)")
  abline(h = 1, lty = 2)
  for (i in seq_along(mods)) { di <- d[d$Model == mods[i], ]; lines(di$Window, di$Ratio, col = cols[i], lwd = 2, type = "b", pch = 19) }
  par(xpd = TRUE); legend("topright", inset = c(-0.28, 0), mods, col = cols, lwd = 2, bty = "n", cex = 0.85)
})
stage_end()

#############################################################################
# 18. Explainability: concentration + robustness (Calzarossa et al., 2025)
#############################################################################
stage_start("18. Explainability assessment (Lorenz Zonoid concentration, bootstrap robustness)...")
# Lorenz Zonoid of a non-negative vector (= Gini in one dimension), Calzarossa
# et al. Eq. (1): LZ = (2/n) * sum_i [ i/n - (1/(n*mean)) * sum_{j<=i} y_(j) ].
lorenz_zonoid <- function(x) {
  # all-zero importance (no feature improves on permutation) -> explanation undefined
  x <- pmax(x, 0); n <- length(x); if (n == 0 || sum(x) == 0) return(NA_real_)
  ys <- sort(x); (2 / n) * sum(seq_len(n) / n - cumsum(ys) / sum(ys))
}
stopifnot(abs(lorenz_zonoid(c(12, 27, 48, 3, 34, 11, 0, 46, 75, 28)) - 0.432) < 0.002)   # paper's worked example

permutation_importance <- function(pred_fun, nd, feats, y) {
  base <- mean((y - pred_fun(nd))^2)
  sapply(feats, function(f) { z <- nd; z[[f]] <- sample(z[[f]]); mean((y - pred_fun(z))^2) - base })
}
## Explainability on FIXED selections. Each feature-selection
## method's set and k are taken from its full-training selection in Sec. 14;
## every bootstrap resample only REFITS the Huber model and recomputes the
## permutation importance. The bootstrap therefore measures the robustness of
## the explanation given the selection, identically for all methods. How
## stable the selection itself is, is measured separately (Jaccard, Sec. 14).
## force() is essential: the pipelines are created in a loop, and
## without it R's lazy evaluation would bind every pipeline to the LAST
## method's feature set (all benchmarks then silently used forward AIC's set).
fixed_huber_pipeline <- function(feats, k) { force(feats); force(k); function(tr, va) {
  fit <- fit_huber(tr, RESP, feats, k = k, weights = coin_weights(tr$Symbol))   # empty -> intercept-only
  list(features = fit$active_predictors, pred = function(nd) predict(fit, newdata = nd))
} }
fs_set <- function(method) {
  r <- fs_results[[method]]
  if (is.null(r)) return(NULL)
  list(feats = if (nzchar(r$Features)) strsplit(r$Features, "; ")[[1]] else character(0), k = r$Huber_k)
}
ml_pipeline <- function(name) { force(name); function(tr, va) {
  m <- MODEL_REGISTRY[[name]]$fit(tr, predictor_cols, list())
  list(features = predictor_cols, pred = function(nd) MODEL_REGISTRY[[name]]$predict(m, nd))
} }
explain_pipelines <- list(
  "Multi-Strategy + Huber (ours)" = fixed_huber_pipeline(selected_features, joint_best_k),
  "Random Forest (all features)" = ml_pipeline("RandomForest"),
  "ExtraTrees (all features)" = ml_pipeline("ExtraTrees"),
  "GBM (all features)" = ml_pipeline("GBM"))
for (m in c("LASSO (blocked CV)", "Adaptive LASSO", "SCAD", "Forward stepwise (AIC)")) {
  fs <- fs_set(m)
  if (!is.null(fs)) explain_pipelines[[paste0(sub(" \\(blocked CV\\)", "", sub("Forward stepwise \\(AIC\\)", "Forward AIC", m)), " + Huber")]] <-
    fixed_huber_pipeline(fs$feats, fs$k)
}
if (!is.null(MODEL_REGISTRY$XGBoost)) explain_pipelines[["XGBoost (all features)"]] <- ml_pipeline("XGBoost")
if (CFG$explain_include_svm) explain_pipelines[["SVM (all features)"]] <- ml_pipeline("SVM")
## Pipelines whose feature set is fixed before the bootstrap: a
## selected feature is present in every resample by construction, so a
## selection-frequency test is meaningless for them and only the importance
## test is reported.
fixed_set_methods <- grep("\\+ Huber", names(explain_pipelines), value = TRUE)

K_pool <- length(predictor_cols)
set.seed(CFG$seed + 18)
va_rows <- if (nrow(valid_d) > CFG$explain_valid_rows) sort(sample(nrow(valid_d), CFG$explain_valid_rows)) else seq_len(nrow(valid_d))
va_sub <- valid_d[va_rows, ]
## Resamples run in parallel. Each task seeds itself, so the
## results are identical whatever the number of cores.
explain_one <- function(m) {
  set.seed(CFG$seed + 1000 + m)
  tr_m <- train_d[rows_for_dates(train_d$Date, block_bootstrap_dates(train_d$Date)), ]
  explain_long <- list(); explain_conc <- list()
  for (pn in names(explain_pipelines)) {
    t0 <- proc.time()[["elapsed"]]
    pl <- tryCatch(explain_pipelines[[pn]](tr_m, va_sub), error = function(e) { message("    ", pn, " failed: ", conditionMessage(e)); NULL })
    if (is.null(pl)) next
    imp <- setNames(rep(0, K_pool), predictor_cols)
    if (length(pl$features)) imp[pl$features] <- pmax(unlist(permutation_importance(pl$pred, va_sub, pl$features, va_sub[[RESP]])), 0)
    share <- if (sum(imp) > 0) imp / sum(imp) else imp
    acc <- forecast_metrics(va_sub[[RESP]], pl$pred(va_sub), va_sub$RW_pred, off = va_sub$CoinOffset)
    explain_long[[length(explain_long) + 1]] <- data.frame(Method = pn, Resample = m, Feature = predictor_cols, Share = as.numeric(share))
    explain_conc[[length(explain_conc) + 1]] <- data.frame(Method = pn, Resample = m, Lorenz_Zonoid = lorenz_zonoid(share),
                                                           N_Nonzero = sum(share > 0), N_Model_Features = length(pl$features),
                                                           Model_Features = if (length(pl$features) < length(predictor_cols)) paste(pl$features, collapse = "; ") else "all",
                                                           Valid_MSE = acc[["MSE"]],
                                                           Valid_R2_OOS_vs_RW = acc[["R2_OOS_vs_RW"]], Valid_Spearman = acc[["Spearman"]],
                                                           Valid_RGA = acc[["RGA"]], Elapsed_sec = proc.time()[["elapsed"]] - t0)
  }
  list(long = bind_rows(explain_long), conc = bind_rows(explain_conc))
}
t_explain <- elapsed_of(par_lapply(seq_len(CFG$explain_M), explain_one))
message("  ", CFG$explain_M, " explainability resamples done in ", round(t_explain$sec / 60, 1), " min (", N_CORES, " workers)")
explain_long <- bind_rows(lapply(t_explain$value, `[[`, "long")); explain_conc <- bind_rows(lapply(t_explain$value, `[[`, "conc"))
uniform_baseline <- 1 / K_pool

## Feature-level significance: ONE test for every pipeline, the
## importance test of Calzarossa et al. -- a feature is robustly important if
## the 5th percentile of its importance share over the M resamples exceeds
## the uniform share 1/K. The earlier binomial selection test was dropped: it
## is meaningless for fixed feature sets, and for all-feature models it was
## applied only when a model gave non-zero importance to fewer than K/2
## features, which split comparable tree models arbitrarily. Sel_Count and
## Sel_Freq (how often a feature has positive importance) are kept as
## descriptive columns only.
explain_feature_summary <- explain_long %>% group_by(Method, Feature) %>%
  summarise(M = n(), Q1 = quantile(Share, 0.25), Median = median(Share), Q3 = quantile(Share, 0.75),
            LB_5pct = quantile(Share, 0.05), UB_97.5pct = quantile(Share, 0.975), Mean = mean(Share),
            Sel_Count = sum(Share > 0), Sel_Freq = mean(Share > 0), .groups = "drop") %>%
  mutate(Uniform_Baseline = uniform_baseline, Fixed_Selection = Method %in% fixed_set_methods,
         Significant = LB_5pct > uniform_baseline) %>%
  arrange(Method, desc(Mean))
explain_method_summary <- explain_conc %>% group_by(Method) %>%
  summarise(M = n(), Model_Features = first(Model_Features), N_Model_Features = first(N_Model_Features),
            N_Undefined_LZ = sum(is.na(Lorenz_Zonoid)), N_Defined_LZ = sum(!is.na(Lorenz_Zonoid)),
            LZ_Median = median(Lorenz_Zonoid, na.rm = TRUE), LZ_Q1 = quantile(Lorenz_Zonoid, 0.25, na.rm = TRUE),
            LZ_Q3 = quantile(Lorenz_Zonoid, 0.75, na.rm = TRUE),
            LZ_LB_5pct = quantile(Lorenz_Zonoid, 0.05, na.rm = TRUE), Mean_N_Nonzero = mean(N_Nonzero),
            Mean_Valid_MSE = mean(Valid_MSE), Mean_Valid_R2_OOS_vs_RW = mean(Valid_R2_OOS_vs_RW),
            Mean_Valid_RGA = mean(Valid_RGA, na.rm = TRUE), Mean_Elapsed_sec = mean(Elapsed_sec),
            LZ_Median_CI_Lower = { z <- Lorenz_Zonoid[is.finite(Lorenz_Zonoid)]; if (length(z) > 2) quantile(replicate(1000, median(sample(z, replace = TRUE))), 0.025) else NA_real_ },
            LZ_Median_CI_Upper = { z <- Lorenz_Zonoid[is.finite(Lorenz_Zonoid)]; if (length(z) > 2) quantile(replicate(1000, median(sample(z, replace = TRUE))), 0.975) else NA_real_ },
            .groups = "drop") %>%
  left_join(explain_feature_summary %>% group_by(Method) %>%
              summarise(N_Significant_Features = sum(Significant),
                        Significant_Features = paste(Feature[Significant], collapse = "; "), .groups = "drop"), by = "Method") %>%
  mutate(Accuracy_Filter_Beats_RW = Mean_Valid_R2_OOS_vs_RW > 0,
         ## The Lorenz Zonoid is undefined when no feature has positive
         ## importance (all shares zero), and with ONE feature it can only take
         ## the value 1 - 1/K, so it says nothing about that feature's value.
         LZ_Note = case_when(N_Model_Features == 0 ~ "no features selected: LZ undefined",
                             N_Model_Features == 1 ~ paste0("one feature: LZ fixed at 1 - 1/K = ", round(1 - 1 / K_pool, 4), " whenever defined"),
                             N_Undefined_LZ > 0 ~ paste0("LZ undefined in ", N_Undefined_LZ, " of ", M, " resamples (all importances zero)"),
                             TRUE ~ "")) %>%
  arrange(desc(LZ_Median))
write.csv(explain_long, file.path(out_dir, "18_explainability_importance_shares_long.csv"), row.names = FALSE)
write.csv(explain_conc, file.path(out_dir, "18_explainability_concentration_by_resample.csv"), row.names = FALSE)
write.csv(explain_feature_summary, file.path(out_dir, "18_explainability_feature_robustness.csv"), row.names = FALSE)
write.csv(explain_method_summary, file.path(out_dir, "18_explainability_method_summary.csv"), row.names = FALSE)
save_plot("18_explainability_concentration_boxplot", 12, 6.5, function() {
  ems <- explain_method_summary
  ord <- rev(ems$Method)
  lab <- setNames(paste0(ems$Method, "  [defined ", ems$N_Defined_LZ, "/", ems$M, "]"), ems$Method)[ord]
  par(las = 1, mar = c(5, 22, 2, 2))
  cc <- explain_conc[!is.na(explain_conc$Lorenz_Zonoid), ]
  boxplot(Lorenz_Zonoid ~ factor(Method, levels = ord), data = cc, horizontal = TRUE, names = lab,
          xlab = "Lorenz Zonoid (Gini) of importance shares -- higher = more concentrated / parsimonious",
          ylab = "", col = "grey85", ylim = c(0, 1), drop = FALSE)
  for (i in seq_along(ord)) {
    r <- ems[ems$Method == ord[i], ]
    if (r$N_Defined_LZ == 0) text(0.5, i, if (r$N_Model_Features == 0) "undefined: no features selected (intercept-only)"
                                          else "undefined: no feature with positive importance", cex = 0.8, col = "grey30")
    else if (r$N_Model_Features == 1) text(0.02, i, paste0("one feature: LZ = 1 - 1/K by construction"), adj = 0, cex = 0.75, col = "red3")
  }
})
save_plot("18_explainability_feature_boxplots", 12, 4 + 2.2 * ceiling(length(explain_pipelines) / 2), function() {
  par(mfrow = c(ceiling(length(explain_pipelines) / 2), 2), las = 1, mar = c(4, 9, 2, 1))
  for (pn in names(explain_pipelines)) {
    d <- explain_long[explain_long$Method == pn, ]; if (!nrow(d)) next
    ## only features the pipeline actually uses and that have positive
    ## importance in at least one resample (no zero-importance filler rows)
    top <- explain_feature_summary %>% filter(Method == pn, Sel_Count > 0) %>% arrange(desc(Mean)) %>% head(8) %>% pull(Feature)
    lz_pn <- explain_conc$Lorenz_Zonoid[explain_conc$Method == pn]
    ttl <- paste0(pn, "  [LZ defined ", sum(!is.na(lz_pn)), "/", length(lz_pn), "]")
    if (!length(top)) {
      plot.new(); title(main = ttl, cex.main = 0.95)
      nf <- explain_method_summary$N_Model_Features[explain_method_summary$Method == pn]
      text(0.5, 0.55, if (length(nf) && nf == 0) "No features selected\n(intercept-only model)" else "No feature has positive importance\nin any resample", cex = 1.1)
      next
    }
    d <- d[d$Feature %in% top, ]
    sig <- explain_feature_summary %>% filter(Method == pn, Feature %in% top) %>% { setNames(.$Significant, .$Feature) }
    boxplot(split(d$Share, factor(d$Feature, levels = rev(top))), horizontal = TRUE, names = rev(top), show.names = TRUE, main = ttl,
            xlab = "Importance share (blue: 5th percentile > 1/K)", ylab = "",
            col = ifelse(sig[rev(top)], "steelblue", "grey85"), cex.main = 0.95)
    abline(v = uniform_baseline, col = "red3", lty = 2)
  }
})
stage_end()

#############################################################################
# 19. Universal (pooled) vs coin-specific selection, all 8 coins
#############################################################################
stage_start("19. Universal vs coin-specific models...")
univ_preds <- cmp_main$preds$test
## Coin-specific Huber models: per coin, ONLY features with
## selection frequency >= coin_stability_pi across coin_n_runs half-sample runs
## are kept (capped at coin_max_features). If none passes, the coin model is
## intercept-only: the honest answer that nothing is stably predictive for that
## coin. (coin_min_features > 0 restores the earlier frequency top-up.)
## k is then tuned for that coin's set by forward-chaining CV.
coin_res <- lapply(CFG$coins, function(cn) {
  tr <- train_d[train_d$Symbol == cn, ]; va <- valid_d[valid_d$Symbol == cn, ]; te <- test_d[test_d$Symbol == cn, ]
  msc <- coin_selection(cn)                              # same per-coin selection as Sec. 11b (cached)
  st <- msc$best_run
  fc <- tryCatch(fit_huber(tr, RESP, st$selected_features, k = st$best_k), error = function(e) NULL)
  ps <- if (is.null(fc)) rep(NA, nrow(te)) else predict(fc, newdata = te)
  pu <- univ_preds$Huber[match(paste(te$Date, te$Symbol), paste(univ_preds$Date, univ_preds$Symbol))] - te$CoinOffset   # same scale as te
  mu <- forecast_metrics(te[[RESP]], pu, te$RW_pred); msp <- forecast_metrics(te[[RESP]], ps, te$RW_pred)
  vm <- if (is.null(fc)) rep(NA, 8) else forecast_metrics(va[[RESP]], predict(fc, newdata = va), va$RW_pred)
  dm <- dm_test(te[[RESP]] - pu, te[[RESP]] - ps, loss = "squared")
  used <- if (is.null(fc)) st$selected_features else fc$active_predictors
  row <- data.frame(Symbol = cn, MSE_Universal = mu[["MSE"]], MSE_CoinSpecific = msp[["MSE"]],
             R2OOS_Universal = mu[["R2_OOS_vs_RW"]], R2OOS_CoinSpecific = msp[["R2_OOS_vs_RW"]],
             Spearman_Universal = mu[["Spearman"]], Spearman_CoinSpecific = msp[["Spearman"]],
             RGA_Universal = mu[["RGA"]], RGA_CoinSpecific = msp[["RGA"]],
             Valid_MSE_CoinSpecific = vm[["MSE"]], Valid_R2OOS_CoinSpecific = vm[["R2_OOS_vs_RW"]],
             DM_stat_Universal_vs_Specific = dm$DM_HLN, DM_df = dm$df, DM_p = dm$p_two_sided,
             N_CoinSpecific_Features = length(used),
             Model_Type = if (!length(used)) "intercept-only (no stable feature)" else "stable features",
             N_Stable_Features = length(intersect(st$stable_features, used)),
             N_TopUp_Features = length(intersect(st$topped_up_features, used)),
             CoinSpecific_Features = paste(used, collapse = "; "),
             Stable_Features = paste(intersect(st$stable_features, used), collapse = "; "),
             TopUp_Features = paste(intersect(st$topped_up_features, used), collapse = "; "),
             Mean_Features_per_Run = st$q_bar, CoinSpecific_k = st$best_k)
  freq_df <- data.frame(Symbol = cn, Feature = names(st$freq), Selection_Frequency = as.numeric(st$freq),
                        In_Model = names(st$freq) %in% used,
                        Basis = ifelse(names(st$freq) %in% st$stable_features, "stable (>= pi)",
                                       ifelse(names(st$freq) %in% st$topped_up_features, "top-up by frequency", "")))
  freq_df <- freq_df[freq_df$Selection_Frequency > 0, ]
  coef_df <- if (is.null(fc)) NULL else {
    cs <- summary(fc)$coefficients
    data.frame(Symbol = cn, Term = rownames(cs), Estimate = cs[, 1], Std_Error = cs[, 2], t_value = cs[, 3],
               Huber_k = st$best_k, Selection_Frequency = as.numeric(st$freq[rownames(cs)]), row.names = NULL)
  }
  list(row = row, freq = freq_df, coef = coef_df)
})
uvs <- bind_rows(lapply(coin_res, `[[`, "row"))
write.csv(bind_rows(lapply(coin_res, `[[`, "freq")) %>% arrange(Symbol, desc(Selection_Frequency)),
          file.path(out_dir, "19_coin_specific_selection_frequency.csv"), row.names = FALSE)
write.csv(bind_rows(lapply(coin_res, `[[`, "coef")), file.path(out_dir, "19_coin_specific_coefficients.csv"), row.names = FALSE)
print(uvs[, c("Symbol", "N_CoinSpecific_Features", "N_Stable_Features", "N_TopUp_Features", "CoinSpecific_Features", "CoinSpecific_k")])
uvs_test <- data.frame(
  N_Coins = nrow(uvs),
  Mean_MSE_Ratio_Universal_over_Specific = mean(uvs$MSE_Universal / uvs$MSE_CoinSpecific, na.rm = TRUE),
  Wilcoxon_signed_rank_V = tryCatch(unname(wilcox.test(uvs$MSE_Universal, uvs$MSE_CoinSpecific, paired = TRUE, exact = FALSE)$statistic), error = function(e) NA),
  Wilcoxon_p = tryCatch(wilcox.test(uvs$MSE_Universal, uvs$MSE_CoinSpecific, paired = TRUE, exact = FALSE)$p.value, error = function(e) NA),
  Paired_t = tryCatch(unname(t.test(uvs$MSE_Universal, uvs$MSE_CoinSpecific, paired = TRUE)$statistic), error = function(e) NA),
  Paired_t_df = nrow(uvs) - 1,
  Paired_t_p = tryCatch(t.test(uvs$MSE_Universal, uvs$MSE_CoinSpecific, paired = TRUE)$p.value, error = function(e) NA),
  Note = "Across-coin tests treat each coin's test-period MSE as one paired observation (n = number of coins); per-coin DM tests are in the coin table.")
write.csv(uvs, file.path(out_dir, "19_universal_vs_coin_specific.csv"), row.names = FALSE)
write.csv(uvs_test, file.path(out_dir, "19_universal_vs_coin_specific_test.csv"), row.names = FALSE)
stage_end()

#############################################################################
# Portfolio helpers for 19b
#############################################################################
## Simulate a self-financing portfolio from TARGET weights (fractions of
## capital per coin, rows = dates, cols = coins; R = next-day simple returns,
## 0 where unavailable). Holdings drift with returns between trades.
##  "Daily" : trade to the target every day.
##  "Band"  : trade a coin only if |target - drifted weight| > band (no-trade band).
##  "Weekly": trade to the target every hold days; drift in between.
## Turnover = sum |traded weight|; net return = gross - cost x turnover.
pf_simulate <- function(target, R, construction = "Daily", band = 0, hold = 5) {
  n <- nrow(target); a <- matrix(0, n, ncol(target)); gross <- numeric(n); turn <- numeric(n)
  prev <- rep(0, ncol(target))
  for (t in seq_len(n)) {
    tg <- target[t, ]
    a[t, ] <- switch(construction,
      Daily = tg,
      Band = ifelse(abs(tg - prev) > band, tg, prev),
      Weekly = if ((t - 1) %% hold == 0) tg else prev,
      stop("unknown construction"))
    turn[t] <- sum(abs(a[t, ] - prev))
    gross[t] <- sum(a[t, ] * R[t, ])
    prev <- a[t, ] * (1 + R[t, ]) / (1 + gross[t])          # drifted weights at the next close
  }
  list(gross = gross, turnover = turn, leverage = rowSums(abs(a)), net_exposure = rowSums(a), weights = a)
}
## Probabilistic and deflated Sharpe ratio (Bailey & Lopez de Prado, 2012, 2014).
## r: daily returns of the strategy; sr_trials: NON-annualised Sharpe ratios of
## all N strategy variants tried (models x constructions); the expected maximum
## Sharpe ratio under the null of no skill, SR0, rises with N and with the
## dispersion of the trial Sharpe ratios. DSR = P(true SR > SR0), adjusted for
## sample length, skewness and kurtosis of r. PSR uses SR0 = 0.
sharpe_deflated <- function(r, sr_trials) {
  r <- r[is.finite(r)]; Tn <- length(r); sr <- mean(r) / sd(r)
  g3 <- mean((r - mean(r))^3) / sd(r)^3; g4 <- mean((r - mean(r))^4) / sd(r)^4
  N <- sum(is.finite(sr_trials)); v <- var(sr_trials, na.rm = TRUE); em <- 0.5772156649
  sr0 <- if (N > 1 && is.finite(v)) sqrt(v) * ((1 - em) * qnorm(1 - 1 / N) + em * qnorm(1 - 1 / (N * exp(1)))) else 0
  den <- sqrt(max(1 - g3 * sr + (g4 - 1) / 4 * sr^2, 1e-12))
  c(SR_daily = sr, Skew = g3, Kurtosis = g4, N_Trials = N, SR0_daily = sr0,
    PSR = pnorm(sr * sqrt(Tn - 1) / den), DSR = pnorm((sr - sr0) * sqrt(Tn - 1) / den))
}
## Net Sharpe ratio against the one-way cost level, one panel per construction
##. 'tab' has columns <id_col>, Construction, Cost_bps, Sharpe.
plot_cost_curve <- function(file, tab, id_col, sty, main) {
  cons <- intersect(CFG$pf_constructions, unique(tab$Construction))
  save_plot(file, 4.3 * length(cons) + 1, 5, function() {
    par(mfrow = c(1, length(cons)), las = 1, mar = c(4.5, 4.5, 3, 1), oma = c(0, 0, 1.5, 0))
    yr <- range(tab$Sharpe[tab[[id_col]] %in% sty$key], na.rm = TRUE, finite = TRUE)
    for (cn in cons) {
      plot(NA, xlim = range(CFG$vm_cost_bps), ylim = yr, xlab = "One-way cost (bp per unit turnover)", ylab = "Net Sharpe ratio (annualised)",
           main = cn); abline(h = 0, col = "grey70"); grid(col = "grey92")
      for (i in seq_len(nrow(sty))) {
        d <- tab[tab[[id_col]] == sty$key[i] & (tab$Construction == cn | (sty$key[i] == "BuyHold" & tab$Construction == "Daily")), ]
        d <- d[order(d$Cost_bps), ]; if (!nrow(d)) next
        lines(d$Cost_bps, d$Sharpe, col = adjustcolor(sty$col[i], sty$alpha[i]), lty = sty$lty[i], lwd = sty$lwd[i], type = "o", pch = 16, cex = 0.6)
      }
      if (cn == cons[1]) legend("bottomleft", sty$label, col = mapply(adjustcolor, sty$col, alpha.f = sty$alpha), lty = sty$lty,
                                lwd = pmax(sty$lwd, 1.5), bty = "n", cex = 0.75, seg.len = 3)
    }
    mtext(main, outer = TRUE, cex = 1, font = 2)
  })
}
hac_mean_test <- function(x, h = FC_H) {
  x <- x[is.finite(x)]; if (length(x) < 20 || sd(x) == 0) return(c(Mean = mean(x), SE = NA, t = NA, p = NA))
  fit <- lm(x ~ 1); lag <- max(h - 1, floor(4 * (length(x) / 100)^(2 / 9)))
  se <- sqrt(sandwich::NeweyWest(fit, lag = lag, prewhite = FALSE)[1, 1])
  c(Mean = mean(x), SE = se, t = mean(x) / se, p = 2 * pt(-abs(mean(x) / se), df = length(x) - 1))
}

#############################################################################
# 19b. Economic value of volatility forecasts: volatility-managed portfolios
#      (volatility target only)
#############################################################################
## Each coin is held with weight w_t = min(L, sigma_bar_t / sigma_hat_t), where
## sigma_hat_t is the forecast of next-day volatility made at the close of t
## and sigma_bar_t is the coin's usual level of the same measure (root mean
## square): by default over the trailing CFG$vm_target_days days up to t, so w = 1 when 
## volatility is at its recent normal level, the
## average exposure stays near 1 (as in Moreira & Muir, 2017) and no future
## information is used. The portfolio holds the 8 coins with equal
## budgets (1/8 each), the rest in cash at 0%, and is rebalanced daily. Its
## return on day t+1 is sum_i w_it/8 * (Close_{t+1}/Close_t - 1).
## Volatility forecasts compared: the pipeline's models (ours = Huber), HAR,
## the no-change forecast, and a naive trailing 20-day return SD. Log
## Parkinson forecasts are converted with Duan's smearing factor estimated on
## each model's VALIDATION errors. Buy-and-hold (w = 1) is the passive benchmark.
## Turnover is drift-adjusted; net returns subtract cost x turnover.
## Inference: circular block bootstrap over dates (block = CFG$block_length)
## of the differences in Sharpe ratio and certainty-equivalent return.
{  # 19b
stage_start("19b. Economic value: volatility-managed portfolios...")
vm_test <- cmp_main$preds$test; vm_valid <- cmp_main$preds$valid
vm_models <- setdiff(model_cols(vm_test), c("HistoricalMean"))
vm_smear <- vapply(vm_models, function(m) { e <- vm_valid[[RESP]] - vm_valid[[m]]; mean(exp(2 * e[is.finite(e)])) }, numeric(1))
## training levels on the original scale (Parkinson vol and trailing SD)
tr_lvl <- train_d %>% mutate(PV = exp(.data[[RESP]] + CoinOffset)) %>% group_by(Symbol) %>%
  summarise(Bar_Parkinson = sqrt(mean(PV^2, na.rm = TRUE)), Bar_TrailSD = sqrt(mean(Sigma_raw^2, na.rm = TRUE)), .groups = "drop")
dates_vm <- sort(unique(vm_test$Date)); coins_vm <- CFG$coins
to_mat <- function(v) { m <- matrix(NA_real_, length(dates_vm), length(coins_vm), dimnames = list(as.character(dates_vm), coins_vm))
  m[cbind(match(vm_test$Date, dates_vm), match(vm_test$Symbol, coins_vm))] <- v; m }
R_mat <- to_mat(vm_test$Close_next / vm_test$Close - 1)           # next-day simple return
avail <- is.finite(R_mat); R0 <- R_mat; R0[!avail] <- 0
## trailing levels from the unscaled panel (all history up to each date t)
trail_rms <- function(x, n, min_obs) {
  ok <- is.finite(x); x0 <- ifelse(ok, x^2, 0)
  cs <- cumsum(x0); cn <- cumsum(ok)
  lag_cs <- c(rep(0, n), head(cs, -n))[seq_along(cs)]; lag_cn <- c(rep(0, n), head(cn, -n))[seq_along(cn)]
  cnt <- cn - lag_cn; out <- sqrt((cs - lag_cs) / cnt); out[cnt < min_obs] <- NA; out
}
trail_lvl <- panel_all %>% filter(Date <= max(dates_vm)) %>% arrange(Symbol, Date) %>% group_by(Symbol) %>%
  mutate(Trail_Parkinson = trail_rms(exp(LogRV_d), CFG$vm_target_days, CFG$vm_target_min_obs),
         Trail_RetSD = trail_rms(Return, CFG$vm_target_days, CFG$vm_target_min_obs)) %>% ungroup() %>%
  dplyr::select(Date, Symbol, Trail_Parkinson, Trail_RetSD)
vm_test <- vm_test %>% left_join(trail_lvl, by = c("Date", "Symbol"))
## Normalise each strategy by its own trailing forecasts
own_norm <- function(sig_valid, sig_test) {
  ## sig_*: vectors of volatility forecasts aligned with vm_valid / vm_test rows
  d <- bind_rows(data.frame(Date = vm_valid$Date, Symbol = vm_valid$Symbol, inv = 1 / sig_valid, is_test = FALSE),
                 data.frame(Date = vm_test$Date, Symbol = vm_test$Symbol, inv = 1 / sig_test, is_test = TRUE)) %>%
    arrange(Symbol, Date) %>% group_by(Symbol) %>%
    mutate(cs = cumsum(ifelse(is.finite(inv), inv, 0)), cn = cumsum(is.finite(inv)),
           cs_l = dplyr::lag(cs, CFG$vm_target_days, default = 0), cn_l = dplyr::lag(cn, CFG$vm_target_days, default = 0),
           w = inv / ((cs - cs_l) / (cn - cn_l))) %>% ungroup() %>% filter(is_test)
  to_mat(d$w[match(paste(vm_test$Date, vm_test$Symbol), paste(d$Date, d$Symbol))])
}
bar_of <- function(col) {
  if (identical(CFG$vm_target, "trailing")) return(to_mat(vm_test[[c(Bar_Parkinson = "Trail_Parkinson", Bar_TrailSD = "Trail_RetSD")[[col]]]]))
  b <- setNames(tr_lvl[[col]], tr_lvl$Symbol); matrix(b[coins_vm], length(dates_vm), length(coins_vm), byrow = TRUE) }
vm_weights <- list(BuyHold = matrix(1, length(dates_vm), length(coins_vm)))
if (identical(CFG$vm_target, "own")) {
  ## the smearing factor is a constant per model, so it cancels in the ratio
  vm_weights[["VolTarget_TrailingSD20"]] <- pmin(own_norm(vm_valid$Sigma_raw, vm_test$Sigma_raw), CFG$vm_max_leverage)
  for (m in vm_models) vm_weights[[paste0("VolTarget_", m)]] <-
    pmin(own_norm(exp(vm_valid[[m]]), exp(vm_test[[m]])), CFG$vm_max_leverage)
} else {
vm_weights[["VolTarget_TrailingSD20"]] <- pmin(bar_of("Bar_TrailSD") / to_mat(vm_test$Sigma_raw), CFG$vm_max_leverage)   # matrix first: pmin keeps its dims
for (m in vm_models) vm_weights[[paste0("VolTarget_", m)]] <-
  pmin(bar_of("Bar_Parkinson") / (exp(to_mat(vm_test[[m]])) * sqrt(vm_smear[[m]])), CFG$vm_max_leverage)
}
vm_weights <- lapply(vm_weights, function(w) { w[!is.finite(w) | !avail] <- 0; w })
N_c <- length(coins_vm)
## Each strategy under three constructions (daily rebalancing,
## no-trade band, weekly rebalancing), cost curve CFG$vm_cost_bps, deflated
## Sharpe ratio over all strategy x construction variants tried.
vm_perf <- function(r, lev, turn) {
  A <- CFG$vm_ann; mu <- mean(r); sdv <- sd(r); dn <- sqrt(mean(pmin(r, 0)^2))
  wealth <- cumprod(1 + r); mdd <- max(1 - wealth / cummax(wealth))
  m1 <- as.numeric(stats::filter(r, rep(1 / 30, 30), sides = 1)); m2 <- as.numeric(stats::filter(r^2, rep(1 / 30, 30), sides = 1))
  rvol <- sqrt(pmax(m2 - m1^2, 0)) * sqrt(A)
  out <- c(Ann_Return = mu * A, Ann_Vol = sdv * sqrt(A), Sharpe = mu / sdv * sqrt(A), Sortino = mu / dn * sqrt(A),
           Max_Drawdown = mdd, Calmar = if (mdd > 0) mu * A / mdd else NA, Cum_Return = tail(wealth, 1) - 1,
           Avg_Exposure = mean(lev), Ann_Turnover = mean(turn) * A,
           Vol_of_Vol_30d = sd(rvol, na.rm = TRUE))
  for (g in CFG$vm_gamma) out[paste0("CER_gamma", g)] <- (mu - g / 2 * sdv^2) * A
  out
}
vm_ser <- list()
for (nm in names(vm_weights)) for (cons in if (nm == "BuyHold") "Daily" else CFG$pf_constructions) {
  z <- pf_simulate(vm_weights[[nm]] / N_c, R0, cons, band = CFG$vm_band / N_c, hold = CFG$pf_hold_days)
  z$strategy <- nm; z$construction <- cons
  vm_ser[[paste(nm, cons, sep = "|")]] <- z
}
vm_summary <- bind_rows(lapply(CFG$vm_cost_bps, function(cb) {
  nets <- lapply(vm_ser, function(z) z$gross - cb / 1e4 * z$turnover)
  sr_trials <- vapply(nets, function(r) mean(r) / sd(r), numeric(1))
  bind_rows(lapply(names(vm_ser), function(key) { z <- vm_ser[[key]]; r <- nets[[key]]
    data.frame(Strategy = z$strategy, Construction = z$construction, Cost_bps = cb,
               t(vm_perf(r, z$leverage, z$turnover)), t(sharpe_deflated(r, sr_trials)), check.names = FALSE) }))
}))
vm_summary <- vm_summary %>% mutate(Vol_Target = switch(CFG$vm_target,
    own = paste0("own trailing forecasts (up to ", CFG$vm_target_days, " days)"),
    trailing = paste0("trailing ", CFG$vm_target_days, "-day level"), "training-period level"),
    Construction_Detail = c(Daily = "rebalanced daily", Band = paste0("no-trade band: trade a coin if |target - current exposure| > ", CFG$vm_band),
                            Weekly = paste0("rebalanced every ", CFG$pf_hold_days, " days"))[Construction],
    DSR_Note = "DSR: probability that the true Sharpe ratio exceeds the expected maximum of N_Trials no-skill variants (Bailey & Lopez de Prado, 2014)") %>%
  arrange(Cost_bps, Construction, desc(Sharpe))
write.csv(vm_summary, file.path(out_dir, "19b_vol_managed_portfolio_performance_TEST.csv"), row.names = FALSE)
## cost curve (net Sharpe by cost level) in wide form for quick reading
write.csv(vm_summary %>% dplyr::select(Strategy, Construction, Cost_bps, Sharpe) %>%
            tidyr::pivot_wider(names_from = Cost_bps, values_from = Sharpe, names_prefix = "Sharpe_net_") %>% arrange(Construction, Strategy),
          file.path(out_dir, "19b_vol_managed_cost_curve_TEST.csv"), row.names = FALSE)
## per coin (main cost level, daily construction): each coin's own managed position, rest in cash
vm_coin <- bind_rows(lapply(names(vm_weights), function(nm) bind_rows(lapply(seq_along(coins_vm), function(j) {
  w <- vm_weights[[nm]][, j]; r <- R0[, j]; ok <- avail[, j]
  turn <- abs(w - c(0, (w * (1 + r) / (1 + w * r))[-length(w)]))
  rn <- (w * r - CFG$vm_main_cost_bps / 1e4 * turn)[ok]
  data.frame(Strategy = nm, Symbol = coins_vm[j], Cost_bps = CFG$vm_main_cost_bps, t(vm_perf(rn, w[ok], turn[ok])), check.names = FALSE)
}))))
write.csv(vm_coin, file.path(out_dir, "19b_vol_managed_per_coin_TEST.csv"), row.names = FALSE)
## block-bootstrap tests: ours vs each competitor, same construction, main cost level
vm_net_all <- lapply(vm_ser, function(z) z$gross - CFG$vm_main_cost_bps / 1e4 * z$turnover)
cbb_index <- function(n, bl) { k <- ceiling(n / bl); st <- sample.int(n, k, replace = TRUE)
  ((as.vector(outer(0:(bl - 1), st, "+")) - 1) %% n + 1)[seq_len(n)] }
vm_stat <- function(r1, r2) { A <- CFG$vm_ann
  c(Sharpe_Diff = (mean(r1) / sd(r1) - mean(r2) / sd(r2)) * sqrt(A),
    setNames(sapply(CFG$vm_gamma, function(g) ((mean(r1) - g / 2 * var(r1)) - (mean(r2) - g / 2 * var(r2))) * A),
             paste0("CER_Diff_gamma", CFG$vm_gamma))) }
ours_vm <- "VolTarget_Huber"
set.seed(2027)
vm_tests <- bind_rows(lapply(CFG$pf_constructions, function(cons) {
  k1 <- paste(ours_vm, cons, sep = "|"); if (!k1 %in% names(vm_net_all)) return(NULL)
  others <- names(vm_ser)[vapply(vm_ser, function(z) z$strategy != ours_vm && (z$construction == cons || z$strategy == "BuyHold"), logical(1))]
  bind_rows(lapply(others, function(k2) {
    r1 <- vm_net_all[[k1]]; r2 <- vm_net_all[[k2]]; n <- length(r1)
    obs <- vm_stat(r1, r2)
    bs <- t(replicate(CFG$vm_boot_B, { ix <- cbb_index(n, CFG$block_length); vm_stat(r1[ix], r2[ix]) }))
    bind_rows(lapply(names(obs), function(st) {
      b <- bs[, st]; data.frame(Construction = cons, Strategy_1 = ours_vm, Strategy_2 = vm_ser[[k2]]$strategy,
                                Strategy_2_Construction = vm_ser[[k2]]$construction, Cost_bps = CFG$vm_main_cost_bps, Statistic = st,
                                Estimate = obs[[st]], CI_Lower = quantile(b, 0.025, na.rm = TRUE), CI_Upper = quantile(b, 0.975, na.rm = TRUE),
                                p_two_sided = min(1, 2 * min(mean(b <= 0, na.rm = TRUE), mean(b >= 0, na.rm = TRUE))), row.names = NULL)
    }))
  }))
})) %>% group_by(Construction, Statistic) %>% mutate(p_two_sided_BH = p.adjust(p_two_sided, "BH")) %>% ungroup() %>%
  mutate(Method = paste0("circular block bootstrap over dates, block = ", CFG$block_length, ", B = ", CFG$vm_boot_B,
                         "; positive estimate = ours better"))
write.csv(vm_tests, file.path(out_dir, "19b_vol_managed_tests_ours_vs_others_TEST.csv"), row.names = FALSE)
## plot: the main (daily) construction
vm_net <- setNames(lapply(names(vm_weights), function(nm) vm_net_all[[paste(nm, "Daily", sep = "|")]]), names(vm_weights))
## plot: wealth and rolling 30-day volatility of the key strategies
vm_key <- intersect(c("BuyHold", "VolTarget_TrailingSD20", "VolTarget_RandomWalk", "VolTarget_HAR", ours_vm), names(vm_net))
## styling: ours (Huber) thick, solid and opaque, drawn last (on top);
## benchmarks thin, semi-transparent and each with its own line type
vm_style <- data.frame(key = c("BuyHold", "VolTarget_TrailingSD20", "VolTarget_RandomWalk", "VolTarget_HAR", ours_vm),
                       col = c("grey35", "darkorange", "darkgreen", "steelblue", "red3"),
                       lty = c(1, 2, 3, 4, 1), lwd = c(1, 1, 1, 1, 2.5), alpha = c(0.7, 0.7, 0.7, 0.7, 1))
vm_style <- vm_style[match(vm_key, vm_style$key), ]
vm_cols <- mapply(adjustcolor, vm_style$col, alpha.f = vm_style$alpha, USE.NAMES = FALSE)
save_plot("19b_vol_managed_wealth_and_risk", 12, 8, function() {
  par(mfrow = c(2, 1), las = 1, mar = c(3, 5, 2.5, 1))
  W <- sapply(vm_net[vm_key], function(r) cumprod(1 + r))
  matplot(dates_vm, W, type = "l", lty = vm_style$lty, lwd = vm_style$lwd, col = vm_cols, log = "y", xaxt = "n",
          ylab = "Wealth (log scale)", xlab = "", main = paste0("Equal-budget portfolio of ", N_c, " coins, net of ",
                                                                CFG$vm_main_cost_bps, " bp costs (TEST)"))
  axis.Date(1, dates_vm)
  legend("bottomleft", sub("Huber$", "Huber (ours)", sub("RandomWalk", "no-change", sub("VolTarget_", "Vol-target: ", vm_key))),
         col = vm_cols, lty = vm_style$lty, lwd = pmax(vm_style$lwd, 1.5), bty = "n", cex = 0.8, seg.len = 3)
  RV <- sapply(vm_net[vm_key], function(r) sqrt(pmax(as.numeric(stats::filter(r^2, rep(1 / 30, 30), sides = 1)), 0)) * sqrt(CFG$vm_ann))
  matplot(dates_vm, RV, type = "l", lty = vm_style$lty, lwd = vm_style$lwd, col = vm_cols, xaxt = "n", ylab = "Rolling 30-day volatility (annualised)",
          xlab = "", main = "Realised portfolio risk: volatility targeting should keep this stable")
  axis.Date(1, dates_vm)
})
plot_cost_curve("19b_vol_managed_cost_curve_TEST", vm_summary, "Strategy",
                cbind(vm_style, label = sub("Huber$", "Huber (ours)", sub("RandomWalk", "no-change", sub("VolTarget_", "Vol-target: ", vm_style$key)))),
                "Volatility-managed portfolios: net Sharpe ratio vs trading cost (TEST)")
print(as.data.frame(vm_summary %>% filter(Cost_bps == CFG$vm_main_cost_bps, Strategy %in% vm_key) %>%
                      dplyr::select(Strategy, Construction, Ann_Return, Ann_Vol, Sharpe, Max_Drawdown, Ann_Turnover, DSR,
                                    starts_with("CER"))), row.names = FALSE)
print(as.data.frame(vm_tests %>% filter(Strategy_2 %in% vm_key, Statistic == "Sharpe_Diff") %>%
                      dplyr::select(Construction, Strategy_2, Estimate, CI_Lower, CI_Upper, p_two_sided)), row.names = FALSE)
stage_end()
}

#############################################################################
# 20. Computational cost summary  + save
#############################################################################
stage_start("20. Computational cost summary and saving results...")
cost_summary <- bind_rows(
  fs_comparison %>% transmute(Component = "Feature selection", Method, Seconds = Selection_Time_sec,
                              Seconds_per_Stability_Replicate = Mean_Time_per_Stability_Replicate_sec, N_Model_Fits, Note = Timing_Note),
  cmp_main$cost %>% transmute(Component = "Model training (selected features)", Method = Model, Seconds = Fit_sec,
                              Seconds_per_Stability_Replicate = NA, N_Model_Fits = 1, Note = paste0("predict (valid+test): ", round(Predict_sec_all_sets, 3), " s; memory ", round(Memory_KB, 1), " KB")),
  explain_method_summary %>% transmute(Component = "Explainability pipeline (select + fit + permutation importance)", Method,
                                       Seconds = Mean_Elapsed_sec, Seconds_per_Stability_Replicate = NA, N_Model_Fits = NA, Note = "mean per bootstrap resample"))
write.csv(cost_summary, file.path(out_dir, "20_computational_cost_summary.csv"), row.names = FALSE)
write.csv(STAGE_TIMES, file.path(out_dir, "20_stage_timings.csv"), row.names = FALSE)
writeLines(capture.output(sessionInfo()), file.path(out_dir, "20_session_info.txt"))

saveRDS(list(config = CFG, desc_stats = desc_stats_table, bw_spec = bw_cutoff_info, acf_summary = acf_summary_table,
             split_summary = split_summary, scaling_params = sc$params, vif_pool = vif_pool, pca = pca_table,
             ms_multi = ms_multi, selected_features = selected_features, joint_k = joint_best_k,
             stability_ms = stability_ms, final_huber_fit = final_huber_fit, coef_table = coef_table,
             residual_diagnostics = res_diag_table, tuned_hyperparams = tuned_hyperparams,
             metrics_valid = met_valid, metrics_test = met_test, test_predictions = cmp_main$preds$test,
             model_cost = cmp_main$cost, dm_vs_huber = dm_vs_huber, dm_vs_rw = dm_vs_rw, bias = bias_table,
             conformal = ci_summary, fs_comparison = fs_comparison, ablation = list(raw = ablation_raw, summary = ablation_summary),
             robustness = list(search = robust_a, search_summary = robust_a_summary, search_tests = robust_a_tests,
                               estimator = robust_b, scaling = robust_c, window = robust_d),
             walkforward = list(windows = wf_info, by_window = wf_by_window, overall = wf_overall, dm_rw = wf_dm_rw, dm_huber = wf_dm_huber, mcs = wf_mcs),
             mcs_test = mcs_test,
             explainability = list(conc = explain_conc, features = explain_feature_summary, methods = explain_method_summary),
             universal_vs_specific = list(by_coin = uvs, test = uvs_test), cost = cost_summary, stage_times = STAGE_TIMES,
             vol_managed = if (exists("vm_summary")) list(performance = vm_summary, per_coin = vm_coin, tests = vm_tests) else NULL),
        file.path(out_dir, "pipeline_results.rds"))
stage_end()

cat("\n================ PIPELINE COMPLETE ================\n")
cat("Target: ", TARGET_LABEL, "; predictors known at the close of day t\n", sep = "")
cat("Selected features (", length(selected_features), "): ", paste(selected_features, collapse = ", "),
    " | Huber k (grid CV) = ", round(joint_best_k, 3), "\n", sep = "")
cat("\nTEST set (all coins, ", format(min(test_d$Date)), " to ", format(max(test_d$Date)), "), pooled:\n", sep = "")
print(met_test$pooled[, intersect(c("Model", "MSE", "R2_OOS_vs_RW", "Spearman", "RGA", "Directional_Accuracy"), names(met_test$pooled))], row.names = FALSE)
cat("\nWalk-forward (", nrow(wf_info), " windows), pooled:\n", sep = "")
print(wf_overall$pooled[, c("Model", "MSE", "R2_OOS_vs_RW", "Spearman", "RGA")], row.names = FALSE)
cat("\nExplainability (Lorenz Zonoid of importance shares):\n")
print(as.data.frame(explain_method_summary[, c("Method", "LZ_Median", "LZ_LB_5pct", "N_Significant_Features", "Mean_Valid_RGA")]), row.names = FALSE)
cat("\nTotal run time: ", round(sum(STAGE_TIMES$Elapsed_sec) / 60, 1), " min\n", sep = "")
cat("=====================================================\n")
