source("utils.R")
library(cito)
set.seed(42)

df <- data.frame(Y = rnorm(60), X1 = rnorm(60), X2 = rnorm(60),
                 Cat = as.factor(rep(letters[1:3], length.out = 60)))

testthat::test_that("xAI methods on bootstrapped models", {
  testthat::skip_on_cran()
  skip_if_no_torch()

  m <- dnn(Y ~ X1 + X2 + Cat, data = df, epochs = 3L, bootstrap = 3L, verbose = FALSE, plot = FALSE)
  expect_fitted(m)

  # PDP for a numeric and for a categorical feature (different code paths)
  testthat::expect_error({.n <- PDP(m, variable = "X1", plot = FALSE)}, NA)
  testthat::expect_error({.n <- PDP(m, variable = "Cat", plot = FALSE)}, NA)
  testthat::expect_error({.n <- PDP(m, variable = "X1", ice = TRUE, plot = FALSE)}, NA)

  testthat::expect_error({.n <- ALE(m, variable = "X1", plot = FALSE)}, NA)
  testthat::expect_error({.n <- ALE(m, variable = "X1", analytical = FALSE, K = 5, plot = FALSE)}, NA)

  ce <- conditionalEffects(m)
  testthat::expect_true(is.list(ce))

  for(imp in c("ce", "permutation")) {
    testthat::expect_error({.n <- summary(m, importance = imp, n_permute = 2L)}, NA, info = imp)
  }
  testthat::expect_error({.n <- predict(m, reduce = "median")}, NA)
  testthat::expect_error({.n <- predict(m, reduce = "none")}, NA)
  testthat::expect_error({.n <- coef(m)}, NA)
  testthat::expect_error({.n <- print(m)}, NA)
  for(f in c("residuals", "fitted", "logLik")) testthat::expect_error(match.fun(f)(m), "not defined for a bootstrapped model", info = f)
})


testthat::test_that("summary of a bootstrapped model fitted with ce = FALSE", {
  testthat::skip_on_cran()
  skip_if_no_torch()

  m <- dnn(Y ~ X1 + X2, data = df, epochs = 2L, bootstrap = 2L, ce = FALSE, verbose = FALSE, plot = FALSE)
  expect_fitted(m)
  testthat::expect_null(m$models[[1]]$conditional_effects)
  testthat::expect_error({.n <- summary(m)}, NA)
})


testthat::test_that("blocked bootstrap and blocked tuning", {
  testthat::skip_on_cran()
  skip_if_not_extended()
  skip_if_no_torch()

  testthat::expect_error({
    m <- dnn(Y ~ X1 + X2, data = df, epochs = 2L, bootstrap = 2L,
             bootstrap_blocking_variable = df$Cat, verbose = FALSE, plot = FALSE)
  }, NA)
  expect_fitted(m)

  testthat::expect_error({
    m <- dnn(Y ~ X1 + X2, data = df, lr = tune(values = c(0.005, 0.01)), epochs = 2L,
             tuning = config_tuning(steps = 2, CV = 2, blocking = df$Cat), verbose = FALSE, plot = FALSE)
  }, NA)
  expect_fitted(m)

  # CV larger than the number of blocks is reduced with a message; lr = 0.1 diverged once on sb1
  set.seed(1)
  torch::torch_manual_seed(1L)
  testthat::expect_message({
    m <- dnn(Y ~ X1 + X2, data = df, lr = tune(values = c(0.005, 0.01)), epochs = 2L,
             tuning = config_tuning(steps = 1, CV = 10, blocking = df$Cat), verbose = FALSE, plot = FALSE)
  })
  expect_fitted(m)
})


testthat::test_that("out-of-bag permutation importance", {
  testthat::skip_on_cran()
  skip_if_no_torch()

  m <- dnn(Y ~ X1 + X2, data = df, epochs = 2L, bootstrap = 2L, verbose = FALSE, plot = FALSE)
  expect_fitted(m)
  imp <- cito:::get_importance(m$models[[1]], n_permute = 2L, importance = "permutation", out_of_bag = TRUE)
  testthat::expect_s3_class(imp, "data.frame")
  testthat::expect_equal(nrow(imp), 2L)
})

testthat::test_that("bootstrap replicates validate on rows held out before resampling (#170)", {
  testthat::skip_on_cran()
  skip_if_no_torch()

  val_rows = function(m) m$data$indices[m$data$validation]
  train_rows = function(m) m$data$indices[-m$data$validation]
  m = dnn(Y ~ X1, data = df, validation = 0.2, bootstrap = 3L, epochs = 2L, verbose = FALSE, plot = FALSE)
  for(r in m$models) {
    testthat::expect_length(intersect(val_rows(r), train_rows(r)), 0)
    testthat::expect_equal(val_rows(r), val_rows(m$models[[1]]))
  }
  testthat::expect_length(val_rows(m$models[[1]]), 12)

  b = rep(1:12, each = 5)
  m = dnn(Y ~ X1, data = df, validation = 0.25, bootstrap = 2L, bootstrap_blocking_variable = b, epochs = 2L, verbose = FALSE, plot = FALSE)
  for(r in m$models) {
    testthat::expect_length(intersect(b[val_rows(r)], b[train_rows(r)]), 0)
    testthat::expect_length(unique(b[val_rows(r)]), 3)
  }

  m = dnn(Y ~ X1, data = df, validation = 1:10, bootstrap = 2L, epochs = 2L, verbose = FALSE, plot = FALSE)
  for(r in m$models) testthat::expect_equal(val_rows(r), 1:10)

  m = dnn(Y ~ X1, data = df, validation = 1:3, bootstrap = 4L, bootstrap_blocking_variable = b, epochs = 2L, verbose = FALSE, plot = FALSE)
  for(r in m$models) testthat::expect_length(intersect(val_rows(r), train_rows(r)), 0)

  testthat::expect_error(dnn(Y ~ X1, data = df, validation = 0.02, bootstrap = 2L, epochs = 1L, verbose = FALSE, plot = FALSE), "one row")

  m = dnn(Y ~ X1, data = df, validation = 0.2, bootstrap = 2L, epochs = 2L, verbose = FALSE, plot = FALSE)
  testthat::expect_equal(m$models[[1]]$training_properties$validation, 0.2)
  testthat::expect_silent(cont <- continue_training(m, data = df[1:40, ], epochs = 1L, verbose = FALSE))
  testthat::expect_length(cont$models[[1]]$data$validation, 8)
})
