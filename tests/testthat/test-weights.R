source("utils.R")
library(cito)
set.seed(42)

# Observation weights in cito are made available to the (custom) likelihood. A
# custom loss that declares a 'weights' argument receives them. cito always
# passes this argument when it is present in the signature, supplying NULL when
# the model carries no weights (e.g. continuing training on new, unweighted
# data), so a robust weighted loss must handle weights = NULL. 'weights' is
# always passed as a torch_tensor (during training from the dataloader batches,
# and also when the baseline loss is computed).
weighted_mse <- function(pred, true, weights = NULL) {
  l <- torch::nnf_mse_loss(pred, true, reduction = "none")
  if(is.null(weights)) return(l)
  if(!inherits(weights, "torch_tensor")) {
    weights <- torch::torch_tensor(as.matrix(weights), dtype = pred$dtype)
  }
  l * weights
}

n <- 60
df <- data.frame(Y  = rnorm(n),
                 X1 = rnorm(n),
                 X2 = rnorm(n),
                 Cat = as.factor(rep(1:3, length.out = n)))
w <- runif(n, 0.5, 1.5)


testthat::test_that("DNN weights are accepted, stored and reused (vector and matrix)", {
  testthat::skip_on_cran()
  skip_if_no_torch()

  # vector weights
  m <- dnn(Y ~ X1 + X2, data = df, loss = weighted_mse, weights = w,
           epochs = 2L, verbose = FALSE, plot = FALSE)
  expect_fitted(m)
  testthat::expect_true(m$training_properties$has_weights)
  testthat::expect_equal(nrow(m$data$weights), n)
  testthat::expect_error({.p <- predict(m)}, NA)

  # matrix weights
  m2 <- dnn(Y ~ X1 + X2, data = df, loss = weighted_mse, weights = matrix(w, ncol = 1L),
            epochs = 2L, verbose = FALSE, plot = FALSE)
  expect_fitted(m2)
  testthat::expect_true(m2$training_properties$has_weights)
  testthat::expect_equal(nrow(m2$data$weights), n)
})


testthat::test_that("DNN weights work with a validation split (with and without embeddings)", {
  testthat::skip_on_cran()
  skip_if_no_torch()

  # validation split, no embeddings
  testthat::expect_error({
    m <- dnn(Y ~ X1 + X2, data = df, loss = weighted_mse, weights = w,
             validation = 0.3, epochs = 2L, verbose = FALSE, plot = FALSE)
  }, NA)
  expect_fitted(m)

  # validation split + embeddings (exercises the X / Z / weights / Y data loader path)
  testthat::expect_error({
    m <- dnn(Y ~ X1 + e(Cat), data = df, loss = weighted_mse, weights = w,
             validation = 0.3, epochs = 2L, verbose = FALSE, plot = FALSE)
  }, NA)
  expect_fitted(m)
})


testthat::test_that("continue_training reuses stored weights and accepts new ones", {
  testthat::skip_on_cran()
  skip_if_no_torch()

  m <- dnn(Y ~ X1 + X2, data = df, loss = weighted_mse, weights = w,
           epochs = 2L, verbose = FALSE, plot = FALSE)
  expect_fitted(m)

  # (a) continue on original data -> weights are reused automatically
  testthat::expect_error({m_a <- continue_training(m, epochs = 2L)}, NA)
  expect_fitted(m_a)
  testthat::expect_true(m_a$training_properties$has_weights)

  # (b) continue with explicitly supplied new weights
  w_new <- runif(n, 0.5, 1.5)
  testthat::expect_error({m_b <- continue_training(m, epochs = 2L, weights = w_new)}, NA)
  expect_fitted(m_b)
  testthat::expect_true(m_b$training_properties$has_weights)

  # (c) continue on new data together with new weights
  df_new <- df[1:40, ]
  w_sub  <- runif(40, 0.5, 1.5)
  testthat::expect_error({m_c <- continue_training(m, epochs = 2L, data = df_new, weights = w_sub)}, NA)
  expect_fitted(m_c)
  testthat::expect_true(m_c$training_properties$has_weights)

  # (d) continue on new data without weights -> unweighted, must not crash
  testthat::expect_error({m_d <- continue_training(m, epochs = 2L, data = df_new)}, NA)
  expect_fitted(m_d)
  testthat::expect_false(m_d$training_properties$has_weights)

  # (e) mismatched weight length is reported clearly
  testthat::expect_error(continue_training(m, epochs = 1L, weights = runif(5)), "same number of samples")
})


testthat::test_that("DNN weights work with bootstrapping", {
  testthat::skip_on_cran()
  skip_if_no_torch()

  m <- dnn(Y ~ X1 + X2, data = df, loss = weighted_mse, weights = w,
           bootstrap = 2L, epochs = 2L, verbose = FALSE, plot = FALSE)
  expect_fitted(m)
  testthat::expect_s3_class(m, "citodnnBootstrap")
  testthat::expect_true(all(sapply(m$models, function(mod) mod$training_properties$has_weights)))
  testthat::expect_error({.p <- predict(m)}, NA)
  testthat::expect_error({m2 <- continue_training(m, epochs = 1L)}, NA)
  expect_fitted(m2)
})


testthat::test_that("DNN weights work with hyperparameter tuning", {
  testthat::skip_on_cran()
  skip_if_not_extended()
  skip_if_no_torch()

  testthat::expect_error({
    m <- dnn(Y ~ X1 + X2, data = df, loss = weighted_mse, weights = w,
             lr = tune(values = c(0.01, 0.03)), epochs = 2L,
             tuning = config_tuning(steps = 2, CV = 2), verbose = FALSE, plot = FALSE)
  }, NA)
  expect_fitted(m)
  testthat::expect_error({.p <- predict(m)}, NA)
})


testthat::test_that("CNN weights are accepted, stored and reused", {
  testthat::skip_on_cran()
  skip_if_no_torch()

  set.seed(42)
  architecture <- create_architecture(conv(), maxPool(), linear())
  X <- array(runif(80 * 1 * 8 * 8), dim = c(80, 1, 8, 8))
  Y <- rnorm(80)
  wc <- runif(80, 0.5, 1.5)

  m <- cnn(X, Y, architecture, loss = weighted_mse, weights = wc,
           epochs = 2L, verbose = FALSE, plot = FALSE)
  expect_fitted(m)
  testthat::expect_true(m$training_properties$has_weights)
  testthat::expect_equal(nrow(m$data$weights), 80)
  testthat::expect_error({.p <- predict(m)}, NA)

  # continue on original data reuses the stored weights
  testthat::expect_error({m_a <- continue_training(m, epochs = 1L)}, NA)
  expect_fitted(m_a)
  testthat::expect_true(m_a$training_properties$has_weights)

  # continue with a validation split + reused weights
  testthat::expect_error({
    m_v <- cnn(X, Y, architecture, loss = weighted_mse, weights = wc,
               validation = 0.25, epochs = 2L, verbose = FALSE, plot = FALSE)
    continue_training(m_v, epochs = 1L)
  }, NA)
  expect_fitted(m_v)
})


testthat::test_that("weighted custom loss receives torch tensors for the baseloss and within bootstrapping", {
  testthat::skip_on_cran()
  skip_if_no_torch()

  # tensor-only weighted loss (e.g. citoMove), uses tensor methods on weights and
  # therefore fails if cito passes weights as an R matrix
  weighted_mse_tensor = function(pred, true, weights = NULL) {
    l = torch::nnf_mse_loss(pred, true, reduction = "none")
    if(is.null(weights)) return(l)
    return(l * weights$log1p())
  }

  # baseloss = NULL (default) computes the baseloss with weights, must pass a tensor
  testthat::expect_error({m = dnn(Y ~ X1 + X2, data = df, loss = weighted_mse_tensor, weights = w,
                                  epochs = 2L, verbose = FALSE, plot = FALSE)}, NA)
  expect_fitted(m)

  # same within bootstrapping (each replicate re-calls dnn())
  testthat::expect_error({mb = dnn(Y ~ X1 + X2, data = df, loss = weighted_mse_tensor, weights = w,
                                   bootstrap = 2L, epochs = 2L, verbose = FALSE, plot = FALSE)}, NA)
  expect_fitted(mb)

  # baseloss (and burnin) must be forwarded to the bootstrap replicates
  testthat::expect_error({mb = dnn(Y ~ X1 + X2, data = df, loss = weighted_mse_tensor, weights = w,
                                   baseloss = FALSE, bootstrap = 2L, epochs = 2L, verbose = FALSE, plot = FALSE)}, NA)
  expect_fitted(mb)
  testthat::expect_true(isFALSE(mb$models[[1]]$training_properties$baseloss))
})


testthat::test_that("weights are rejected for likelihoods that cannot use them", {
  testthat::skip_on_cran()
  skip_if_no_torch()

  # the built-in likelihoods have no weights argument, this has to fail before training starts
  testthat::expect_error(dnn(Y ~ X1 + X2, data = df, loss = "mse", weights = w,
                             epochs = 1L, verbose = FALSE, plot = FALSE), "custom loss")
  testthat::expect_error(dnn(Y ~ X1 + X2, data = df, loss = "gaussian", weights = w,
                             epochs = 1L, verbose = FALSE, plot = FALSE), "custom loss")

  # a custom loss without a weights argument cannot use them either
  unweighted <- function(pred, true) torch::nnf_mse_loss(pred, true, reduction = "none")
  testthat::expect_error(dnn(Y ~ X1 + X2, data = df, loss = unweighted, weights = w,
                             epochs = 1L, verbose = FALSE, plot = FALSE), "custom loss")
})


testthat::test_that("tuning works with a custom loss that is not defined globally", {
  testthat::skip_on_cran()
  skip_if_not_extended()
  skip_if_no_torch()

  # the loss reaches tuning_function() as a symbol, it has to be evaluated before
  local({
    local_loss <- function(pred, true, weights = NULL) {
      l <- torch::nnf_mse_loss(pred, true, reduction = "none")
      if(is.null(weights)) return(l)
      if(!inherits(weights, "torch_tensor")) weights <- torch::torch_tensor(as.matrix(weights), dtype = pred$dtype)
      l * weights
    }
    testthat::expect_error({
      m <- dnn(Y ~ X1 + X2, data = df, loss = local_loss, lr = tune(values = c(0.01, 0.1)),
               epochs = 2L, tuning = config_tuning(steps = 2, CV = 2), verbose = FALSE, plot = FALSE)
    }, NA)
    expect_fitted(m)
    testthat::expect_error({
      m <- dnn(Y ~ X1 + X2, data = df, loss = local_loss, weights = w, lr = tune(values = c(0.01, 0.1)),
               epochs = 2L, tuning = config_tuning(steps = 2, CV = 2), verbose = FALSE, plot = FALSE)
    }, NA)
    expect_fitted(m)
  })
})

testthat::test_that("DNN weights work with the X/Y interface and stay with their rows", {
  testthat::skip_on_cran()
  skip_if_no_torch()
  X <- as.matrix(df[, c("X1", "X2")])
  m <- dnn(X = X, Y = df$Y, loss = weighted_mse, weights = w, epochs = 1L, verbose = FALSE, plot = FALSE)
  expect_fitted(m)
  testthat::expect_equal(as.vector(m$data$weights), w)
  rownames(X) <- paste0("r", seq_len(n))
  m <- dnn(X = X, Y = df$Y, loss = weighted_mse, weights = w, epochs = 1L, verbose = FALSE, plot = FALSE)
  expect_fitted(m)
  testthat::expect_equal(as.vector(m$data$weights), w)
})
