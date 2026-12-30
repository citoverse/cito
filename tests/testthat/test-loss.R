source("utils.R")
library(cito)
set.seed(42)
if(torch::torch_is_installed()) torch::torch_manual_seed(42)

X_cnn <- array(runif(prod(c(100, 3, 10, 10))), dim = c(100, 3, 10, 10))
X_dnn <- matrix(runif(300), 100, 3)

architecture <- create_architecture(conv(), maxPool(), conv(), avgPool(), linear())

test_loss <- function(loss, Y) {
  inner <- function(device) {
    for (y in Y) {
      if(ncol(as.matrix(y)) == 1) {
        formula <- stats::formula("Y ~ .")
        data <- data.frame(Y=y, X_dnn)
      } else {
        formula <- stats::formula(paste0("cbind(", paste(paste0("Y.", 1:ncol(as.matrix(y))), collapse=","), ") ~ ."))
        data <- data.frame(y, X_dnn)
      }

      .n <- wrap_dnn(list(formula=formula, data=data, loss=loss, device=device, epochs=1, plot=FALSE, verbose=FALSE))
      .n <- wrap_dnn(list(formula=formula, data=data, loss=loss, device=device, epochs=1, plot=FALSE, verbose=FALSE, bootstrap=2))
      # .n <- wrap_cnn(list(X=X_cnn, Y=y, architecture=architecture, loss=loss, device=device, epochs=1, plot=FALSE, verbose=FALSE))
      # .n <- wrap_mmn(list(formula=Y ~ cnn(X=X_cnn, architecture=architecture) + dnn(X=X_dnn), dataList=list(X_cnn=X_cnn, X_dnn=X_dnn, Y=y), loss=loss, device=device, epochs=1, plot=FALSE, verbose=FALSE))
    }
  }

  inner("cpu")
  if(torch::cuda_is_available()) inner("cuda")
  if(torch::backends_mps_is_available()) inner("mps")
}

testthat::test_that("test cross-entropy", {
  testthat::skip_on_cran()
  skip_if_not_extended()
  skip_if_no_torch()

  Y <- list(factor(sample(c("a","b","c"), 100, replace=TRUE)),
            sample(c("a","b","c"), 100, replace=TRUE),
            matrix(sample(c("a","b","c"), 100, replace=TRUE), nrow=100, ncol=1),
            data.frame(Y=sample(c("a","b","c"), 100, replace=TRUE)))
  test_loss("cross-entropy", Y)
})

testthat::test_that("test mse", {
  testthat::skip_on_cran()
  skip_if_not_extended()
  skip_if_no_torch()

  Y <- list(runif(100),
            matrix(runif(100), nrow=100, ncol=1),
            matrix(runif(300), nrow=100, ncol=3, dimnames = list(NULL, c("Y.1","Y.2","Y.3"))),
            data.frame(Y=runif(100)),
            data.frame(Y.1=runif(100), Y.2=runif(100), Y.3=runif(100)))

  test_loss("mse", Y)
})

testthat::test_that("test mae", {
  testthat::skip_on_cran()
  skip_if_not_extended()
  skip_if_no_torch()

  Y <- list(runif(100),
            matrix(runif(100), nrow=100, ncol=1),
            matrix(runif(300), nrow=100, ncol=3, dimnames = list(NULL, c("Y.1","Y.2","Y.3"))),
            data.frame(Y=runif(100)),
            data.frame(Y.1=runif(100), Y.2=runif(100), Y.3=runif(100)))

  test_loss("mae", Y)
})

testthat::test_that("test bernoulli", {
  testthat::skip_on_cran()
  skip_if_not_extended()
  skip_if_no_torch()

  Y <- list(sample(c(0,1), 100, replace = TRUE),
            matrix(sample(c(0,1), 100, replace = TRUE), nrow=100, ncol=1),
            matrix(sample(c(0,1), 300, replace = TRUE), nrow=100, ncol=3, dimnames = list(NULL, c("Y.1","Y.2","Y.3"))),
            data.frame(Y=sample(c(0,1), 100, replace = TRUE)),
            data.frame(Y.1=sample(c(0,1), 100, replace = TRUE), Y.2=sample(c(0,1), 100, replace = TRUE), Y.3=sample(c(0,1), 100, replace = TRUE)))

  test_loss("bernoulli", Y)
})

testthat::test_that("test gaussian", {
  testthat::skip_on_cran()
  skip_if_not_extended()
  skip_if_no_torch()

  Y <- list(runif(100),
            matrix(runif(100), nrow=100, ncol=1),
            matrix(runif(300), nrow=100, ncol=3, dimnames = list(NULL, c("Y.1","Y.2","Y.3"))),
            data.frame(Y=runif(100)),
            data.frame(Y.1=runif(100), Y.2=runif(100), Y.3=runif(100)))

  test_loss("gaussian", Y)
})

testthat::test_that("test poisson", {
  testthat::skip_on_cran()
  skip_if_not_extended()
  skip_if_no_torch()

  Y <- list(rpois(100, 10),
            matrix(rpois(100, 10), nrow=100, ncol=1),
            matrix(rpois(300, 10), nrow=100, ncol=3, dimnames = list(NULL, c("Y.1","Y.2","Y.3"))),
            data.frame(Y=rpois(100, 10)),
            data.frame(Y.1=rpois(100, 10), Y.2=rpois(100, 20), Y.3=rpois(100, 30)))

  test_loss("poisson", Y)
})

testthat::test_that("test binomial", {
  testthat::skip_on_cran()
  skip_if_not_extended()
  skip_if_no_torch()

  Y <- list(factor(sample(c("a","b"), 100, replace=TRUE)),
            sample(c("a","b"), 100, replace=TRUE),
            matrix(sample(c("a","b"), 100, replace=TRUE), nrow=100, ncol=1),
            data.frame(Y=sample(c("a","b"), 100, replace=TRUE)),
            matrix(sample(0:10, 200, replace = TRUE), nrow=100, ncol=2, dimnames = list(NULL, c("Y.1","Y.2"))),
            data.frame(Y.1=sample(0:10, 100, replace = TRUE), Y.2=sample(0:10, 100, replace = TRUE)))

  test_loss("binomial", Y)
})

testthat::test_that("test nbinom", {
  testthat::skip_on_cran()
  skip_if_not_extended()
  skip_if_no_torch()

  Y <- list(rnbinom(100, size=0.5, mu=10),
            matrix(rnbinom(100, size=0.5, mu=10), nrow=100, ncol=1),
            matrix(rnbinom(300, size=0.5, mu=10), nrow=100, ncol=3, dimnames = list(NULL, c("Y.1","Y.2","Y.3"))),
            data.frame(Y=rnbinom(100, size=0.5, mu=10)),
            data.frame(Y.1=rnbinom(100, size=0.5, mu=10), Y.2=rnbinom(100, size=0.5, mu=20), Y.3=rnbinom(100, size=0.5, mu=30)))

  test_loss("nbinom", Y)
})

testthat::test_that("test multinomial", {
  testthat::skip_on_cran()
  skip_if_not_extended()
  skip_if_no_torch()

  Y <- list(factor(sample(c("a","b","c"), 100, replace=TRUE)),
            sample(c("a","b","c"), 100, replace=TRUE),
            matrix(sample(c("a","b","c"), 100, replace=TRUE), nrow=100, ncol=1),
            data.frame(Y=sample(c("a","b","c"), 100, replace=TRUE)),
            matrix(sample(0:10, 300, replace = TRUE), nrow=100, ncol=3, dimnames = list(NULL, c("Y.1","Y.2","Y.3"))),
            data.frame(Y.1=sample(0:10, 100, replace = TRUE), Y.2=sample(0:10, 100, replace = TRUE), Y.3=sample(0:10, 100, replace = TRUE)))

  test_loss("multinomial", Y)
})

testthat::test_that("test mvp", {
  testthat::skip_on_cran()
  skip_if_not_extended()
  skip_if_no_torch()

  Y <- list(matrix(sample(c(0,1), 300, replace = TRUE), nrow=100, ncol=3, dimnames = list(NULL, c("Y.1","Y.2","Y.3"))),
            data.frame(Y.1=sample(c(0,1), 100, replace = TRUE), Y.2=sample(c(0,1), 100, replace = TRUE), Y.3=sample(c(0,1), 100, replace = TRUE)))

  test_loss("mvp", Y)
})

testthat::test_that("test clogit", {
  testthat::skip_on_cran()
  skip_if_not_extended()
  skip_if_no_torch()

  Y <- list(factor(sample(c("a","b","c"), 100, replace=TRUE)),
            sample(c("a","b","c"), 100, replace=TRUE),
            matrix(sample(c("a","b","c"), 100, replace=TRUE), nrow=100, ncol=1),
            data.frame(Y=sample(c("a","b","c"), 100, replace=TRUE)),
            matrix(sample(c(0,1), 300, replace = TRUE), nrow=100, ncol=3, dimnames = list(NULL, c("Y.1","Y.2","Y.3"))),
            data.frame(Y.1=sample(c(0,1), 100, replace = TRUE), Y.2=sample(c(0,1), 100, replace = TRUE), Y.3=sample(c(0,1), 100, replace = TRUE)))

  test_loss("clogit", Y)
})



testthat::test_that("nbinom exposes the dispersion parameter and simulates with mean mu and variance mu + mu^2/theta", {
  testthat::skip_on_cran()
  skip_if_no_torch()

  set.seed(42)
  torch::torch_manual_seed(42)
  df <- data.frame(X = runif(80))
  df$Y <- rpois(80, exp(1 + 0.5 * df$X))

  m <- dnn(Y ~ X, data = df, loss = "nbinom", epochs = 5L, verbose = FALSE, plot = FALSE)
  expect_fitted(m)
  testthat::expect_length(m$loss$parameter_link(), 1L)
  testthat::expect_equal(length(m$loss$simulate(predict(m, type = "response"))), nrow(df))

  # 5 SD of the sample mean and of the relative sample variance at n = 1e4, the latter from 2000 rnbinom() draws
  mu <- 4
  for(theta in c(0.2, 5)) {
    torch::with_no_grad(m$loss$parameter$copy_(torch::torch_tensor(log(expm1(1/theta - 1e-4)))))
    sims <- m$loss$simulate(rep(mu, 1e4))
    v <- mu + mu^2/theta
    testthat::expect_lt(abs(mean(sims) - mu), 5*sqrt(v/1e4), label = paste("mean, theta", theta))
    testthat::expect_lt(abs(var(sims)/v - 1), c("0.2" = 0.3, "5" = 0.1)[[as.character(theta)]], label = paste("variance, theta", theta))
  }

  # multi-response
  df2 <- data.frame(X = df$X, Y1 = df$Y, Y2 = rpois(80, 3))
  m2 <- dnn(cbind(Y1, Y2) ~ X, data = df2, loss = "nbinom", epochs = 3L, verbose = FALSE, plot = FALSE)
  expect_fitted(m2)
  testthat::expect_length(m2$loss$parameter_link(), 2L)
  testthat::expect_equal(dim(m2$loss$simulate(predict(m2, type = "response"))), c(80L, 2L))
})


testthat::test_that("loss = 'binomial' accepts a 0/1 vector and matches bernoulli", {
  testthat::skip_on_cran()
  skip_if_no_torch()

  df <- data.frame(X = rnorm(60), Y = rbinom(60, 1, 0.5))
  torch::torch_manual_seed(1)
  mb <- dnn(Y ~ X, data = df, loss = "binomial", epochs = 2L, device = "cpu", verbose = FALSE, plot = FALSE)
  torch::torch_manual_seed(1)
  mr <- dnn(Y ~ X, data = df, loss = "bernoulli", epochs = 2L, device = "cpu", verbose = FALSE, plot = FALSE)
  testthat::expect_equal(as.vector(predict(mb, type = "response")), as.vector(predict(mr, type = "response")), tolerance = 1e-5)
  testthat::expect_error(dnn(Y ~ X, data = transform(df, Y = 1), loss = "binomial", epochs = 1L, verbose = FALSE, plot = FALSE), NA)
})


testthat::test_that("binomial stays finite on separable 0/1 data", {
  testthat::skip_on_cran()
  skip_if_no_torch()

  set.seed(1)
  df <- data.frame(x1 = rnorm(300), x2 = rnorm(300))
  df$Y <- as.integer(df$x1 + df$x2 > 0)
  torch::torch_manual_seed(1)
  # log(1 - sigmoid(eta)) underflowed to -Inf at eta >= 17 and the loss became NaN within the first epoch
  m <- dnn(Y ~ ., data = df, loss = "binomial", optimizer = "adam", lr = 0.05, epochs = 50L, verbose = FALSE, plot = FALSE)
  testthat::expect_false(anyNA(m$losses$train_l))
  testthat::expect_false(anyNA(predict(m)))
  eta <- torch::torch_tensor(matrix(c(-40, 0, 17, 40), ncol = 1))
  nll <- m$loss$forward(eta, torch::torch_tensor(cbind(c(1, 1, 1, 0), c(0, 0, 0, 1))))
  testthat::expect_true(all(is.finite(as.numeric(nll))))
})


testthat::test_that("an ordered response stays a factor, ordered predictors become integers", {
  testthat::skip_on_cran()
  skip_if_no_torch()

  df <- data.frame(X = rnorm(60), Z = factor(sample(c("a", "b", "c"), 60, TRUE), ordered = TRUE),
                   Y = factor(sample(c("low", "mid", "high"), 60, TRUE), levels = c("low", "mid", "high"), ordered = TRUE))
  m <- dnn(Y ~ X + Z, data = df, loss = "cross-entropy", epochs = 1L, verbose = FALSE, plot = FALSE)
  testthat::expect_equal(ncol(predict(m, type = "response")), 3L)
  testthat::expect_true(all(predict(m, type = "class") %in% levels(df$Y)))
})


testthat::test_that("ordered predictors in newdata get the integer codes of the training levels", {
  testthat::skip_on_cran()
  skip_if_no_torch()

  set.seed(2)
  for(k in 2:3) {
    lv <- letters[1:k]
    df <- data.frame(X = rnorm(80), O = factor(sample(lv, 80, TRUE), levels = lv, ordered = TRUE))
    df$Y <- as.integer(df$O) + df$X
    m <- dnn(Y ~ X + O, data = df, loss = "mse", epochs = 5L, verbose = FALSE, plot = FALSE)
    testthat::expect_equal(as.vector(predict(m, newdata = df)), as.vector(predict(m)), tolerance = 1e-5)
    # a subset whose levels were dropped must keep the training codes
    sub <- droplevels(df[df$O == lv[k], ])
    testthat::expect_equal(as.vector(predict(m, newdata = sub)), as.vector(predict(m))[df$O == lv[k]], tolerance = 1e-5)
    testthat::expect_error(conditionalEffects(m, data = df), NA)
    testthat::expect_error(ALE(m, variable = "X", data = df, plot = FALSE), NA)
  }
})


testthat::test_that("e() levels of newdata are coded on the training levels", {
  testthat::skip_on_cran()
  skip_if_no_torch()

  set.seed(3)
  df <- data.frame(x = rnorm(100), g = sample(c("a", "b", "c", "d", "e"), 100, TRUE))
  df$y <- df$x + as.integer(factor(df$g))
  m <- dnn(y ~ x + e(g, dim = 2), data = df, loss = "mse", epochs = 5L, verbose = FALSE, plot = FALSE)
  # characters were accepted at fit but rejected by predict()
  testthat::expect_equal(as.vector(predict(m, newdata = df)), as.vector(predict(m)), tolerance = 1e-5)
  i <- which(df$g == "d")
  sub <- df[i, ]
  sub$g <- droplevels(factor(sub$g))
  testthat::expect_equal(as.vector(predict(m, newdata = sub)), as.vector(predict(m))[i], tolerance = 1e-5)
  testthat::expect_equal(as.vector(conditionalEffects(m, data = sub)[[1]]$mean), as.vector(conditionalEffects(m, data = df[i, ])[[1]]$mean), tolerance = 1e-5)
  testthat::expect_error(predict(m, newdata = transform(df[1:3, ], g = "z")), "not seen during training")
  m2 <- continue_training(m, epochs = 1L, data = df[i, ], verbose = FALSE)
  testthat::expect_equal(as.vector(m2$data$Z), as.vector(m$data$Z)[i])
})


testthat::test_that("gaussian: the sd stays positive and is estimated, also when the mean fits fast", {
  testthat::skip_on_cran()
  skip_if_no_torch()

  set.seed(2)
  d <- data.frame(X1 = rnorm(500), Temp = rnorm(500))
  d$Y <- 3 * d$Temp + rnorm(500, sd = 0.1)
  for(seed in 1:3) {
    torch::torch_manual_seed(seed)
    m <- dnn(Y ~ X1 + Temp, data = d, loss = "gaussian", hidden = NULL, epochs = 40L, lr = 0.05, verbose = FALSE, plot = FALSE)
    testthat::expect_false(anyNA(m$losses$train_l))
    testthat::expect_true(m$loss$parameter_link() > 0 && m$loss$parameter_link() < 0.3)
  }
})


testthat::test_that("binomial with several responses: successes, then failures, trials per row and response", {
  testthat::skip_on_cran()
  skip_if_no_torch()
  set.seed(8)
  torch::torch_manual_seed(8L)
  n = 600
  x = rnorm(n)
  size = matrix(sample(2:12, n * 3, TRUE), n, 3)
  p = plogis(outer(x, c(1.5, -1.5, 0.5)))
  S = matrix(rbinom(n * 3, size, p), n, 3, dimnames = list(NULL, paste0("sp", 1:3)))
  Fl = size - S
  colnames(Fl) = paste0("f", 1:3)
  d = data.frame(x = x, S, Fl)
  m = dnn(cbind(sp1, sp2, sp3, f1, f2, f3) ~ x, data = d, loss = "binomial", optimizer = "adam", lr = 0.05, epochs = 40L, verbose = FALSE, plot = FALSE)
  pr = predict(m, type = "response")
  testthat::expect_equal(colnames(pr), paste0("sp", 1:3))
  # the slopes have opposite signs, so a fit that ignored the trials per response or mixed up the columns could not do this
  testthat::expect_true(all(diag(stats::cor(pr, p)) > 0.95))
  ll = sum(stats::dbinom(S, size, pr, log = TRUE))
  testthat::expect_equal(as.numeric(logLik(m)), ll, tolerance = 1e-3)
  testthat::expect_equal(as.vector(residuals(m) + fitted(m)), as.vector(S / size), tolerance = 1e-5)
  sim = drop(simulate(m))
  testthat::expect_true(all(abs(sim * size - round(sim * size)) < 1e-6))
  testthat::expect_equal(dim(drop(simulate(m, newdata = d[1:5, ], size = size[1:5, ]))), c(5L, 3L))
  testthat::expect_error(dnn(cbind(sp1, sp2, f1) ~ x, data = d, loss = "binomial", epochs = 1L, verbose = FALSE, plot = FALSE), "even number of columns")
})


testthat::test_that("permutation importance and metrics work for binomial models, one and several responses", {
  testthat::skip_on_cran()
  skip_if_no_torch()
  set.seed(11)
  n = 200
  d = data.frame(x = rnorm(n), z = rnorm(n))
  size = matrix(sample(3:8, n * 2, TRUE), n, 2)
  S = matrix(rbinom(n * 2, size, plogis(outer(d$x, c(1, -1)))), n, 2)
  d$s1 = S[, 1]
  d$s2 = S[, 2]
  d$f1 = size[, 1] - S[, 1]
  d$f2 = size[, 2] - S[, 2]
  m1 = dnn(cbind(s1, f1) ~ x + z, data = d, loss = "binomial", epochs = 2L, verbose = FALSE, plot = FALSE)
  testthat::expect_error(summary(m1, importance = "permutation", n_permute = 2L), NA)
  m2 = dnn(cbind(s1, s2, f1, f2) ~ x + z, data = d, loss = "binomial", epochs = 2L, validation = 0.2, metrics = c("auc", "accuracy"), verbose = FALSE, plot = FALSE)
  testthat::expect_error(summary(m2, importance = "permutation", n_permute = 2L), NA)
  testthat::expect_true(all(is.finite(m2$metrics$value)))
})

testthat::test_that("custom loss as nn_module: inverse link, trained parameters, weights; a function warns (#165)", {
  testthat::skip_on_cran()
  skip_if_no_torch()

  set.seed(1)
  torch::torch_manual_seed(1)
  d = data.frame(x = rnorm(300))
  d$y = rbinom(300, 1, plogis(2 * d$x))
  nll = function(pred, true) -(true * torch::nnf_logsigmoid(pred) + (1 - true) * torch::nnf_logsigmoid(-pred))
  fit = dnn(y ~ x, data = d, loss = nll, epochs = 5L, verbose = FALSE, plot = FALSE)
  testthat::expect_warning(p <- predict(fit, type = "response"), "no inverse link")
  testthat::expect_equal(p, suppressWarnings(predict(fit, type = "link")))
  testthat::expect_silent(predict(fit, type = "link"))

  bern = torch::nn_module(forward = function(pred, true) nll(pred, true), invlink = function(x) torch::torch_sigmoid(x),
                          link = function(x) torch::torch_logit(x))
  fit = dnn(y ~ x, data = d, loss = bern, epochs = 5L, verbose = FALSE, plot = FALSE)
  testthat::expect_equal(predict(fit, type = "response"), plogis(predict(fit, type = "link")), tolerance = 1e-5)
  testthat::expect_equal(fit$training_properties$baseloss, dnn(y ~ x, data = d, loss = "bernoulli", epochs = 1L, verbose = FALSE, plot = FALSE)$training_properties$baseloss, tolerance = 1e-5)

  gauss = torch::nn_module(
    initialize = function() self$log_sd = torch::nn_parameter(torch::torch_zeros(1L)),
    forward = function(pred, true, weights) -torch::distr_normal(pred, self$log_sd$exp())$log_prob(true) * weights,
    invlink = function(x) x)
  d$z = d$x + rnorm(300, sd = 3)
  testthat::expect_error(dnn(z ~ x, data = d, loss = gauss(), epochs = 1L, verbose = FALSE, plot = FALSE), "generator")
  fit = dnn(z ~ x, data = d, loss = gauss, weights = rep(1, 300), epochs = 30L, lr = 0.05, verbose = FALSE, plot = FALSE)
  testthat::expect_equal(exp(as.numeric(fit$loss$module$log_sd)), 3, tolerance = 0.15)
  f = tempfile(fileext = ".rds")
  saveRDS(fit, f)
  testthat::expect_equal(predict(readRDS(f)), predict(fit))
  unlink(f)

  fit = dnn(y ~ x, data = d, loss = nll, epochs = 2L, bootstrap = 2L, verbose = FALSE, plot = FALSE)
  n = 0
  withCallingHandlers(predict(fit, type = "response"), warning = function(w) {n <<- n + 1
    invokeRestart("muffleWarning")})
  testthat::expect_equal(n, 1)
})

testthat::test_that("NA cells with a custom loss that takes weights (function or module)", {
  testthat::skip_on_cran()
  skip_if_no_torch()

  set.seed(2)
  d = data.frame(x = rnorm(100))
  d$a = d$x + rnorm(100)
  d$b = d$x + rnorm(100)
  d$a[3] = NA
  f = function(pred, true, weights) (pred - true)^2 * weights
  g = torch::nn_module(forward = function(pred, true, weights) (pred - true)^2 * weights, invlink = function(x) x)
  for(loss in list(f, g)) {
    m = dnn(cbind(a, b) ~ x, data = d, loss = loss, weights = rep(1, 100), epochs = 2L, verbose = FALSE, plot = FALSE)
    testthat::expect_equal(nrow(suppressWarnings(predict(m))), 100)
  }
})
