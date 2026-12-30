# Each check compares cito against a closed form, a base-R fit or a simulated truth. Thresholds
# are mean + 5 SD of the ref_*() fixtures over seeds, measured by evaluating these same functions.

source("utils.R")
library(cito)

nll_of = function(loss, eta, y) as.numeric(loss$forward(torch::torch_tensor(as.matrix(eta)), loss$format_Y(y)))

set_parameter = function(loss, value) torch::with_no_grad(loss$parameter$copy_(torch::torch_tensor(value)))

lin_coef = function(m) {
  p = coef(m)$net_parameters
  c("(Intercept)" = p[[2]][1], setNames(p[[1]][1, ], colnames(m$data$X)))
}

# the reference uses cito's link sigmoid(1.7012 x), so only the Monte Carlo error of 200 x 100 draws is left
ref_mvp = function(seed) {
  torch::torch_manual_seed(seed)
  y = cbind(c(1, 1, 0, 0), c(1, 0, 1, 0))
  eta = cbind(c(0, 0.5, -0.3, 1), c(0, -0.4, 0.8, 0.2))
  l = cito:::get_loss("mvp", y, NULL)
  set_parameter(l, matrix(c(1, 1), 2, 1))
  joint = function(i, lambda) integrate(function(z) sapply(z, function(zz) prod(dbinom(y[i, ], 1, plogis(1.7012*(eta[i, ] + lambda*zz))))*dnorm(zz)), -Inf, Inf)$value
  list(p_cito = rowMeans(replicate(200L, exp(-nll_of(l, eta, y)))),
       ref = sapply(1:4, joint, lambda = c(1, 1)),
       ref0 = sapply(1:4, joint, lambda = c(0, 0)))
}

ref_linear = function(seed) {
  set.seed(seed)
  torch::torch_manual_seed(seed)
  n = 200
  d = data.frame(x1 = rnorm(n), x2 = rnorm(n), x3 = rnorm(n))
  d$y = 0.6*d$x1 - 0.4*d$x2 + 0.3*d$x3 + rnorm(n, sd = 0.5)
  m = dnn(y ~ ., data = d, hidden = NULL, epochs = 50L, ce = FALSE, verbose = FALSE, plot = FALSE)
  ref = coef(lm(y ~ ., data = d))
  list(m = m, diff = max(abs(lin_coef(m) - ref[names(lin_coef(m))])))
}

ref_poisson = function(seed) {
  set.seed(seed)
  torch::torch_manual_seed(seed)
  n = 500
  d = data.frame(x1 = rnorm(n), x2 = rnorm(n))
  d$y = rpois(n, exp(0.5 + 0.4*d$x1 - 0.3*d$x2))
  m = dnn(y ~ ., data = d, loss = "poisson", hidden = NULL, epochs = 50L, ce = FALSE, verbose = FALSE, plot = FALSE)
  ref = coef(glm(y ~ ., data = d, family = poisson))
  list(m = m, diff = max(abs(lin_coef(m) - ref[names(lin_coef(m))])))
}

# a correct linear model gives WLS = OLS in expectation, so the fixture is misspecified on purpose
ref_weighted = function(seed) {
  set.seed(seed)
  torch::torch_manual_seed(seed)
  n = 400
  d = data.frame(x = rnorm(n))
  d$y = ifelse(d$x < 0, 1, -0.5)*d$x + rnorm(n, sd = 0.3)
  w = ifelse(d$x < 0, 10, 1)
  w = w/mean(w)
  wmse = function(pred, true, weights) weights*(pred - true)^2
  m = dnn(y ~ x, data = d, loss = wmse, weights = w, hidden = NULL, epochs = 100L, ce = FALSE, verbose = FALSE, plot = FALSE)
  ref = coef(lm(y ~ x, data = d, weights = w))
  list(m = m, diff = max(abs(lin_coef(m) - ref)), gap = max(abs(ref - coef(lm(y ~ x, data = d)))))
}

ref_fe = function(seed) {
  set.seed(seed)
  torch::torch_manual_seed(seed)
  n = 1000
  d = data.frame(x1 = runif(n, -2, 2), temp = rnorm(n))
  f = 0.5 + 0.6*sin(2*d$x1)
  d$y = rpois(n, exp(f + 0.4*d$temp))
  m = dnn(y ~ x1 + fe(temp), data = d, loss = "poisson", hidden = c(20L, 20L), optimizer = "adam", lr = 0.01,
          epochs = 50L, ce = FALSE, verbose = FALSE, plot = FALSE)
  ref = coef(glm(y ~ temp + offset(f), data = d, family = poisson))[["temp"]]
  list(m = m, diff = abs(coef(m)$fixed_effects[1, 1] - ref))
}

# permutation loss increases 1.28, 1, 0.64, 0.32 and 0 for x1, x5, x3, x2 and x4: x2 enters only through x3
ref_xai = function(seed) {
  set.seed(seed)
  torch::torch_manual_seed(seed)
  n = 1000
  d = data.frame(x1 = rnorm(n), x2 = rnorm(n), x3 = rnorm(n), x4 = rnorm(n), x5 = rnorm(n))
  d$y = 0.8*d$x1 + 0.4*d$x3 + 0.4*d$x2*d$x3 + 0.5*d$x5^2 + rnorm(n, sd = 0.3)
  m = dnn(y ~ ., data = d, hidden = c(32L, 32L), optimizer = "adam", lr = 0.01, epochs = 50L, verbose = FALSE, plot = FALSE)
  slope = function(df) coef(lm(y ~ x, data = df))[[2]]
  curvature = function(df) coef(lm(y ~ I(x^2), data = df))[[2]]
  ce = conditionalEffects(m, interactions = TRUE)[[1]]$mean
  imp = summary(m, importance = "permutation", n_permute = 5L)$importance
  list(m = m,
       ce_x1 = abs(ce[1, 1] - 0.8),
       ce_x2x3 = abs(ce[2, 3] - 0.4),
       ale_x1 = abs(slope(ALE(m, variable = "x1", plot = FALSE)[[1]]$data) - 0.8),
       pdp_x1 = abs(slope(PDP(m, variable = "x1", plot = FALSE)[[1]]$data) - 0.8),
       ale_x5 = abs(curvature(ALE(m, variable = "x5", plot = FALSE)[[1]]$data) - 0.5),
       pdp_x5 = abs(curvature(PDP(m, variable = "x5", plot = FALSE)[[1]]$data) - 0.5),
       imp = setNames(imp[, 2], imp$variable))
}

# predictions are recorded after every epoch, before the validation loss of that epoch
ref_early = function(seed) {
  set.seed(seed)
  torch::torch_manual_seed(seed)
  n = 150
  d = data.frame(matrix(rnorm(5*n), n, 5))
  d$y = d$X1 + rnorm(n)
  hook = function() torch::as_array(torch::with_no_grad(model$net(torch::torch_tensor(model$data$X, device = device)))$cpu())
  m = dnn(y ~ ., data = d, hidden = c(100L, 100L), optimizer = "adam", lr = 0.01, validation = 0.3, epochs = 200L,
          early_stopping = 5L, hooks = list(hook), ce = FALSE, verbose = FALSE, plot = FALSE)
  list(m = m, last = max(which(!is.na(m$losses$train_l))), best = which.min(m$losses$valid_l))
}

ref_bootstrap_se = function(seed) {
  set.seed(seed)
  torch::torch_manual_seed(seed)
  n = 200
  d = data.frame(x1 = rnorm(n), x2 = rnorm(n))
  d$y = 0.5*d$x1 + 0.3*d$x2 + rnorm(n, sd = 0.7)
  m = dnn(y ~ ., data = d, hidden = NULL, epochs = 50L, bootstrap = 30L, verbose = FALSE, plot = FALSE)
  s = summary(m, adjust_se = FALSE)$ACE_coefmat
  list(m = m, ratio = s[grep("^x1", rownames(s)), "Std.Err"]/summary(lm(y ~ ., data = d))$coefficients["x1", "Std. Error"])
}


testthat::test_that("likelihoods agree with the d*() densities, with dispersion parameters off their initial values", {
  skip_if_no_torch()
  set.seed(1)
  eta = c(-2, -0.5, 0.3, 1.5, 3)

  y = c(-1.2, 0.4, 2.5, 0.1, 3.3)
  l = cito:::get_loss("gaussian", y, NULL)
  set_parameter(l, matrix(log(expm1(0.7 - 1e-4)), 1))
  testthat::expect_lt(max(abs(nll_of(l, eta, y) + dnorm(y, eta, 0.7, log = TRUE))), 1e-4)

  y = rpois(5, exp(eta))
  l = cito:::get_loss("poisson", y, NULL)
  testthat::expect_lt(max(abs(nll_of(l, eta, y) + dpois(y, exp(eta), log = TRUE))), 1e-4)

  y = c(1, 0, 0, 1, 1)
  l = cito:::get_loss("bernoulli", y, NULL)
  testthat::expect_lt(max(abs(nll_of(l, eta, y) + dbinom(y, 1, plogis(eta), log = TRUE))), 1e-4)

  y = cbind(c(3, 0, 5, 9, 10), c(7, 4, 5, 2, 0))
  l = cito:::get_loss("binomial", y, NULL)
  testthat::expect_lt(max(abs(nll_of(l, eta, y) + dbinom(y[, 1], rowSums(y), plogis(eta), log = TRUE))), 1e-4)

  # the probit link is the logistic approximation sigmoid(1.7012 x), max error 0.0095 on the probability
  l = cito:::get_loss(stats::binomial("probit"), rep(1, 5), NULL)
  testthat::expect_lt(max(abs(exp(-nll_of(l, eta, rep(1, 5))) - pnorm(eta))), 0.01)

  y = c(0, 1, 3, 7, 40)
  for(theta in c(0.2, 5)) {
    l = cito:::get_loss("nbinom", y, NULL)
    set_parameter(l, log(expm1(1/theta - 1e-4)))
    testthat::expect_equal(l$parameter_link(), theta, tolerance = 1e-5)
    testthat::expect_lt(max(abs(nll_of(l, eta, y) + dnbinom(y, size = theta, mu = exp(eta), log = TRUE))), 1e-3, label = paste("nbinom, theta", theta))
  }

  y = matrix(c(3, 0, 5, 9, 2, 1, 4, 0, 2, 6, 0, 7, 1, 3, 3), 5, 3)
  eta_m = matrix(c(eta, -eta, rep(0.5, 5)), 5, 3)
  l = cito:::get_loss("multinomial", y, NULL)
  ref = sapply(1:5, function(i) dmultinom(y[i, ], prob = exp(eta_m[i, ])/sum(exp(eta_m[i, ])), log = TRUE))
  testthat::expect_lt(max(abs(nll_of(l, eta_m, y) + ref)), 1e-4)
})


testthat::test_that("mvp matches the probability integrated over the latent factor", {
  skip_if_no_torch()
  # mean + 5 SD over 100 seeds: 0.0076
  r = ref_mvp(1)
  testthat::expect_lt(max(abs(r$p_cito - r$ref)), 0.008)
  # the check must be able to see a missing correlation
  testthat::expect_gt(max(abs(r$ref0 - r$ref)), 5*0.008)
})


testthat::test_that("dnn(hidden = NULL) recovers lm() and glm(poisson) coefficients", {
  testthat::skip_on_cran()
  skip_if_no_torch()
  # mean + 5 SD over 100 seeds: 0.0031 and 0.0071
  r = ref_linear(1)
  expect_fitted(r$m, below_baseline = TRUE)
  testthat::expect_lt(r$diff, 0.004)
  r = ref_poisson(1)
  expect_fitted(r$m, below_baseline = TRUE)
  testthat::expect_lt(r$diff, 0.008)
})


testthat::test_that("a weighted custom loss recovers lm(weights =) where weighting matters", {
  testthat::skip_on_cran()
  skip_if_no_torch()
  # mean + 5 SD over 100 seeds: 0.0032, the WLS-OLS gap was never below 0.35
  r = ref_weighted(1)
  expect_fitted(r$m, below_baseline = TRUE)
  testthat::expect_lt(r$diff, 0.004)
  testthat::expect_gt(r$gap, 5*0.004)
})


testthat::test_that("fe() with a log link next to a nonlinear part agrees with glm() given the true offset", {
  testthat::skip_on_cran()
  skip_if_no_torch()
  # mean + 5 SD over 100 seeds: 0.021
  r = ref_fe(1)
  expect_fitted(r$m, below_baseline = TRUE)
  testthat::expect_lt(r$diff, 0.025)
})


testthat::test_that("xAI recovers a known slope, a known curvature, a known interaction and the importance ranking", {
  testthat::skip_on_cran()
  skip_if_no_torch()
  # provisional, mean + 5 SD over 30 seeds: 0.150 slopes, 0.212 interaction, 0.069 curvature, 0.017 x4/x1
  r = ref_xai(1)
  expect_fitted(r$m, below_baseline = TRUE)
  testthat::expect_lt(r$ce_x1, 0.16)
  testthat::expect_lt(r$ale_x1, 0.16)
  testthat::expect_lt(r$pdp_x1, 0.16)
  testthat::expect_lt(r$ce_x2x3, 0.22)
  testthat::expect_lt(r$ale_x5, 0.07)
  testthat::expect_lt(r$pdp_x5, 0.07)
  # x5 is left out of the ranking: its gap to x1 is within the seed spread
  testthat::expect_equal(setdiff(names(sort(r$imp, decreasing = TRUE)), "x5"), c("x1", "x3", "x2", "x4"))
  testthat::expect_lt(r$imp[["x4"]]/r$imp[["x1"]], 0.018)
})


testthat::test_that("early stopping stops early_stopping epochs after the best validation loss, and 'best' restores that epoch", {
  testthat::skip_on_cran()
  skip_if_no_torch()
  r = ref_early(1)
  expect_fitted(r$m)
  testthat::expect_lt(r$last, 200L)
  testthat::expect_equal(r$last, r$best + 5L)
  preds = r$m$hooks_result
  testthat::expect_length(preds, r$last)
  testthat::expect_gt(max(abs(preds[[r$last]] - preds[[r$best]])), 1e-3)
  m = r$m
  testthat::expect_equal(m$use_model_epoch, "best")
  testthat::expect_equal(as.vector(predict(m)), as.vector(preds[[r$best]]), tolerance = 1e-6)
  m$use_model_epoch = "last"
  testthat::expect_equal(as.vector(predict(m)), as.vector(preds[[r$last]]), tolerance = 1e-6)
  m$use_model_epoch = "best"
  testthat::expect_equal(as.vector(predict(m)), as.vector(preds[[r$best]]), tolerance = 1e-6)
  # the stopping rule still holds after one more epoch, so the best epoch stays in use; without it the last one is used
  testthat::expect_equal(continue_training(r$m, epochs = 1L, verbose = FALSE)$use_model_epoch, "best")
  testthat::expect_equal(continue_training(r$m, epochs = 1L, changed_params = list(early_stopping = Inf), verbose = FALSE)$use_model_epoch, "last")
})


testthat::test_that("switching use_model_epoch back to 'last' restores the last epoch", {
  testthat::skip_on_cran()
  skip_if_no_torch()
  r = ref_early(1)
  m = r$m
  m$use_model_epoch = "best"
  .n = predict(m)
  m$use_model_epoch = "last"
  testthat::expect_equal(as.vector(predict(m)), as.vector(r$m$hooks_result[[r$last]]), tolerance = 1e-6)
})


testthat::test_that("bootstrap SE of a linear effect is close to the lm() SE", {
  testthat::skip_on_cran()
  skip_if_not_extended()
  skip_if_no_torch()
  r = ref_bootstrap_se(1)
  expect_fitted(r$m, below_baseline = TRUE)
  # over 270 seeds on sb1: mean 0.983, SD 0.148, range 0.670 to 1.395
  testthat::expect_gt(r$ratio, 0.6)
  testthat::expect_lt(r$ratio, 1.6)
})


testthat::test_that("saveRDS/readRDS keeps the predictions of dnn, bootstrapped dnn and mmn", {
  testthat::skip_on_cran()
  skip_if_no_torch()
  set.seed(1)
  torch::torch_manual_seed(1)
  n = 60
  d = data.frame(x1 = rnorm(n), x2 = rnorm(n), g = factor(sample(letters[1:3], n, TRUE)))
  d$y = d$x1 - d$x2 + rnorm(n, sd = 0.5)
  sh = cito:::simulate_shapes(n = n, size = 12, channels = 1)
  arch = create_architecture(conv(4), maxPool(), linear(6))
  models = list(
    dnn = dnn(y ~ x1 + x2 + e(g), data = d, epochs = 5L, verbose = FALSE, plot = FALSE),
    boot = dnn(y ~ x1 + x2, data = d, epochs = 5L, bootstrap = 3L, verbose = FALSE, plot = FALSE),
    mmn = mmn(y ~ dnn(~ x1 + x2, data = d) + cnn(X = img, architecture = arch),
              dataList = list(y = d$y, d = d, img = sh$data), epochs = 5L, verbose = FALSE, plot = FALSE))
  f = tempfile(fileext = ".rds")
  on.exit(unlink(f))
  for(nm in names(models)) {
    expect_fitted(models[[nm]])
    p = predict(models[[nm]])
    saveRDS(models[[nm]], f)
    testthat::expect_identical(predict(readRDS(f)), p, label = nm)
  }
})
