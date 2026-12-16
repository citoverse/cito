source("utils.R")
library(cito)

fit_linear = function(d, ...) {
  dnn(y ~ ., data = d, hidden = NULL, loss = "mse", batchsize = nrow(d), epochs = 300L, ce = FALSE,
      verbose = FALSE, plot = FALSE, ...)
}

orthonormal_data = function(n = 200) {
  set.seed(1)
  Q = qr.Q(qr(scale(matrix(rnorm(n*4), n, 4), scale = FALSE))) * sqrt(n)
  y = Q %*% c(1, 0.05, -0.5, 0) + rnorm(n, sd = 0.2)
  data.frame(y = y - mean(y), Q)
}

lasso_solution = function(d, lambda1) {
  z = crossprod(as.matrix(d[, -1]), d$y) / nrow(d)
  as.numeric(sign(z) * pmax(abs(z) - lambda1 / 2, 0))
}

testthat::test_that("ridge (alpha = 1) under sgd matches the closed form", {
  skip_if_no_torch()
  skip_on_cran()
  set.seed(1)
  torch::torch_manual_seed(1)
  n = 200
  X = matrix(rnorm(n*3), n, 3)
  d = data.frame(y = 1 + X %*% c(1, -0.5, 0.2) + rnorm(n, sd = 0.5), X)
  m = fit_linear(d, optimizer = "sgd", lr = 0.1, lambda = 0.1, alpha = 1)
  Xc = scale(X, scale = FALSE)
  # mean squared error + lambda ||w||^2, intercept unpenalized
  ref = solve(crossprod(Xc)/n + 0.1 * diag(3), crossprod(Xc, d$y - mean(d$y))/n)
  testthat::expect_equal(as.numeric(coef(m)[[1]]$l_1.weight), as.numeric(ref), tolerance = 1e-4)
})

testthat::test_that("lasso (alpha = 0) under sgd matches soft-thresholding and gives exact zeros", {
  skip_if_no_torch()
  skip_on_cran()
  d = orthonormal_data()
  torch::torch_manual_seed(1)
  m = fit_linear(d, optimizer = "sgd", lr = 0.1, lambda = 0.2, alpha = 0)
  w = as.numeric(coef(m)[[1]]$l_1.weight)
  testthat::expect_equal(w, lasso_solution(d, 0.2), tolerance = 1e-4)
  testthat::expect_equal(sum(w == 0), 2)
})

testthat::test_that("lasso under adam, sgd with momentum and amsgrad lands at the lasso solution", {
  skip_if_no_torch()
  skip_on_cran()
  d = orthonormal_data()
  ref = lasso_solution(d, 0.2)
  for(o in list("adam", config_optimizer("adam", amsgrad = TRUE), config_optimizer("sgd", momentum = 0.9))) {
    torch::torch_manual_seed(1)
    w = as.numeric(coef(fit_linear(d, optimizer = o, lr = 0.01, lambda = 0.2, alpha = 0))[[1]]$l_1.weight)
    testthat::expect_lt(max(abs(w - ref)), 1e-3)
    testthat::expect_equal(w[ref == 0], c(0, 0))
  }
})

testthat::test_that("continue_training() keeps the adam lasso at its solution", {
  skip_if_no_torch()
  skip_on_cran()
  d = orthonormal_data()
  torch::torch_manual_seed(1)
  m = dnn(y ~ ., data = d, hidden = NULL, loss = "mse", batchsize = nrow(d), epochs = 50L, ce = FALSE,
          optimizer = "adam", lr = 0.01, lambda = 0.2, alpha = 0, verbose = FALSE, plot = FALSE)
  m = continue_training(m, epochs = 250L, verbose = FALSE)
  testthat::expect_lt(max(abs(as.numeric(coef(m)[[1]]$l_1.weight) - lasso_solution(d, 0.2))), 1e-3)
})

embedding_data = function(n = 300) {
  set.seed(1)
  d = data.frame(X1 = rnorm(n), G = factor(sample(letters[1:10], n, TRUE)))
  d$Y = d$X1 + rnorm(10)[as.integer(d$G)] + rnorm(n, sd = 0.3)
  d
}

testthat::test_that("e(lambda) shrinks only its own embedding, in dnn() and mmn()", {
  skip_if_no_torch()
  skip_on_cran()
  d = embedding_data()
  norms = function(l) {
    set.seed(42)
    torch::torch_manual_seed(42)
    m = dnn(as.formula(sprintf("Y ~ X1 + e(G, dim = 2, lambda = %g, alpha = 1)", l)), data = d, loss = "mse",
            epochs = 60L, ce = FALSE, verbose = FALSE, plot = FALSE)
    sapply(coef(m)[[1]][c("e_1.weight", "l_1.weight", "l_3.weight")], function(w) sum(w^2))
  }
  r = norms(5) / norms(0)
  testthat::expect_lt(r[[1]], 0.01)
  testthat::expect_true(all(r[-1] > 0.5 & r[-1] < 2))

  mmn_fit = function(l) {
    set.seed(42)
    torch::torch_manual_seed(42)
    mmn(as.formula(sprintf("Y ~ dnn(~ X1 + e(G, dim = 2, lambda = %g, alpha = 1), data = tab)", l)),
        dataList = list(Y = matrix(d$Y), tab = d[, c("X1", "G")]), loss = "mse", epochs = 60L, verbose = FALSE, plot = FALSE)
  }
  e_norm = function(m) sum(as.matrix(m$net$subModules[[1]]$e_1$weight)^2)
  testthat::expect_lt(e_norm(mmn_fit(5)) / e_norm(mmn_fit(0)), 0.01)
})

testthat::test_that("weights that are not trained are not penalized", {
  skip_if_no_torch()
  skip_on_cran()
  d = embedding_data()
  W = matrix(1:20/10, 10, 2)
  torch::torch_manual_seed(42)
  m = dnn(Y ~ X1 + e(G, weights = matrix(1:20/10, 10, 2), train = FALSE, lambda = 1, alpha = 0), data = d, loss = "mse",
          lambda = 1, alpha = 0.5, epochs = 20L, ce = FALSE, verbose = FALSE, plot = FALSE)
  testthat::expect_equal(unname(coef(m)[[1]]$e_1.weight), W, tolerance = 1e-6)
})

set_parameter = function(loss, value) torch::with_no_grad(loss$parameter$copy_(torch::torch_tensor(value)))

testthat::test_that("simulations have the moments of the response distribution", {
  testthat::skip_on_cran()
  skip_if_no_torch()
  set.seed(1)
  N = 20000
  within = function(x, target, se) testthat::expect_lt(abs(x - target), 4 * se)

  # theta per column: it used to be recycled down the rows
  l = cito:::get_loss("nbinom", matrix(rpois(20, 5), 10, 2), NULL)
  theta = c(0.5, 50)
  set_parameter(l, log(expm1(1/theta - 1e-4)))
  s = l$simulate(matrix(10, N, 2))
  for(j in 1:2) within(mean(s[, j]), 10, sqrt((10 + 100/theta[j]) / N))
  testthat::expect_equal(apply(s, 2, var), 10 + 100/theta, tolerance = 0.1)

  l = cito:::get_loss("gaussian", matrix(rnorm(20), 10, 2), NULL)
  set_parameter(l, matrix(log(expm1(c(0.5, 3) - 1e-4)), 1))
  s = l$simulate(matrix(c(1, -2), N, 2, byrow = TRUE))
  for(j in 1:2) within(mean(s[, j]), c(1, -2)[j], c(0.5, 3)[j] / sqrt(N))
  testthat::expect_equal(apply(s, 2, sd), c(0.5, 3), tolerance = 0.03)

  s = cito:::get_loss("poisson", rpois(10, 3), NULL)$simulate(matrix(3, N))
  within(mean(s), 3, sqrt(3/N))
  testthat::expect_equal(var(s[, 1]), 3, tolerance = 0.05)

  s = cito:::get_loss("bernoulli", rbinom(10, 1, 0.5), NULL)$simulate(matrix(0.3, N))
  within(mean(s), 0.3, sqrt(0.21/N))

  # binomial on the scale of proportions
  s = cito:::get_loss("binomial", cbind(1:3, 3:1), NULL)$simulate(matrix(0.3, N), size = rep(c(1, 10), N/2))
  testthat::expect_equal(c(var(s[c(TRUE, FALSE)]), var(s[c(FALSE, TRUE)])), c(0.21, 0.021), tolerance = 0.05)
})

poisson_fit = function(n = 400) {
  set.seed(1)
  x = runif(n, -1, 1)
  d = data.frame(x = x, y = rpois(n, exp(1 + x)))
  torch::torch_manual_seed(1)
  list(d = d, m = dnn(y ~ x, data = d, loss = "poisson", epochs = 50L, verbose = FALSE, plot = FALSE))
}

gaussian_data = function(n) {
  d = data.frame(x = runif(n, -1, 1))
  d$y = sin(2 * d$x) + rnorm(n, sd = 0.5)
  d
}

testthat::test_that("logLik(), fitted(), residuals() and simulate() of a fitted dnn", {
  skip_if_no_torch()
  skip_on_cran()
  f = poisson_fit()
  mu = fitted(f$m)
  testthat::expect_equal(unname(mu), unname(predict(f$m, type = "response")[, 1]))
  ll = logLik(f$m)
  testthat::expect_equal(as.numeric(ll), sum(dpois(f$d$y, mu, log = TRUE)), tolerance = 1e-5)
  testthat::expect_equal(attr(ll, "nobs"), 400)
  testthat::expect_true(is.na(attr(ll, "df")))
  testthat::expect_equal(unname(residuals(f$m)), f$d$y - unname(mu), tolerance = 1e-6)
  testthat::expect_equal(unname(residuals(f$m, type = "pearson")), (f$d$y - unname(mu)) / sqrt(unname(mu)), tolerance = 1e-6)
  sims = simulate(f$m, nsim = 200, seed = 1)
  testthat::expect_equal(dim(sims), c(400L, 200L))
  testthat::expect_lt(abs(mean(sims) - mean(mu)), 4 * sqrt(mean(mu) / length(sims)))
  testthat::expect_equal(simulate(f$m, nsim = 2, seed = 3), simulate(f$m, nsim = 2, seed = 3))

  set.seed(2)
  d = gaussian_data(300)
  torch::torch_manual_seed(2)
  g = dnn(y ~ x, data = d, loss = "gaussian", epochs = 30L, verbose = FALSE, plot = FALSE)
  testthat::expect_equal(as.numeric(logLik(g)), sum(dnorm(d$y, fitted(g), g$loss$parameter_link(), log = TRUE)), tolerance = 1e-5)
  testthat::expect_equal(unname(residuals(g, "pearson")), unname(d$y - fitted(g)) / g$loss$parameter_link(), tolerance = 1e-5)

  set.seed(3)
  size = sample(1:10, 200, TRUE)
  db = data.frame(x = runif(200))
  s = rbinom(200, size, plogis(db$x))
  torch::torch_manual_seed(3)
  b = dnn(X = as.matrix(db), Y = cbind(succ = s, fail = size - s), loss = "binomial", epochs = 20L, verbose = FALSE, plot = FALSE)
  p = fitted(b)
  testthat::expect_equal(unname(residuals(b, "pearson")), unname((s/size - p) / sqrt(p * (1 - p) / size)), tolerance = 1e-5)
  testthat::expect_equal(as.numeric(logLik(b)), sum(dbinom(s, size, p, log = TRUE)), tolerance = 1e-4)
  testthat::expect_error(simulate(b, newdata = db), "number of trials")

  m = dnn(y ~ x, data = d, loss = "mse", epochs = 2L, verbose = FALSE, plot = FALSE)
  testthat::expect_error(logLik(m), "likelihood")
  testthat::expect_error(simulate(m), "likelihood")
  testthat::expect_error(residuals(m, "pearson"), "likelihood")
  testthat::expect_equal(unname(residuals(m)), unname(d$y - fitted(m)), tolerance = 1e-6)

  m = dnn(Species ~ ., data = iris, loss = "cross-entropy", epochs = 2L, verbose = FALSE, plot = FALSE)
  r = residuals(m)
  testthat::expect_equal(unname(rowSums(r)), rep(0, 150), tolerance = 1e-5)
  testthat::expect_equal(unname(r[cbind(1:150, as.integer(iris$Species))]), unname(1 - fitted(m)[cbind(1:150, as.integer(iris$Species))]))
})

testthat::test_that("prediction intervals cover at their level, confidence intervals are replicate quantiles", {
  skip_if_no_torch()
  skip_on_cran()
  set.seed(1)
  d = gaussian_data(400)
  new = gaussian_data(2000)
  torch::torch_manual_seed(1)
  g = dnn(y ~ x, data = d, loss = "gaussian", epochs = 100L, verbose = FALSE, plot = FALSE)
  pi = predict(g, new, interval = "prediction")
  testthat::expect_equal(colnames(pi), c("fit", "lwr", "upr"))
  # binomial sd of the coverage at n = 2000 is 0.005
  coverage = mean(new$y >= pi[, "lwr"] & new$y <= pi[, "upr"])
  testthat::expect_gt(coverage, 0.93)
  testthat::expect_lt(coverage, 0.97)

  f = poisson_fit()
  newp = data.frame(x = runif(2000, -1, 1))
  newp$y = rpois(2000, exp(1 + newp$x))
  pp = predict(f$m, newp, interval = "prediction")
  # discrete: the exact quantiles cover at least the level
  coverage = mean(newp$y >= pp[, "lwr"] & newp$y <= pp[, "upr"])
  testthat::expect_gt(coverage, 0.94)
  testthat::expect_lt(coverage, 0.99)

  testthat::expect_error(predict(g, new, interval = "confidence"), "bootstrap")
  m = dnn(y ~ x, data = d, loss = "mse", epochs = 2L, verbose = FALSE, plot = FALSE)
  testthat::expect_error(predict(m, new, interval = "prediction"), "likelihood")

  torch::torch_manual_seed(1)
  b = dnn(y ~ x, data = d, loss = "gaussian", epochs = 30L, verbose = FALSE, plot = FALSE, bootstrap = 3L)
  r = predict(b, new, type = "response", reduce = "none")[, , 1]
  testthat::expect_warning(ci <- predict(b, new, interval = "confidence", level = 0.9), "20")
  testthat::expect_equal(unname(ci[, "lwr"]), unname(apply(r, 2, quantile, 0.05)))
  testthat::expect_equal(unname(ci[, "fit"]), unname(colMeans(r)))
  pb = predict(b, new, interval = "prediction")
  coverage = mean(new$y >= pb[, "lwr"] & new$y <= pb[, "upr"])
  testthat::expect_gt(coverage, 0.93)
  testthat::expect_lt(coverage, 0.98)
  testthat::expect_equal(dim(simulate(b, nsim = 4)), c(400L, 4L))
})

prox_step = function(optimizer, w, G, lambda1) {
  optimizer$zero_grad()
  torch::torch_sum(w * G)$backward()
  optimizer$step()
  cito:::penalty_prox(list(list(params = list(w), lambda = lambda1, alpha = 0)), optimizer)
  as.matrix(w$detach())
}

testthat::test_that("the adam L1 threshold is lr * lambda / (sqrt(v_hat) + eps), and lr * lambda where v = 0", {
  testthat::skip_on_cran()
  skip_if_no_torch()
  w0 = matrix(c(1, -2, 0.5, 3), 2)
  g = matrix(c(0.4, -1, 0, 2), 2)
  w = torch::torch_tensor(w0, requires_grad = TRUE)
  o = torch::optim_adam(list(w), lr = 0.1)
  # first adam step: m_hat = g and sqrt(v_hat) = |g|, so the step is lr * g / (|g| + eps)
  w1 = w0 - 0.1 * g / (abs(g) + 1e-8)
  tau = ifelse(g == 0, 0.1 * 0.5, 0.1 * 0.5 / (abs(g) + 1e-8))
  testthat::expect_equal(prox_step(o, w, torch::torch_tensor(g), 0.5), sign(w1) * pmax(abs(w1) - tau, 0), tolerance = 1e-6)
})

testthat::test_that("the sgd momentum L1 threshold follows the momentum buffer from its first step", {
  testthat::skip_on_cran()
  skip_if_no_torch()
  w0 = matrix(c(5, -4, 3, 6), 2)
  g = matrix(c(0.3, -0.2, 0.1, 0.5), 2)
  for(cfg in list(list(momentum = 0.9, dampening = 0.3, nesterov = FALSE), list(momentum = 0.9, dampening = 0, nesterov = TRUE))) {
    w = torch::torch_tensor(w0, requires_grad = TRUE)
    o = do.call(torch::optim_sgd, c(list(list(w), lr = 0.1), cfg))
    ref = w0
    buf = NULL
    for(t in 1:4) {
      # gradient and unit penalty pass through the same buffer recursion as in optim_sgd
      buf = if(is.null(buf)) cbind(g = c(g), u = 1) else 0.9 * buf + (1 - cfg$dampening) * cbind(g = c(g), u = 1)
      d = if(cfg$nesterov) cbind(g = c(g), u = 1) + 0.9 * buf else buf
      ref = ref - 0.1 * matrix(d[, "g"], 2)
      ref = sign(ref) * pmax(abs(ref) - 0.1 * 0.2 * d[1, "u"], 0)
      testthat::expect_equal(prox_step(o, w, torch::torch_tensor(g), 0.2), ref, tolerance = 1e-6)
    }
  }
})

testthat::test_that("lasso under sgd with nesterov and under minibatches lands at the lasso solution", {
  skip_if_no_torch()
  skip_on_cran()
  d = orthonormal_data()
  ref = lasso_solution(d, 0.2)
  torch::torch_manual_seed(1)
  w = as.numeric(coef(fit_linear(d, optimizer = config_optimizer("sgd", momentum = 0.9, nesterov = TRUE), lr = 0.01, lambda = 0.2, alpha = 0))[[1]]$l_1.weight)
  testthat::expect_lt(max(abs(w - ref)), 1e-3)
  testthat::expect_equal(w[ref == 0], c(0, 0))
  torch::torch_manual_seed(1)
  m = dnn(y ~ ., data = d, hidden = NULL, loss = "mse", batchsize = 20L, epochs = 100L, ce = FALSE, optimizer = "sgd",
          lr = 0.01, lambda = 0.2, alpha = 0, verbose = FALSE, plot = FALSE)
  testthat::expect_lt(max(abs(as.numeric(coef(m)[[1]]$l_1.weight) - ref)), 0.02)
})

testthat::test_that("the global lambda does not penalize embeddings", {
  skip_if_no_torch()
  skip_on_cran()
  torch::torch_manual_seed(1)
  m = dnn(Y ~ X1 + e(G, dim = 2), data = embedding_data(), loss = "mse", lambda = 0.1, alpha = 0.5, epochs = 1L,
          ce = FALSE, verbose = FALSE, plot = FALSE)
  m = cito:::check_model(m)
  g = cito:::penalty_groups(m, m$net$parameters)
  testthat::expect_length(g, 1)
  testthat::expect_false("e_1.weight" %in% g[[1]]$names)
  testthat::expect_true("l_1.weight" %in% names(g[[1]]$params))
})

testthat::test_that("nbinom logLik() and simulate() of a fitted model use the fitted dispersion", {
  skip_if_no_torch()
  skip_on_cran()
  set.seed(1)
  d = data.frame(x = runif(300, -1, 1))
  d$y = rnbinom(300, size = 2, mu = exp(1 + d$x))
  torch::torch_manual_seed(1)
  m = dnn(y ~ x, data = d, loss = "nbinom", epochs = 30L, verbose = FALSE, plot = FALSE)
  theta = m$loss$parameter_link()
  testthat::expect_equal(as.numeric(logLik(m)), sum(dnbinom(d$y, size = theta, mu = fitted(m), log = TRUE)), tolerance = 1e-4)
  s = simulate(m, nsim = 400, seed = 1)
  testthat::expect_equal(mean(apply(s, 1, var) / (fitted(m) + fitted(m)^2 / theta)), 1, tolerance = 0.1)
})

testthat::test_that("residuals(), fitted(), logLik() and simulate() leave out the validation rows", {
  skip_if_no_torch()
  skip_on_cran()
  f = poisson_fit()
  torch::torch_manual_seed(1)
  m = dnn(y ~ x, data = f$d, loss = "poisson", epochs = 20L, validation = 0.25, verbose = FALSE, plot = FALSE)
  train = setdiff(1:400, m$data$validation)
  mu = fitted(m)
  testthat::expect_equal(unname(mu), unname(predict(m, type = "response")[train, 1]))
  testthat::expect_equal(attr(logLik(m), "nobs"), 300)
  testthat::expect_equal(as.numeric(logLik(m)), sum(dpois(f$d$y[train], mu, log = TRUE)), tolerance = 1e-5)
  testthat::expect_equal(unname(residuals(m)), f$d$y[train] - unname(mu), tolerance = 1e-6)
  testthat::expect_equal(dim(simulate(m, nsim = 2)), c(300L, 2L))
})

testthat::test_that("bootstrapped models: newdata = NULL is the training data, fitted/residuals/logLik stop, few replicates warn", {
  skip_if_no_torch()
  skip_on_cran()
  f = poisson_fit()
  torch::torch_manual_seed(1)
  b = dnn(y ~ x, data = f$d, loss = "poisson", epochs = 10L, verbose = FALSE, plot = FALSE, bootstrap = 3L)
  testthat::expect_warning(ci0 <- predict(b, interval = "confidence"), "20")
  testthat::expect_warning(ci1 <- predict(b, f$d, interval = "confidence"), "20")
  testthat::expect_equal(ci0, ci1)
  set.seed(1)
  p0 = predict(b, interval = "prediction")
  set.seed(1)
  testthat::expect_equal(p0, predict(b, f$d, interval = "prediction"))
  testthat::expect_true(all(p0[, c("lwr", "upr")] == round(p0[, c("lwr", "upr")])))
  testthat::expect_equal(simulate(b, nsim = 3, seed = 1), simulate(b, nsim = 3, seed = 1, newdata = f$d))
  testthat::expect_error(fitted(b), "bootstrapped")
  testthat::expect_error(residuals(b), "bootstrapped")
  testthat::expect_error(logLik(b), "bootstrapped")
})
