source("utils.R")
library(cito)
set.seed(42)

X = matrix(runif(3*50), 50, 3)
Y = matrix(rbinom(2*50, 1, 0.5), 50, 2)
data = data.frame(Y = Y, X, Cat = as.factor(rep(1:5, 10)))

#### Test scenarios ####
# Architecture
scenarios =
  list(
    list(device = "cpu", formula = stats::as.formula("cbind(Y.1, Y.2) ~ X1+X2+X3+e(Cat)"), plot=FALSE, verbose = FALSE, data = data, loss = stats::binomial(), epochs = 1L, hidden = NULL),
    list(device = "cpu", formula = stats::as.formula("cbind(Y.1, Y.2) ~ X1+X2+X3+e(Cat)"), plot=FALSE, verbose = FALSE, data = data, loss = stats::binomial(), epochs = 1L, hidden = c(2L, 5L)),
    list(device = "cpu", formula = stats::as.formula("cbind(Y.1, Y.2) ~ X1+X2+X3+e(Cat)"), plot=FALSE, verbose = FALSE, data = data, loss = stats::binomial(), epochs = 1L, hidden = c(9, 1L, 3L)),
    list(device = "cpu", formula = stats::as.formula("cbind(Y.1, Y.2) ~ X1+X2+X3+e(Cat)"), plot=FALSE, verbose = FALSE, data = data, loss = stats::binomial(), epochs = 1L, hidden = c(9, 1L), activation = c("relu", "tanh")),
    list(device = "cpu", formula = stats::as.formula("cbind(Y.1, Y.2) ~ X1+X2+X3+e(Cat)"), plot=FALSE, verbose = FALSE, data = data, loss = stats::binomial(), epochs = 1L, hidden = c(9, 1L), activation = c("leaky_relu", "tanh")),
    list(device = "cpu", formula = stats::as.formula("cbind(Y.1, Y.2) ~ X1+X2+X3+e(Cat)"), plot=FALSE, verbose = FALSE, data = data, loss = stats::binomial(), epochs = 1L, hidden = c(9, 1L), activation = c("leaky_relu", "tanh"), bias=FALSE),
    list(device = "cpu", formula = stats::as.formula("cbind(Y.1, Y.2) ~ X1+X2+X3+e(Cat)"), plot=FALSE, verbose = FALSE, data = data, loss = stats::binomial(), epochs = 1L, hidden = c(9, 1L), activation = c("leaky_relu", "tanh"), bias=c(TRUE, FALSE))
)

testthat::test_that("DNN architecture", {
  testthat::skip_on_cran()
  skip_if_no_torch()
  for(i in 1:length(scenarios)) {
    .n = wrap_dnn(scenarios[[i]])
  }

  if(  torch::cuda_is_available() ) {
    for(i in 1:length(scenarios)) {
      sc = scenarios[[i]]
      sc$device = "cuda"
      .n = wrap_dnn(sc)
    }
  }

  if(  torch::backends_mps_is_available() ) {
    for(i in 1:length(scenarios)) {
      sc = scenarios[[i]]
      sc$device = "mps"
      .n = wrap_dnn(sc)
    }
  }

})

testthat::test_that("DNN save and reload", {
  testthat::skip_on_cran()
  skip_if_no_torch()

  set.seed(222)
  torch::torch_manual_seed(222)
  validation_set = sample(c(1:nrow(iris_s)),25)
  nn.fit = dnn(Sepal.Length~., data = iris_s[-validation_set,], epochs = 5L, verbose = FALSE, plot = FALSE)
  expect_fitted(nn.fit)
  f = tempfile(fileext = ".RDS")
  on.exit(unlink(f))
  saveRDS(nn.fit, f)
  nn.fit = readRDS(f)
  testthat::expect_error({.n = predict(nn.fit)}, NA)
  expect_finite_predictions(nn.fit, newdata = iris_s[validation_set,])
  testthat::expect_error({.n = continue_training(nn.fit,epochs = 5)}, NA)
  expect_fitted(.n)
})

testthat::test_that("DNN custom loss and custom parameters", {
  testthat::skip_on_cran()
  skip_if_no_torch()

  custom_loss = function(pred, true) {
    logLik = torch::distr_normal(pred, scale = torch::nnf_relu(scale)+0.001)$log_prob(true)
    return(-logLik$mean())
  }

  testthat::expect_error({
    testthat::skip_on_cran()
    skip_if_no_torch()

    nn.fit<- dnn(Sepal.Length~.,
                 data = iris_s,
                 loss = custom_loss,
                 epochs = 2L,
                 verbose = FALSE,
                 plot = FALSE,
                 custom_parameters = list(scale = 1.0))
    }, NA)
  expect_fitted(nn.fit)

  create_cov = function(LU, Diag) {
    return(torch::torch_matmul(LU, LU$t()) + torch::torch_diag(Diag$exp()+0.01))
  }

  custom_loss_MVN = function(true, pred) {
    Sigma = create_cov(SigmaPar, SigmaDiag)
    logLik = torch::distr_multivariate_normal(pred,covariance_matrix = Sigma)$log_prob(true)
    return(-logLik$mean())
  }

  testthat::expect_error({
    testthat::skip_on_cran()
    skip_if_no_torch()

  nn.fit<- dnn(cbind(Sepal.Length, Sepal.Width, Petal.Length)~.,
               data = iris_s,
               lr = 0.01,
               epochs = 200L,
               loss = custom_loss_MVN,
               verbose = FALSE,
               plot = FALSE,
               custom_parameters = list(SigmaDiag =  rep(0., 3),
                                        SigmaPar = matrix(rnorm(6, sd = 0.001), 3, 2)))
  }, NA)
  # final/baseline loss, mean + 5 SD over 30 seeds: 0.42
  expect_fitted(nn.fit, below_baseline = 0.45)

})



testthat::test_that("a diverged fit is reported as unsuccessful", {
  testthat::skip_on_cran()
  skip_if_no_torch()

  set.seed(1)
  torch::torch_manual_seed(1)
  testthat::expect_warning({m = dnn(Sepal.Length ~ ., data = datasets::iris, lr = 100, epochs = 5L, verbose = FALSE, plot = FALSE)}, "Loss is")
  testthat::expect_equal(m$successfull, 0)
})

testthat::test_that("DNN coef accuracy check",{

  testthat::skip_on_cran()
  skip_if_no_torch()

  set.seed(42)
  torch::torch_manual_seed(42)
  data <- as.data.frame(matrix(rnorm(n=200*10, mean= 0, sd=1),nrow=200,ncol=10))
  coefs <- runif(n=10)
  data$Y <- apply(data,1,function(x) sum(x*coefs))

  nn.fit<- dnn(Y~., data=data, hidden= NULL,epochs=200, verbose = FALSE, plot = FALSE)
  # noise-free: over 30 seeds the final/baseline loss stayed below 1e-12 and the coefficient error below 1e-6
  expect_fitted(nn.fit, below_baseline = 1e-6)
  p = coef(nn.fit)$net_parameters
  w = setNames(p$l_1.weight[1, ], colnames(nn.fit$data$X))
  testthat::expect_lt(max(abs(w[paste0("V", 1:10)] - coefs)), 1e-4)
  testthat::expect_lt(abs(p$l_1.bias), 1e-4)
})

testthat::test_that("DNN baseline loss check",{

  testthat::skip_on_cran()
  skip_if_no_torch()

  Y = rbinom(50, 1, 0.5)
  X = rnorm(50)
  m = dnn(Y~., data = data.frame(Y = factor(Y), X = X), loss = "binomial", epochs = 2L, verbose = FALSE, plot = FALSE)
  testthat::expect_equal( !!m$training_properties$baseloss, !!(-sum(dbinom(Y, 1, (mean(Y)), log = TRUE)/50)), tolerance = 0.01)

  Y = rpois(50, 5)
  X = rnorm(50)
  m = dnn(Y~., data = data.frame(Y = Y, X = X), loss = "poisson", epochs = 2L, verbose = FALSE, plot = FALSE)
  testthat::expect_equal( !!m$training_properties$baseloss, !!(-sum(dpois(Y, (mean(Y)), log = TRUE)/50)), tolerance = 0.01)

  Y = rnorm(50, 5)
  X = rnorm(50)
  m = dnn(Y~., data = data.frame(Y = Y, X = X), loss = "mse", epochs = 2L, verbose = FALSE, plot = FALSE)
  testthat::expect_equal( !!m$training_properties$baseloss, !!mean((Y - mean(Y))**2 ), tolerance = 0.01)

  Y = rbinom(50, 2, 0.5)
  X = rnorm(50)
  m = dnn(Y~., data = data.frame(Y = as.factor(Y+1), X = X), loss = "cross-entropy", epochs = 2L, verbose = FALSE, plot = FALSE)
  pred = log(matrix(table(as.factor(Y+1))/sum(table(as.factor(Y+1))), 50, 3, byrow = TRUE)) + log(3)
  loss = as.numeric(torch::nnf_cross_entropy(pred, torch::torch_tensor(Y+1, dtype = torch::torch_long())))
  testthat::expect_equal( !!m$training_properties$baseloss, !!loss , tolerance = 0.01)

})


testthat::test_that("burnin cancels a fit whose loss is still above the baseloss, and only then", {
  testthat::skip_on_cran()
  skip_if_no_torch()

  set.seed(1)
  torch::torch_manual_seed(1)
  d = data.frame(Y = rnorm(50), X = rnorm(50))
  m = dnn(Y ~ X, data = d, baseloss = 1e-8, burnin = 2L, epochs = 10L, verbose = FALSE, plot = FALSE)
  testthat::expect_equal(m$successfull, 0)
  testthat::expect_equal(sum(!is.na(m$losses$train_l)), 2L)
  m = dnn(Y ~ X, data = d, baseloss = 1e8, burnin = 2L, epochs = 10L, verbose = FALSE, plot = FALSE)
  expect_fitted(m)
  testthat::expect_equal(sum(!is.na(m$losses$train_l)), 10L)
})


testthat::test_that("DNN hyperparameter tuning",{
  testthat::skip_on_cran()
  skip_if_not_extended()
  skip_if_no_torch()


  testthat::expect_error({.n = dnn(Species~., data=iris_s,loss="cross-entropy",epochs=3,lr=tune(), tuning=config_tuning(steps=2, CV = 2))}, NA)
  testthat::expect_error({.n = dnn(Species~., data=iris_s,loss="cross-entropy",epochs=3,lr=tune(values=c(0.01, 0.1)), tuning=config_tuning(steps=2, CV = 2))}, NA)
  testthat::expect_error({.n = dnn(Species~., data=iris_s,loss="cross-entropy",epochs=3,lr=tune(values=c(0.01, 0.1)), bias=tune(), tuning=config_tuning(steps=2, CV = 2))}, NA)
  testthat::expect_error({.n = dnn(Species~., data=iris_s,loss="cross-entropy",epochs=3,lr=tune(values=c(0.01, 0.1)), bias=tune(),activation=tune(values=c("selu","relu")), tuning=config_tuning(steps=2, CV = 2))}, NA)
  testthat::expect_error({.n = dnn(Species~., data=iris_s,loss="cross-entropy",epochs=3,lr=tune(values=c(0.01, 0.1)), bias=tune(),activation=tune(),dropout=tune(), tuning=config_tuning(steps=2, CV = 2))}, NA)
  testthat::expect_error({.n = dnn(Species~., data=iris_s,loss="cross-entropy",epochs=3,lr=tune(values=c(0.01, 0.1)), bias=tune(),activation=tune(),dropout=tune(c(0.2, 0.3)), tuning=config_tuning(steps=2, CV = 2))}, NA)

  testthat::expect_error({.n = dnn(Species~., data=iris_s,loss="cross-entropy",epochs=3,lr=tune(values=c(0.01, 0.1)), bias=tune(),activation=tune(),dropout=tune(c(0.2, 0.3)), tuning=config_tuning(steps=2, CV = 2))}, NA)

  testthat::expect_error({.n = dnn(Species~., data=iris_s,loss="cross-entropy",epochs=3,lr=tune(values=c(0.01, 0.1)), bias=tune(),activation=tune(),dropout=tune(c(0.2, 0.3)),
                              tuning=config_tuning(steps=2, CV = 2))}, NA)

  testthat::expect_error({.n = dnn(Species~., data=iris_s,loss="cross-entropy",lr=tune(values=c(0.01, 0.1)), epochs = tune(1, 4),bias=tune(),activation=tune(),dropout=tune(values=c(0.2, 0.3)),
                              tuning=config_tuning(steps=2, CV = 2))}, NA)
  testthat::expect_error({.n = dnn(Species~., data=iris_s,loss="cross-entropy", lr=tune(values=c(0.01, 0.1)), epochs=tune(1, 4),batchsize = tune(),bias=tune(),activation=tune(),dropout=tune(0.2, 0.3),
                              tuning=config_tuning(steps=2, CV = 2))}, NA)

  testthat::expect_error({.n = dnn(Species~., data=iris_s,loss="cross-entropy", lr=tune(values=c(0.01, 0.1)), epochs=tune(1, 4),batchsize = tune(values = c(10, 20)),bias=tune(),activation=tune(),dropout=tune(0.2, 0.3),
                              tuning=config_tuning(steps=2, CV = 2))}, NA)

  skip_if_not_installed_version()
  testthat::expect_error({.n = dnn(Sepal.Length~., data=iris_s,loss="gaussian", lr=tune(values=c(0.01, 0.1)), epochs=tune(1, 4),batchsize = tune(values = c(10, 20)),bias=tune(),activation=tune(),dropout=tune(0.2, 0.3),
                              tuning=config_tuning(steps=2, CV = 2, parallel = 2L))}, NA)

  })


testthat::test_that("embeddings are returned without the inverse link", {
  testthat::skip_on_cran()
  skip_if_no_torch()
  set.seed(1)
  d = data.frame(y = rbinom(50, 1, 0.5), a = rnorm(50), b = rnorm(50))
  m = dnn(y ~ ., data = d, loss = "bernoulli", hidden = 5L, epochs = 2L, plot = FALSE, verbose = FALSE)
  testthat::expect_equal(predict(m, return_embeddings = TRUE, type = "response"), predict(m, return_embeddings = TRUE, type = "link"))
})


testthat::test_that("NA cells of several responses are not scored and the rows stay", {
  testthat::skip_on_cran()
  skip_if_no_torch()
  set.seed(2)
  torch::torch_manual_seed(2L)
  n = 120
  d = data.frame(a = rnorm(n), b = rnorm(n))
  Y = sapply(1:5, function(j) rbinom(n, 1, plogis(d$a)))
  colnames(Y) = paste0("sp", 1:5)
  na = cbind(sample(n, 30, TRUE), sample(5, 30, TRUE))
  Y[na] = NA
  m = dnn(X = as.matrix(d), Y = Y, loss = "bernoulli", epochs = 2L, validation = 0.2, verbose = FALSE, plot = FALSE)
  testthat::expect_equal(nrow(m$data$X), n)
  testthat::expect_true(all(is.finite(c(m$losses$train_l, m$losses$valid_l))))
  # the loss is the mean over the observed cells only
  eta = matrix(rnorm(n * 5), n, 5)
  p = plogis(eta)
  obs = !is.na(Y)
  manual = -mean((Y * log(p) + (1 - Y) * log(1 - p))[obs])
  testthat::expect_equal(as.numeric(m$loss(torch::torch_tensor(eta), format_Y_na(m$loss, Y))$mean()), manual, tolerance = 1e-5)
  testthat::expect_equal(dim(predict(m)), c(n, 5L))
  testthat::expect_true(is.finite(logLik(m)))
  testthat::expect_equal(as.vector(is.na(residuals(m))), as.vector(is.na(Y[-m$data$validation, ])))
  testthat::expect_equal(nrow(continue_training(m, epochs = 1L)$data$X), n)
  dd = cbind(d, Y)
  testthat::expect_equal(nrow(dnn(cbind(sp1, sp2, sp3) ~ a + b, data = dd, loss = "poisson", epochs = 1L, verbose = FALSE, plot = FALSE)$data$X), n)
  dd$a[1] = NA
  testthat::expect_message(m2 <- dnn(cbind(sp1, sp2) ~ a + b, data = dd, loss = "bernoulli", epochs = 1L, verbose = FALSE, plot = FALSE), "1 of 120 rows contain NA")
  testthat::expect_equal(nrow(m2$data$X), n - 1L)
  # joint losses cannot score part of a row
  testthat::expect_message(m3 <- dnn(X = as.matrix(d), Y = Y, loss = "mvp", epochs = 1L, verbose = FALSE, plot = FALSE), "rows contain NA and were removed")
  testthat::expect_equal(nrow(m3$data$X), sum(stats::complete.cases(Y)))
  testthat::expect_error(dnn(X = as.matrix(d), Y = Y, loss = "bernoulli", epochs = 2L, lr = tune(0.001, 0.01), tuning = config_tuning(steps = 2L, CV = 2L), verbose = FALSE, plot = FALSE), NA)
  testthat::expect_error(dnn(X = as.matrix(d), Y = Y, loss = "bernoulli", epochs = 1L, bootstrap = 2L, verbose = FALSE, plot = FALSE), NA)
  img = array(runif(n * 36), c(n, 1, 6, 6))
  arch = create_architecture(conv(2), linear(4))
  testthat::expect_true(all(is.finite(cnn(img, Y, arch, loss = "bernoulli", epochs = 1L, verbose = FALSE, plot = FALSE)$losses$train_l)))
  testthat::expect_error(cnn(img, Y, arch, loss = "mvp", epochs = 1L, verbose = FALSE, plot = FALSE), "elementwise loss")
  mm = mmn(Y ~ dnn(~ a + b, data = d) + cnn(X = img, architecture = arch), dataList = list(Y = Y, d = d, img = img),
           loss = "bernoulli", epochs = 1L, verbose = FALSE, plot = FALSE)
  testthat::expect_true(all(is.finite(mm$losses$train_l)))
})


testthat::test_that("mvp predicts the marginal occurrence probability", {
  testthat::skip_on_cran()
  skip_if_no_torch()
  set.seed(3)
  X = matrix(rnorm(200), 100, 2)
  Y = matrix(rbinom(400, 1, 0.5), 100, 4)
  m = dnn(X = X, Y = Y, loss = "mvp", epochs = 2L, verbose = FALSE, plot = FALSE)
  L = as.matrix(m$loss$parameter)
  eta = predict(m, type = "link")
  testthat::expect_equal(as.vector(predict(m, type = "response")), as.vector(plogis(1.7012 * eta / matrix(sqrt(1 + rowSums(L^2)), 100, 4, byrow = TRUE))), tolerance = 1e-5)
})


testthat::test_that("mvp predictions recover the true marginal probability", {
  testthat::skip_on_cran()
  skip_if_no_torch()
  skip_if_not_extended()
  set.seed(1)
  torch::torch_manual_seed(1L)
  n = 1000
  J = 10
  X = matrix(rnorm(n * 2), n, 2)
  B = matrix(rnorm(2 * J), 2, J)
  L = matrix(rnorm(J * 2, sd = 1.5), J, 2)
  eta = X %*% B
  Y = 1 * (eta + matrix(rnorm(n * 2), n, 2) %*% t(L) + matrix(rnorm(n * J), n, J) > 0)
  p_true = pnorm(eta / matrix(sqrt(1 + rowSums(L^2)), n, J, byrow = TRUE))
  m = dnn(X = X, Y = Y, loss = "mvp", hidden = c(50L, 50L), optimizer = "adam", lr = 0.01, epochs = 200L, verbose = FALSE, plot = FALSE)
  # 0.168 with the probability at z = 0 (cito <= 1.3), 0.042 with the marginal
  testthat::expect_lt(sqrt(mean((predict(m, type = "response") - p_true)^2)), 0.08)
})


testthat::test_that("predict() returns NA in place for rows of newdata with NA predictors", {
  testthat::skip_on_cran()
  skip_if_no_torch()
  set.seed(4)
  d = data.frame(x = rnorm(50), f = factor(sample(letters[1:3], 50, TRUE)))
  d$y = d$x + rnorm(50)
  m = dnn(y ~ x + e(f), data = d, loss = "gaussian", epochs = 2L, verbose = FALSE, plot = FALSE)
  nd = d[1:5, ]
  nd$x[2] = NA
  p = predict(m, newdata = nd)
  testthat::expect_equal(nrow(p), 5L)
  testthat::expect_equal(which(is.na(p)), 2L)
  testthat::expect_equal(p[-2, ], predict(m, newdata = nd[-2, ])[, 1])
  testthat::expect_equal(nrow(predict(m, newdata = nd, interval = "prediction")), 5L)
  fc = dnn(Species ~ ., data = iris, loss = "cross-entropy", epochs = 1L, verbose = FALSE, plot = FALSE)
  nd = iris[c(1, 51, 101), ]
  nd$Sepal.Length[2] = NA
  testthat::expect_equal(which(is.na(predict(fc, as.matrix(nd[, 1:4]), type = "class"))), 2L)
})

testthat::test_that("metrics: built-ins, custom functions, NA cells, continue_training and saveRDS", {
  testthat::skip_on_cran()
  skip_if_no_torch()
  testthat::expect_equal(cito:::metric_functions$auc(1:10, rep(0:1, each = 5)), 1)
  testthat::expect_equal(cito:::metric_functions$auc(rep(1, 10), rep(0:1, 5)), 0.5)
  testthat::expect_true(is.na(cito:::metric_functions$auc(1:10, rep(1, 10))))
  set.seed(5)
  d = data.frame(x1 = rnorm(100), x2 = rnorm(100))
  d$Y1 = rbinom(100, 1, plogis(2 * d$x1))
  d$Y2 = rbinom(100, 1, plogis(-d$x2))
  m = dnn(cbind(Y1, Y2) ~ x1 + x2, data = d, loss = "bernoulli", epochs = 3L, validation = 0.3, verbose = FALSE, plot = FALSE, ce = FALSE,
          metrics = list("auc", "logloss", prev = function(pred, true) colMeans(pred)), metrics_train = TRUE)
  testthat::expect_equal(names(m$metrics), c("epoch", "set", "metric", "response", "value"))
  testthat::expect_equal(nrow(m$metrics), 3 * 2 * 3 * 3)
  testthat::expect_setequal(unique(m$metrics$response), c("Y1", "Y2", "mean"))
  v = m$metrics[m$metrics$set == "valid" & m$metrics$metric == "logloss" & m$metrics$response == "mean", ]
  testthat::expect_equal(v$value, m$losses$valid_l, tolerance = 1e-4)
  testthat::expect_error(dnn(Sepal.Length ~ ., data = iris, epochs = 1L, metrics = "auc", verbose = FALSE, plot = FALSE), "not available for the loss 'mse'")
  testthat::expect_error(dnn(Sepal.Length ~ ., data = iris, epochs = 1L, metrics = list(function(pred, true) 1), verbose = FALSE, plot = FALSE), "needs a name")
  m2 = continue_training(m, epochs = 2L)
  testthat::expect_equal(sort(unique(m2$metrics$epoch)), 1:5)
  f = tempfile(fileext = ".rds")
  saveRDS(m2, f)
  testthat::expect_equal(readRDS(f)$metrics, m2$metrics)
  testthat::expect_output(print(readRDS(f)), "Metrics at epoch 5")
  d$Y1[1:60] = NA
  m3 = dnn(cbind(Y1, Y2) ~ x1 + x2, data = d, loss = "bernoulli", epochs = 1L, verbose = FALSE, plot = FALSE, ce = FALSE,
           metrics = list("auc", n = function(pred, true) colSums(!is.na(true))))
  n = m3$metrics[m3$metrics$metric == "n", ]
  testthat::expect_equal(n$value[n$response == "Y1"], 40)
  testthat::expect_equal(n$value[n$response == "Y2"], 100)
  testthat::expect_false(is.na(m3$metrics$value[m3$metrics$metric == "auc" & m3$metrics$response == "Y1"]))
})

testthat::test_that("metrics for classification, counts and masked models", {
  testthat::skip_on_cran()
  skip_if_no_torch()
  set.seed(6)
  m = dnn(Species ~ ., data = iris, loss = "cross-entropy", epochs = 2L, validation = 0.2, verbose = FALSE, plot = FALSE, ce = FALSE, metrics = "accuracy")
  acc = m$metrics$value[m$metrics$epoch == 2]
  valid = m$data$validation
  testthat::expect_equal(acc, mean(predict(m, iris[valid, ], type = "class") == iris$Species[valid]), tolerance = 1e-6)
  d = data.frame(x = rnorm(100))
  d$C = rpois(100, exp(d$x))
  m = dnn(C ~ x, data = d, loss = "poisson", epochs = 1L, verbose = FALSE, plot = FALSE, ce = FALSE, metrics = c("rmse", "spearman"))
  testthat::expect_equal(m$metrics$metric, c("rmse", "spearman"))
  d$Y1 = rbinom(100, 1, 0.5)
  d$Y2 = rbinom(100, 1, 0.5)
  m = dnn(cbind(Y1, Y2) ~ x, data = d, loss = "bernoulli", epochs = 2L, validation = 0.3, verbose = FALSE, plot = FALSE, ce = FALSE,
          masking = ~ Y1 + Y2, metrics = "auc")
  testthat::expect_equal(nrow(m$metrics), 2 * 3)
})


testthat::test_that("NA cells: tuning, continue_training on new data, PDP, transformed responses, custom per-row losses", {
  testthat::skip_on_cran()
  skip_if_no_torch()
  set.seed(9)
  n = 150
  d = data.frame(a = rnorm(n), b = rnorm(n))
  d$y1 = exp(d$a + rnorm(n, sd = 0.3))
  d$y2 = d$b + rnorm(n)
  dn = d
  dn$y2[1] = NA
  m = dnn(cbind(y1, y2) ~ a + b, data = dn, loss = "mse", epochs = 2L, lr = tune(0.001, 0.01), tuning = config_tuning(steps = 2L, CV = 3L), verbose = FALSE, plot = FALSE)
  testthat::expect_true(all(is.finite(m$tuning$test)))
  m0 = dnn(cbind(y1, y2) ~ a + b, data = d, loss = "mse", epochs = 1L, verbose = FALSE, plot = FALSE)
  m1 = continue_training(m0, data = dn, epochs = 1L, verbose = FALSE)
  testthat::expect_true(is.finite(tail(m1$losses$train_l, 1)))
  testthat::expect_equal(nrow(m1$data$X), n)
  testthat::expect_error(PDP(m, plot = FALSE), NA)
  dl = dn
  dl$y1[2] = NA
  ml = dnn(cbind(log(y1), y2) ~ a + b, data = dl, loss = "mse", epochs = 2L, verbose = FALSE, plot = FALSE)
  testthat::expect_true(all(is.finite(ml$losses$train_l)))
  testthat::expect_false(any(is.infinite(ml$data$Y)))
  per_row = function(pred, true) ((pred - true)^2)$sum(2)
  testthat::expect_error(dnn(cbind(y1, y2) ~ a + b, data = dn, loss = per_row, epochs = 1L, verbose = FALSE, plot = FALSE), "one value per observation and response")
  testthat::expect_error(dnn(cbind(y1, y2) ~ a + b, data = dn, loss = stats::gaussian(), epochs = 1L, verbose = FALSE, plot = FALSE), NA)
})


testthat::test_that("tuning scores folds from the linear predictor, so mvp is not shrunk by the marginal invlink", {
  testthat::skip_on_cran()
  skip_if_no_torch()
  set.seed(10)
  n = 200
  X = matrix(rnorm(n * 2), n, 2)
  z = rnorm(n)
  Y = 1 * (outer(X[, 1], c(1, -1, 0.5, 1)) + outer(z, c(1.5, 1.5, -1.5, 0)) + matrix(rnorm(n * 4), n) > 0)
  m = dnn(X = X, Y = Y, loss = "mvp", epochs = 20L, lr = 0.02, verbose = FALSE, plot = FALSE)
  Yt = torch::torch_tensor(Y, dtype = torch::torch_float32())
  torch::torch_manual_seed(1L)
  direct = as.numeric(m$loss(torch::torch_tensor(predict(m, type = "link"), dtype = torch::torch_float32()), Yt)$sum())
  torch::torch_manual_seed(1L)
  testthat::expect_equal(fold_loss(m, X, Yt, NULL, "cpu"), direct, tolerance = 1e-4)
})
