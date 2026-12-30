# Defects that were invisible in ordinary use and are pinned here so they stay fixed.
# They live together rather than in test-dnn/cnn/mmn because each one spans several model types.

source("utils.R")
library(cito)

testthat::test_that("a fitted model does not carry the training data", {
  testthat::skip_on_cran()
  skip_if_no_torch()
  saved_size = function(n) {
    X = array(runif(n*1*12*12), c(n, 1, 12, 12))
    m = cnn(X = X, Y = rnorm(n), architecture = create_architecture(conv(4), maxPool(), linear(6)),
            loss = "mse", epochs = 1L, verbose = FALSE, plot = FALSE)
    m$data = NULL
    f = tempfile()
    on.exit(unlink(f))
    saveRDS(m, f)
    file.size(f)
  }
  set.seed(1)
  small = saved_size(200)
  large = saved_size(1600)
  # the data grow eightfold; an unforced promise in get_loss() used to drag them into the object,
  # so the file grew with them. The weights are identical in size, so the file must not be
  testthat::expect_lt(large, 2*small)
})

testthat::test_that("a validation split still yields a usable loss curve", {
  testthat::skip_on_cran()
  skip_if_no_torch()
  set.seed(2)
  torch::torch_manual_seed(2)
  n = 300
  # with pure noise as the response the validation loss has nothing to fall to, and the check failed
  # in about one run in three
  df = data.frame(x1 = rnorm(n), x2 = rnorm(n))
  df$y = df$x1 - 0.5 * df$x2 + rnorm(n, sd = 0.3)
  m = dnn(y ~ ., data = df, hidden = c(8L, 8L), epochs = 5L, validation = 0.3,
          verbose = FALSE, plot = FALSE)
  # the loop is wrapped in with_no_grad() for memory; the losses themselves must be unchanged
  testthat::expect_equal(sum(!is.na(m$losses$valid_l)), 5L)
  testthat::expect_true(all(is.finite(m$losses$valid_l)))
  testthat::expect_lt(m$losses$valid_l[5], m$losses$valid_l[1])
})

testthat::test_that("predict() on an mmn carries the sample names through", {
  testthat::skip_on_cran()
  skip_if_no_torch()
  set.seed(3)
  n = 40
  sh = cito:::simulate_shapes(n = n, size = 12, channels = 3)
  img = sh$data
  dimnames(img) = list(paste0("rec", seq_len(n)), NULL, NULL, NULL)
  tab = matrix(runif(n*2), n, 2, dimnames = list(paste0("rec", seq_len(n)), NULL))
  dat = list(Y = rnorm(n), img = img, tab = tab)
  m = mmn(Y ~ cnn(X = img, architecture = create_architecture(conv(4), maxPool(), linear(6))) +
              dnn(~., data = tab), dataList = dat, epochs = 2L, verbose = FALSE, plot = FALSE)
  p = predict(m, newdata = list(img = img, tab = tab))
  testthat::expect_equal(rownames(p), paste0("rec", seq_len(n)))
  # an input without names must not invent any
  testthat::expect_null(rownames(predict(m, newdata = list(img = unname(img), tab = unname(tab)))))
})

testthat::test_that("custom_parameters are not written into the loss function's environment (#142)", {
  testthat::skip_on_cran()
  skip_if_no_torch()
  env = new.env(parent = globalenv())
  fl = function(pred, true) torch::torch_mean((pred - true)^2 / s^2, dim = 2)
  environment(fl) = env
  m = dnn(Sepal.Length ~ ., data = iris_s, loss = fl, custom_parameters = list(s = 1), epochs = 2L, verbose = FALSE, plot = FALSE)
  testthat::expect_false(exists("s", envir = env, inherits = FALSE))
  # the parameter is looked up per call, so the clone made by continue_training() trains its own copy
  m2 = continue_training(m, epochs = 2L, verbose = FALSE)
  testthat::expect_false(identical(coef(m)$loss_parameters, coef(m2)$loss_parameters))
})

testthat::test_that("continue_training() leaves the input model untouched (#146)", {
  testthat::skip_on_cran()
  skip_if_no_torch()
  set.seed(1)
  torch::torch_manual_seed(1)
  m = dnn(Sepal.Length ~ ., data = iris_s, loss = "gaussian", optimizer = "adam", epochs = 3L, verbose = FALSE, plot = FALSE)
  net = lapply(m$net$state_dict(), torch::as_array)
  loss = lapply(m$loss$state_dict(), torch::as_array)
  m2 = continue_training(m, epochs = 3L, verbose = FALSE)
  testthat::expect_equal(lapply(m$net$state_dict(), torch::as_array), net)
  testthat::expect_equal(lapply(m$loss$state_dict(), torch::as_array), loss)
  testthat::expect_false(isTRUE(all.equal(lapply(m2$loss$state_dict(), torch::as_array), loss)))
})

testthat::test_that("5 + 5 epochs with saveRDS() in between equal 10 epochs (#151, #95)", {
  testthat::skip_on_cran()
  skip_if_no_torch()
  fit = function(optimizer, lr_scheduler, split) {
    set.seed(2)
    torch::torch_manual_seed(2)
    args = list(Sepal.Length ~ ., data = iris_s, optimizer = optimizer, lr = 0.05, lr_scheduler = lr_scheduler, shuffle = FALSE,
                batchsize = 150L, validation = 0, ce = FALSE, verbose = FALSE, plot = FALSE)
    if(!split) return(do.call(dnn, c(args, epochs = 10L)))
    f = tempfile()
    on.exit(unlink(f))
    saveRDS(do.call(dnn, c(args, epochs = 5L)), f)
    continue_training(readRDS(f), epochs = 5L)
  }
  configs = list(adam = list("adam", NULL),
                 sgd_momentum = list(config_optimizer("sgd", momentum = 0.9), NULL),
                 plateau = list("sgd", config_lr_scheduler("reduce_on_plateau", patience = 1, factor = 0.5, threshold = 0.5)))
  for(cfg in names(configs)) {
    full = fit(configs[[cfg]][[1]], configs[[cfg]][[2]], FALSE)
    part = fit(configs[[cfg]][[1]], configs[[cfg]][[2]], TRUE)
    testthat::expect_equal(part$losses$train_l, full$losses$train_l, tolerance = 1e-5, label = cfg)
  }
  # a changed learning rate cannot resume the old state, and says so
  testthat::expect_message(continue_training(part, epochs = 1L, changed_params = list(lr = 0.01)), "re-initialized")
})

testthat::test_that("continue_training() carries early stopping on from the previous training", {
  testthat::skip_on_cran()
  skip_if_no_torch()
  fit = function(split) {
    set.seed(5)
    torch::torch_manual_seed(5)
    df = data.frame(x1 = rnorm(200))
    df$y = df$x1 + rnorm(200)
    args = list(y ~ x1, data = df, optimizer = "adam", validation = 0.3, early_stopping = 3, shuffle = FALSE, ce = FALSE, verbose = FALSE, plot = FALSE)
    if(!split) return(do.call(dnn, c(args, epochs = 60L)))
    continue_training(do.call(dnn, c(args, epochs = 5L)), epochs = 55L)
  }
  full = fit(FALSE)
  part = fit(TRUE)
  testthat::expect_lt(sum(!is.na(full$losses$train_l)), 60)
  testthat::expect_equal(sum(!is.na(part$losses$train_l)), sum(!is.na(full$losses$train_l)))
  best = function(m) lapply(torch::torch_load(m$best_epoch_net_state_dict), torch::as_array)
  testthat::expect_equal(best(part), best(full), tolerance = 1e-5)
})

testthat::test_that("config_optimizer() and config_lr_scheduler() accept variables (#140)", {
  testthat::skip_on_cran()
  skip_if_no_torch()
  f = function() {
    mom = 0.9
    k = 2
    dnn(Sepal.Length ~ ., data = iris_s, optimizer = config_optimizer("sgd", momentum = mom),
        lr_scheduler = config_lr_scheduler("step", step_size = k), epochs = 2L, verbose = FALSE, plot = FALSE)
  }
  m = f()
  testthat::expect_equal(m$training_properties$optimizer$momentum, 0.9)
  testthat::expect_equal(m$training_properties$lr_scheduler$step_size, 2)
})

testthat::test_that("parallel tuning resolves hyperparameters passed as variables (#152, #82)", {
  skip_if_no_torch()
  skip_on_cran()
  skip_if_not_installed_version()
  f = function() {
    h = c(5L, 5L)
    dnn(Sepal.Length ~ ., data = iris_s, epochs = 2, hidden = h, lr = tune(0.001, 0.1),
        tuning = config_tuning(CV = 2, steps = 2, parallel = 2), verbose = FALSE, plot = FALSE)
  }
  m = suppressWarnings(f())
  testthat::expect_s3_class(m, "citodnn")
  testthat::expect_equal(as.character(m$call$hidden), "h")
})

testthat::test_that("diverged bootstrap replicates are left out with a warning (#145)", {
  testthat::skip_on_cran()
  skip_if_no_torch()
  set.seed(4)
  torch::torch_manual_seed(4)
  m = dnn(Sepal.Length ~ ., data = iris_s, epochs = 3L, bootstrap = 3L, verbose = FALSE, plot = FALSE)
  m$models[[2]] = suppressWarnings(continue_training(m$models[[2]], epochs = 2L, changed_params = list(lr = 1e8), verbose = FALSE))
  testthat::expect_equal(m$models[[2]]$successfull, 0)
  testthat::expect_warning(p <- predict(m), "Based on 2 of 3 bootstrap models")
  testthat::expect_false(anyNA(p))
  testthat::expect_warning(s <- summary(m), "conditional on convergence")
  testthat::expect_false(anyNA(s$ACE_coefmat[, 1]))
  testthat::expect_warning(cf <- coef(m), "1 of 3")
  testthat::expect_named(cf, paste0("replicate_", 1:3))
  # the ensemble flag follows the replicates, also after continue_training()
  m2 = suppressMessages(suppressWarnings(continue_training(m, epochs = 1L, changed_params = list(lr = 1e8))))
  testthat::expect_false(m2$successfull)
  testthat::expect_error(suppressWarnings(predict(m2)), "0 of 3")
})

testthat::test_that("a non-finite loss stops with a classed warning that names the unscaled column (#154)", {
  testthat::skip_on_cran()
  skip_if_no_torch()
  set.seed(6)
  torch::torch_manual_seed(6)
  df = data.frame(x1 = rnorm(100), big = rnorm(100, 5000, 1000))
  df$y = df$x1 + rnorm(100)
  w = testthat::capture_warning(dnn(y ~ x1 + big, data = df, lr = 0.5, epochs = 5L, verbose = FALSE, plot = FALSE))
  testthat::expect_s3_class(w, "cito_loss_na")
  testthat::expect_match(conditionMessage(w), "big (", fixed = TRUE)
})

testthat::test_that("permutation importance passes the weights and scores softmax losses jointly (#153, #136)", {
  testthat::skip_on_cran()
  skip_if_no_torch()
  set.seed(1)
  torch::torch_manual_seed(1)
  d = data.frame(x1 = rnorm(100), x2 = rnorm(100))
  d$y = d$x1 + rnorm(100)
  wl = function(pred, true, weights) weights * (pred - true)^2
  m = dnn(y ~ x1 + x2, data = d, loss = wl, weights = rep(1, 100), epochs = 10L, verbose = FALSE, plot = FALSE)
  imp = testthat::expect_warning(summary(m, importance = "permutation"), "no inverse link")$importance
  testthat::expect_true(all(is.finite(imp$importance_1)))
  testthat::expect_gt(imp$importance_1[1], imp$importance_1[2])
  mm = dnn(Species ~ ., data = iris_s, loss = "multinomial", epochs = 10L, lr = 0.05, verbose = FALSE, plot = FALSE)
  imp = summary(mm, importance = "permutation")$importance
  testthat::expect_equal(ncol(imp), 2L)
  testthat::expect_true(all(is.finite(imp$importance_1)))
  testthat::expect_gt(max(imp$importance_1[3:4]), max(imp$importance_1[1:2]))
})

testthat::test_that("predict(type = 'class') thresholds binomial and refuses losses without classes (#137)", {
  testthat::skip_on_cran()
  skip_if_no_torch()
  set.seed(7)
  torch::torch_manual_seed(7)
  ib = iris_s[iris_s$Species != "setosa", ]
  ib$Species = droplevels(ib$Species)
  m = dnn(Species ~ ., data = ib, loss = "binomial", epochs = 20L, lr = 0.05, verbose = FALSE, plot = FALSE)
  cl = predict(m, type = "class")
  testthat::expect_equal(levels(cl), c("versicolor", "virginica"))
  testthat::expect_equal(unname(as.character(cl)), unname(ifelse(predict(m, type = "response")[, 1] >= 0.5, "virginica", "versicolor")))
  testthat::expect_error(predict(dnn(Sepal.Length ~ ., data = iris_s, epochs = 1L, verbose = FALSE, plot = FALSE), type = "class"), "classification")
})

testthat::test_that("blocked bootstrap works with blocks of unequal size and NA rows (#138)", {
  testthat::skip_on_cran()
  skip_if_no_torch()
  set.seed(8)
  d = data.frame(x = rnorm(60), g = factor(rep(c("a", "b", "c"), c(10, 20, 30))))
  d$y = d$x + rnorm(60)
  d$x[3] = NA
  m = dnn(y ~ x, data = d, epochs = 2L, bootstrap = 3L, bootstrap_blocking_variable = d$g, verbose = FALSE, plot = FALSE)
  testthat::expect_length(m$models, 3L)
  # every replicate consists of three whole blocks of the 59 rows left after the NA row was dropped
  g = d$g[-3]
  for(r in m$models) {
    blocks = table(g[r$data$indices]) / table(g)
    testthat::expect_equal(as.vector(blocks), round(as.vector(blocks)))
    testthat::expect_equal(sum(blocks), 3)
  }
})

testthat::test_that("a named blocking variable works with the X/Y interface", {
  testthat::skip_on_cran()
  skip_if_no_torch()
  set.seed(8)
  X = matrix(rnorm(120), 60, 2)
  g = stats::setNames(factor(rep(c("a", "b", "c"), each = 20)), paste0("site", 1:60))
  m = dnn(X = X, Y = X[, 1] + rnorm(60), epochs = 2L, bootstrap = 2L, bootstrap_blocking_variable = g, verbose = FALSE, plot = FALSE)
  testthat::expect_equal(sapply(m$models, function(r) length(r$data$indices)), c(60L, 60L))
})

testthat::test_that("PDP() works for models with e() (#139)", {
  testthat::skip_on_cran()
  skip_if_no_torch()
  set.seed(9)
  d = data.frame(x = rnorm(60), g = factor(sample(letters[1:4], 60, TRUE)))
  d$y = d$x + rnorm(60)
  m = dnn(y ~ x + e(g), data = d, epochs = 2L, verbose = FALSE, plot = FALSE)
  p = PDP(m, variable = "x", ice = TRUE, plot = FALSE)
  testthat::expect_length(p, 1L)
})

testthat::test_that("conditionalEffects() passes method and epsilon to the bootstrap replicates (#141)", {
  testthat::skip_on_cran()
  skip_if_no_torch()
  set.seed(10)
  torch::torch_manual_seed(10)
  m = dnn(Sepal.Length ~ Petal.Length + Sepal.Width, data = iris_s, epochs = 5L, bootstrap = 2L, verbose = FALSE, plot = FALSE)
  a = conditionalEffects(m)$mean[[1]]
  b = conditionalEffects(m, method = "finite", epsilon = 5)$mean[[1]]
  testthat::expect_gt(max(abs(diag(a) - diag(b)[rownames(a)])), 1e-3)
})

testthat::test_that("small leftovers: config_tuning(cancel), print of a bootstrap summary, mmn(num_threads), exports (#142, #131)", {
  testthat::skip_on_cran()
  skip_if_no_torch()
  testthat::expect_false(config_tuning(cancel = FALSE)$cancel)
  set.seed(11)
  m = dnn(Sepal.Length ~ Petal.Length, data = iris_s, epochs = 2L, bootstrap = 2L, verbose = FALSE, plot = FALSE)
  out = NULL
  utils::capture.output(out <- print(summary(m)))
  testthat::expect_false(is.null(out$importance))
  testthat::expect_false(is.null(out$ACE))
  testthat::expect_true(all(c("raster_close", "cito_decoder_available") %in% getNamespaceExports("cito")))
  testthat::expect_true("num_threads" %in% names(formals(mmn)))
})

testthat::test_that("dnn() without data finds the variables in the formula's environment (#69)", {
  testthat::skip_on_cran()
  skip_if_no_torch()
  m = with(iris_s, dnn(Sepal.Length ~ Species + Petal.Length, epochs = 2L, verbose = FALSE, plot = FALSE))
  testthat::expect_s3_class(m, "citodnn")
  testthat::expect_equal(nrow(predict(m)), 150L)
})

testthat::test_that("continue_training() re-initializes a one-cycle schedule with fewer steps left than epochs", {
  testthat::skip_on_cran()
  skip_if_no_torch()
  set.seed(12)
  torch::torch_manual_seed(12)
  sched = config_lr_scheduler("one_cycle", max_lr = 0.01, total_steps = 7L)
  m = dnn(Sepal.Length ~ ., data = iris_s, optimizer = "adam", lr_scheduler = sched, epochs = 5L, verbose = FALSE, plot = FALSE)
  testthat::expect_no_message(continue_training(m, epochs = 2L))
  testthat::expect_message(m2 <- continue_training(m, epochs = 3L), "fewer steps left")
  testthat::expect_equal(sum(!is.na(m2$losses$train_l)), 8L)
})

testthat::test_that("continue_training() drops the live optimizer of a cito 1.2 object", {
  testthat::skip_on_cran()
  skip_if_no_torch()
  m = dnn(Sepal.Length ~ ., data = iris_s, epochs = 2L, verbose = FALSE, plot = FALSE)
  m$optimizer = "stale"
  testthat::expect_false("optimizer" %in% names(continue_training(m, epochs = 1L)))
})

testthat::test_that("predict(type = 'class') refuses binomial models without stored class labels", {
  testthat::skip_on_cran()
  skip_if_no_torch()
  ib = iris_s[iris_s$Species != "setosa", ]
  ib$Species = droplevels(ib$Species)
  m = dnn(Species ~ ., data = ib, loss = "binomial", epochs = 2L, verbose = FALSE, plot = FALSE)
  # cito 1.2 stored only the control level, labelling the classes "0"/"1" would be wrong
  m$loss$levels = NULL
  testthat::expect_error(predict(m, type = "class"), "class labels")
})

testthat::test_that("tuning scores bootstrapped fits on their converged replicates and keeps the call", {
  skip_if_no_torch()
  skip_on_cran()
  old = options(cito_test_fits = 0)
  on.exit(options(old))
  # every second fit is marked as not converged, i.e. one replicate per bootstrap
  diverge = function() {
    if(epoch == 1) {
      k = getOption("cito_test_fits") + 1
      options(cito_test_fits = k)
      if(k %% 2 == 1) model$successfull <<- 0
    }
    NULL
  }
  set.seed(13)
  utils::capture.output(m <- suppressWarnings(dnn(Sepal.Length ~ ., data = iris_s, epochs = 2L, lr = tune(0.01, 0.02), bootstrap = 2L, hooks = list(diverge),
                                                  tuning = config_tuning(CV = 2, steps = 1, bootstrap_final = 2L), verbose = FALSE, plot = FALSE)))
  testthat::expect_true(is.finite(m$tuning$test))
  testthat::expect_s3_class(m, "citodnnBootstrap")
  testthat::expect_equal(deparse(m$call$formula), "Sepal.Length ~ .")
})

testthat::test_that("the non-finite loss diagnosis finds the tabular input of an mmn", {
  testthat::skip_on_cran()
  skip_if_no_torch()
  set.seed(3)
  torch::torch_manual_seed(3)
  n = 40
  sh = cito:::simulate_shapes(n = n, size = 12, channels = 3)
  dat = list(Y = rnorm(n), img = sh$data, tab = cbind(runif(n), rnorm(n, 5000, 1000)))
  w = testthat::capture_warning(mmn(Y ~ cnn(X = img, architecture = create_architecture(conv(4), maxPool(), linear(6))) + dnn(~., data = tab),
                                    dataList = dat, epochs = 3L, lr = 0.5, verbose = FALSE, plot = FALSE))
  testthat::expect_match(conditionMessage(w), "predictor 2 (", fixed = TRUE)
})

testthat::test_that("predict() of a bootstrapped model without newdata predicts the training data", {
  testthat::skip_on_cran()
  skip_if_no_torch()
  set.seed(14)
  m = dnn(Sepal.Length ~ ., data = iris_s, epochs = 2L, bootstrap = 2L, verbose = FALSE, plot = FALSE)
  testthat::expect_equal(predict(m), predict(m, newdata = iris_s))
})

testthat::test_that("e() arguments are evaluated in the formula's environment", {
  testthat::skip_on_cran()
  skip_if_no_torch()
  d = data.frame(x = rnorm(60), g = factor(sample(letters[1:4], 60, TRUE)))
  d$y = d$x + rnorm(60)
  f = function() {
    l = 0.5
    dnn(y ~ x + e(g, lambda = l), data = d, epochs = 1L, verbose = FALSE, plot = FALSE)
  }
  testthat::expect_equal(f()$model_properties$embeddings$args[[1]]$lambda, 0.5)
})

testthat::test_that("the X/Y interface accepts a response with unnamed columns", {
  testthat::skip_on_cran()
  skip_if_no_torch()
  set.seed(15)
  X = matrix(rnorm(120), 60, 2)
  size = rep(10L, 60)
  s = stats::rbinom(60, size, stats::plogis(X[, 1]))
  m = dnn(X = X, Y = cbind(s, size - s), loss = "binomial", epochs = 2L, verbose = FALSE, plot = FALSE)
  testthat::expect_equal(dim(predict(m)), c(60L, 1L))
})

testthat::test_that("bootstrap replicates store row indices instead of copies of the data", {
  testthat::skip_on_cran()
  skip_if_no_torch()
  set.seed(16)
  torch::torch_manual_seed(16L)
  n = 2000
  d = data.frame(matrix(rnorm(n*10), n, 10))
  d$y = d$X1 + rnorm(n)
  size = function(x) {
    f = tempfile(fileext = ".rds")
    on.exit(unlink(f))
    saveRDS(x, f)
    file.size(f)
  }
  m1 = dnn(y ~ ., data = d, epochs = 1L, verbose = FALSE, plot = FALSE)
  m = dnn(y ~ ., data = d, epochs = 1L, bootstrap = 10L, verbose = FALSE, plot = FALSE)
  # every replicate held two copies of the data and its call a third, about 15 single models for B = 10
  testthat::expect_lt(size(m), 4 * size(m1))
  r = m$models[[3]]
  testthat::expect_equal(as.vector(predict(r)), as.vector(predict(r, newdata = d[r$data$indices, ])))
  f = tempfile(fileext = ".rds")
  on.exit(unlink(f))
  saveRDS(m, f)
  m2 = readRDS(f)
  testthat::expect_equal(predict(m2), predict(m))
  r2 = continue_training(m2$models[[3]], epochs = 1L, verbose = FALSE)
  expect_fitted(r2)
})

testthat::test_that("tuning with bootstrap_blocking_variable blocks the folds and subsets the blocks per fold", {
  testthat::skip_on_cran()
  skip_if_no_torch()
  set.seed(17)
  torch::torch_manual_seed(17L)
  n = 90
  d = data.frame(x = rnorm(n))
  d$y = d$x + rnorm(n)
  block = factor(rep(1:6, times = c(5, 10, 15, 20, 25, 15)))
  testthat::expect_message(
    m <- dnn(y ~ x, data = d, lr = tune(values = c(0.005, 0.01)), epochs = 2L, bootstrap = 2L, bootstrap_blocking_variable = block,
             tuning = config_tuning(steps = 1, CV = 3), verbose = FALSE, plot = FALSE),
    "blocked by bootstrap_blocking_variable")
  expect_fitted(m)
})

testthat::test_that("residuals(), fitted(), logLik() and simulate() work on a single bootstrap replicate", {
  testthat::skip_on_cran()
  skip_if_no_torch()
  set.seed(18)
  torch::torch_manual_seed(18L)
  n = 60
  d = data.frame(x = rnorm(n))
  d$y = d$x + rnorm(n)
  d$s = rbinom(n, 5, plogis(d$x))
  d$f = 5 - d$s
  m = dnn(y ~ x, data = d, loss = "gaussian", epochs = 2L, bootstrap = 2L, verbose = FALSE, plot = FALSE)
  r = m$models[[2]]
  rows = r$data$indices
  mu = as.vector(predict(r, newdata = d[rows, ]))
  testthat::expect_equal(as.vector(fitted(r)), mu, tolerance = 1e-5)
  testthat::expect_equal(as.vector(residuals(r)), d$y[rows] - mu, tolerance = 1e-5)
  testthat::expect_equal(dim(simulate(r, nsim = 3)), c(n, 3L))
  testthat::expect_true(is.finite(logLik(r)))
  # binomial also needs the number of trials of the replicate's rows
  m = dnn(cbind(s, f) ~ x, data = d, loss = "binomial", epochs = 2L, bootstrap = 2L, verbose = FALSE, plot = FALSE)
  r = m$models[[2]]
  testthat::expect_equal(as.vector(residuals(r) + fitted(r)), d$s[r$data$indices]/5, tolerance = 1e-5)
  testthat::expect_true(all(round(simulate(r)*5, 6) %in% 0:5))
})

testthat::test_that("continue_training() of a weighted bootstrap on new data drops the old weights", {
  testthat::skip_on_cran()
  skip_if_no_torch()
  set.seed(19)
  torch::torch_manual_seed(19L)
  d = data.frame(x = rnorm(60))
  d$y = d$x + rnorm(60)
  weighted_mse = function(pred, true, weights = NULL) if(is.null(weights)) (pred - true)^2 else weights*(pred - true)^2
  m = dnn(y ~ x, data = d, loss = weighted_mse, weights = rep(1:2, each = 30), epochs = 2L, bootstrap = 2L, verbose = FALSE, plot = FALSE)
  # on the original data the weights are kept
  testthat::expect_true(continue_training(m, epochs = 1L)$models[[1]]$training_properties$has_weights)
  m2 = continue_training(m, epochs = 1L, data = d[31:60, ])
  testthat::expect_null(m2$data$weights)
  testthat::expect_null(m2$data$source) # a copy of the old data and weights
  testthat::expect_null(m2$models[[1]]$data$source$data$weights)
  testthat::expect_false(continue_training(m2, epochs = 1L)$models[[1]]$training_properties$has_weights)
})

testthat::test_that("blocks and weights follow the rows left after NAs are dropped, for every interface", {
  testthat::skip_on_cran()
  skip_if_no_torch()
  set.seed(20)
  torch::torch_manual_seed(20L)
  x = rnorm(60)
  y = x + rnorm(60)
  x[3] = NA
  d = data.frame(x = x, y = y)
  g = factor(rep(c("a", "b", "c"), each = 20))
  w = 1:60
  # w is only carried along, so the loss does not have to use it
  mse = function(pred, true, weights = NULL) (pred - true)^2
  fit = function(...) dnn(..., loss = mse, weights = w, epochs = 1L, bootstrap = 5L, bootstrap_blocking_variable = g, verbose = FALSE, plot = FALSE)
  for(m in list(fit(y ~ x, data = d), fit(X = d["x"], Y = y), fit(y ~ x))) {
    testthat::expect_equal(as.vector(m$data$weights), w[-3])
    for(r in m$models) {
      blocks = table(g[-3][r$data$indices]) / table(g[-3])
      testthat::expect_equal(as.vector(blocks), round(as.vector(blocks)))
    }
    testthat::expect_true(all(is.finite(predict(m, newdata = data.frame(x = 1:2)))))
  }
  # an architecture for mmn(), without Y
  testthat::expect_error(dnn(X = d["x"], bootstrap_blocking_variable = g), NA)
})

testthat::test_that("forked children run single-threaded and refuse to train after the parent trained (#134)", {
  testthat::skip_on_cran()
  testthat::skip_on_os("windows")
  skip_if_no_torch()
  skip_if_not_extended()

  # a fresh session: this one has trained models already; the installed cito is the one under test (see CLAUDE.md)
  script = tempfile(fileext = ".R")
  writeLines(c(
    "library(cito)",
    "set.seed(1)",
    "d = data.frame(matrix(rnorm(20000 * 10), 20000))",
    "d$y = rnorm(20000)",
    "a = torch::torch_randn(1000, 1000)",
    "invisible(a$matmul(a))",
    "r = parallel::mclapply(1:2, function(i) {",
    "  m = dnn(y ~ ., data = d, epochs = 1L, verbose = FALSE, plot = FALSE)",
    "  c(torch::torch_get_num_threads(), nrow(predict(m, newdata = d)))",
    "}, mc.cores = 2)",
    "m = dnn(y ~ ., data = d, epochs = 1L, verbose = FALSE, plot = FALSE)",
    "p = parallel::mclapply(1:2, function(i) nrow(predict(m, newdata = d)), mc.cores = 2)",
    "e = parallel::mclapply(1:2, function(i) tryCatch(dnn(y ~ ., data = d, epochs = 1L, verbose = FALSE, plot = FALSE), error = conditionMessage), mc.cores = 2)",
    "ce = parallel::mclapply(1:2, function(i) tryCatch(conditionalEffects(m), error = conditionMessage), mc.cores = 2)",
    "cat(r[[1]], p[[1]], grepl('forked process', e[[1]]), grepl('forked process', ce[[1]]), sep = ' ')"), script)
  out = system2(file.path(R.home("bin"), "Rscript"), script, stdout = TRUE, stderr = FALSE, timeout = 300)
  unlink(script)
  testthat::expect_equal(tail(out, 1), "1 20000 20000 TRUE TRUE")
})
