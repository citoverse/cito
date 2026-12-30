source("utils.R")

sim_mask = function(n = 300, S = 5) {
  set.seed(4)
  env = data.frame(X.1 = rnorm(n), X.2 = rnorm(n), X.3 = rnorm(n))
  lat = rnorm(n)
  Y = sapply(seq_len(S), function(j) rbinom(n, 1, plogis(env$X.1 * (j - 3) / 2 + (if(j <= 2) 1.5 else -1.5) * lat)))
  colnames(Y) = paste0("sp", seq_len(S))
  list(env = env, Y = Y, y = env$X.1 + env$X.2 + rnorm(n, sd = 0.2))
}

test_that("dnn() with masked predictors keeps NA rows and works through the S3 surface", {
  testthat::skip_on_cran()
  skip_if_no_torch()
  d = sim_mask()
  dat = data.frame(y = d$y, d$env)
  dat$X.2[1:30] = NA
  wrap_dnn(list(formula = y ~ ., data = dat, masking = ~ X.2, epochs = 3L, plot = FALSE, verbose = FALSE))
  fit = dnn(y ~ ., data = dat, masking = ~ X.2 + X.3, epochs = 3L, plot = FALSE, verbose = FALSE)
  expect_equal(nrow(fit$data$X), nrow(dat))
  expect_equal(sum(is.nan(fit$data$X)), 30)
  expect_length(predict(fit, newdata = dat), nrow(dat))
  a = dat
  a$X.2 = NA
  expect_false(anyNA(predict(fit, newdata = a)))
  expect_false(isTRUE(all.equal(predict(fit, newdata = a), predict(fit, newdata = dat))))
  # the validation rows are masked too, so both losses measure the same quantity
  fit = dnn(y ~ ., data = dat, masking = ~ X.2 + X.3, epochs = 2L, validation = 0.2, plot = FALSE, verbose = FALSE)
  expect_equal(ncol(fit$data$val_hidden), 2)
  expect_true(any(fit$data$val_hidden[fit$data$validation, ]))
  fit = continue_training(fit, epochs = 1L, verbose = FALSE)
  expect_equal(sum(is.nan(fit$data$X)), 30)
  # an unknown row must not dilute the conditional effects
  r = fit$conditional_effects$link[[1]]$result
  expect_equal(dim(r)[1], 270)
  expect_true(all(is.finite(sapply(seq_len(dim(r)[2]), function(j) r[, j, j]))))
})

test_that("NA of masked columns stays with its row whatever the row names, and NA responses are not scored", {
  testthat::skip_on_cran()
  skip_if_no_torch()
  d = sim_mask()
  Y = d$Y
  rownames(Y) = paste0("site", seq_len(nrow(Y)))
  Y[5, 4] = NA
  env = d$env
  env$X.2[11:30] = NA
  env$X.3[1] = NA
  fit = dnn(X = env, Y = Y, loss = "bernoulli", masking = ~ . + X.2, epochs = 2L, validation = 0.2, plot = FALSE, verbose = FALSE)
  expect_equal(nrow(fit$data$X), 299)
  expect_equal(sum(is.nan(fit$data$X[, "X.2"])), 20)
  expect_true(all(is.nan(fit$data$X[10:29, "X.2"])))
  expect_true(is.finite(fit$losses$train_l[2]) && is.finite(fit$losses$valid_l[2]))
  dd = data.frame(d$Y, d$env)
  dd$sp1[1:10] = NA
  fit = dnn(cbind(sp1, sp2, sp3) ~ X.1 + X.2, data = dd, loss = "bernoulli", masking = ~ sp1 + sp2, epochs = 2L, plot = FALSE, verbose = FALSE)
  expect_equal(nrow(fit$data$X), 300)
  expect_true(is.finite(fit$losses$train_l[2]))
  expect_equal(nrow(predict(fit, newdata = dd)), 300)
})

test_that("a response given as input is scored only where hidden, and hidden values do not reach the prediction", {
  testthat::skip_on_cran()
  skip_if_no_torch()
  d = sim_mask()
  fit = dnn(X = d$env, Y = d$Y, loss = "bernoulli", masking = ~ ., epochs = 3L, validation = 0.2, plot = FALSE, verbose = FALSE)
  expect_equal(fit$model_properties$masking$resp, 1:5)
  x = torch::torch_tensor(cbind(as.matrix(d$env), d$Y)[1:50, ])
  fit$net$train()
  torch::torch_manual_seed(7)
  o1 = fit$net(x, scored = TRUE)
  h = as.matrix(o1$hidden)
  flipped = x$clone()
  idx = which(h, arr.ind = TRUE)
  for(k in seq_len(nrow(idx))) flipped[idx[k, 1], 3 + idx[k, 2]] = 1 - d$Y[idx[k, 1], idx[k, 2]]
  torch::torch_manual_seed(7)
  o2 = fit$net(flipped, scored = TRUE)
  fit$net$eval()
  expect_true(any(h) && !all(h))
  expect_equal(as.matrix(o1$hidden), as.matrix(o2$hidden))
  expect_equal(as.matrix(o1$pred), as.matrix(o2$pred), tolerance = 1e-6)
  # the fixed validation mask hides something in every validation row
  v = fit$data$validation
  expect_true(all(rowSums(fit$data$val_hidden[v, , drop = FALSE]) > 0))
  expect_false(any(fit$data$val_hidden[-v, ]))
})

test_that("predict() of a dnn() with the response as input conditions on Y", {
  testthat::skip_on_cran()
  skip_if_no_torch()
  d = sim_mask()
  fit = dnn(X = d$env, Y = d$Y, loss = "bernoulli", masking = ~ sp1 + sp2 + sp3, epochs = 3L, plot = FALSE, verbose = FALSE)
  expect_equal(fit$model_properties$masking$resp, 1:3)
  p0 = predict(fit)
  expect_equal(dim(p0), dim(d$Y))
  expect_equal(p0, predict(fit, Y = d$Y * NA))
  Yc = d$Y
  Yc[, 1] = NA
  p1 = predict(fit, Y = Yc[, c("sp2", "sp1")])
  expect_true(all(is.na(p1[, 2])))
  expect_false(anyNA(p1[, c(1, 3:5)]))
  expect_false(isTRUE(all.equal(p0[, 1], p1[, 1])))
  # responses not given as input are always predicted, given ones never
  p2 = predict(fit, Y = d$Y)
  expect_false(anyNA(p2[, 4:5]))
  expect_true(all(is.na(p2[, 1:3])))
  f = tempfile(fileext = ".rds")
  saveRDS(fit, f)
  expect_equal(predict(readRDS(f), Y = Yc), predict(fit, Y = Yc))
  expect_error(continue_training(fit, epochs = 1L, verbose = FALSE), NA)
  expect_warning(summary(fit), "also inputs")
  expect_error(predict(fit, Y = `colnames<-`(d$Y, paste0("x", 1:5))), "no response")
  expect_error(predict(fit, Y = d$Y[, 4:5]), "none of the responses")
})

test_that("dnn() masking refuses what it cannot do", {
  testthat::skip_on_cran()
  skip_if_no_torch()
  d = sim_mask()
  dat = data.frame(d$env, f = factor(sample(letters[1:3], 300, TRUE)), y = d$y)
  expect_error(dnn(y ~ ., data = dat, masking = ~ f, epochs = 1L, plot = FALSE, verbose = FALSE), "numeric")
  expect_error(dnn(y ~ ., data = dat, masking = ~ nope, epochs = 1L, plot = FALSE, verbose = FALSE), "neither")
  expect_error(dnn(y ~ ., data = dat, masking = ~ log(X.1), epochs = 1L, plot = FALSE, verbose = FALSE), "Only names")
  expect_error(dnn(y ~ X.1 + I(X.1^2) + X.2, data = dat, masking = ~ X.1, epochs = 1L, plot = FALSE, verbose = FALSE), "plain terms")
  expect_error(dnn(y ~ X.1 * X.2, data = dat, masking = ~ X.1, epochs = 1L, plot = FALSE, verbose = FALSE), "plain terms")
  expect_error(dnn(y ~ ., data = dat, masking = ~ ., epochs = 1L, plot = FALSE, verbose = FALSE), "several response")
  expect_error(dnn(cbind(sp1, sp2) ~ X.1, data = data.frame(d$Y, d$env), loss = "bernoulli", masking = ~ ., weights = rep(1, 300), epochs = 1L, plot = FALSE, verbose = FALSE), "weights")
  expect_error(dnn(X = d$env, Y = d$Y[, 1:2], loss = "cross-entropy", masking = ~ ., epochs = 1L, plot = FALSE, verbose = FALSE), "elementwise")
  dd = data.frame(d$Y, d$env)
  expect_error(dnn(cbind(sp1, sp2) ~ X.1 + sp1, data = dd, loss = "bernoulli", masking = ~ X.1, epochs = 1L, plot = FALSE, verbose = FALSE), "also predictors")
  fit = dnn(y ~ ., data = dat, epochs = 1L, plot = FALSE, verbose = FALSE)
  expect_error(predict(fit, Y = d$Y), "masking")
  expect_error(suppressWarnings(mmn(y ~ dnn(~ X.1, data = env, masking = ~ X.1), dataList = list(y = matrix(d$y), env = d$env), epochs = 1L, plot = FALSE, verbose = FALSE)), "inside mmn")
})

test_that("mmn() hides whole modalities, and NA rows of a masked modality are unknown", {
  testthat::skip_on_cran()
  skip_if_no_torch()
  d = sim_mask()
  img = array(rnorm(300 * 4 * 4), c(300, 1, 4, 4))
  b = d$env[, "X.3", drop = FALSE]
  b$X.3[1:20] = NA
  dl = list(y = matrix(d$y), env = d$env[, 1:2], b = b, img = img)
  arch = create_architecture(conv(2), linear(4))
  pars = list(formula = y ~ dnn(~ ., data = env) + dnn(~ X.3, data = b) + cnn(X = img, architecture = arch),
              dataList = dl, masking = ~ b + img, epochs = 2L, plot = FALSE, verbose = FALSE)
  fit = do.call(mmn, pars)
  expect_equal(fit$model_properties$masking$masked, c(FALSE, TRUE, TRUE))
  expect_equal(nrow(predict(fit)), 300)
  nd = dl
  nd$img[] = NA
  nd2 = nd
  nd2$b$X.3 = NA
  p1 = predict(fit, newdata = nd)
  p2 = predict(fit, newdata = nd2)
  expect_false(anyNA(p2))
  nd3 = nd2
  nd3$b$X.3 = 0
  nd3$b$X.3[1] = NA
  expect_equal(p2[1, ], predict(fit, newdata = nd3)[1, ])
  expect_false(isTRUE(all.equal(p1, p2)))
  expect_error(summary(fit, n_permute = 2L), NA)
  f = tempfile(fileext = ".rds")
  saveRDS(fit, f)
  expect_equal(predict(readRDS(f), newdata = nd2), p2)
  expect_error(continue_training(fit, epochs = 1L, verbose = FALSE), NA)
  pars$masking = ~ nope
  expect_error(do.call(mmn, pars), "names no modality, predictor")
})


test_that("a masked dnn() keeps the own lambda of embeddings and fixed effects", {
  testthat::skip_on_cran()
  skip_if_no_torch()
  set.seed(1)
  d = data.frame(y = rnorm(100), x = rnorm(100), w = rnorm(100), g = factor(sample(letters[1:4], 100, TRUE)))
  fit = dnn(y ~ x + fe(w) + e(g, lambda = 0.5, alpha = 1), data = d, masking = ~ x, lambda = 0.01,
            epochs = 2L, verbose = FALSE, plot = FALSE)
  groups = cito:::penalty_groups(fit, fit$net$named_parameters())
  own = Filter(function(g) any(grepl("e_1", g$names)), groups)
  expect_length(own, 1)
  expect_equal(own[[1]]$lambda, 0.5)
  expect_true("inner.e_1.weight" %in% names(own[[1]]$params))
})

test_that("simulate(), logLik(), residuals(), intervals and permutation importance work with the response as input", {
  testthat::skip_on_cran()
  skip_if_no_torch()
  set.seed(2)
  X = matrix(rnorm(400), 200, 2, dimnames = list(NULL, c("a", "b")))
  Y = sapply(1:3, function(j) rpois(200, exp(0.3 * X[, 1] + 0.2 * j * X[, 2])))
  colnames(Y) = paste0("sp", 1:3)
  Y[sample(length(Y), 30)] = NA
  fit = dnn(X = X, Y = Y, loss = "poisson", masking = ~ ., epochs = 3L, verbose = FALSE, plot = FALSE)
  ll = logLik(fit)
  expect_true(is.finite(as.numeric(ll)))
  expect_equal(dim(simulate(fit, nsim = 2)), c(200, 3, 2))
  expect_equal(sum(is.na(residuals(fit, type = "pearson"))), 30)
  expect_true(all(is.finite(predict(fit, newdata = X, interval = "prediction")$upr)))
  imp = suppressWarnings(summary(fit, importance = "permutation"))$importance
  expect_true(all(is.finite(as.matrix(imp[, -1]))))
})

mmn_species = function(n, loading, seed) {
  set.seed(seed)
  K = 6
  env = data.frame(b1 = rnorm(n), b2 = rnorm(n))
  img = array(rnorm(n * 36, sd = 0.3), c(n, 1, 6, 6))
  s = rnorm(n)
  img[, 1, 2:5, 2:5] = img[, 1, 2:5, 2:5] + s
  eta = as.matrix(env) %*% matrix(rnorm(2 * K, sd = 0.8), 2, K) + outer(s, rnorm(K, sd = 0.8)) +
    matrix(rnorm(n), n, 1) %*% matrix(rnorm(K, sd = loading), 1, K)
  list(Y = matrix(rbinom(n * K, 1, pnorm(eta)), n, K, dimnames = list(NULL, paste0("sp", 1:K))), env = env, img = img)
}

test_that("mmn() with the response as input predicts a species better given the others, and masks single predictors", {
  testthat::skip_on_cran()
  skip_if_no_torch()
  skip_if_not_extended()
  d = mmn_species(1500, 2, 1)
  tr = 1:1200
  te = 1201:1500
  arch = create_architecture(conv(2), linear(8))
  torch::torch_manual_seed(1)
  fit = mmn(Y ~ dnn(~ ., data = env, hidden = 16L) + cnn(X = img, architecture = arch),
            dataList = list(Y = d$Y[tr, ], env = d$env[tr, ], img = d$img[tr, , , , drop = FALSE]),
            loss = "bernoulli", masking = ~ . + b1 + img, epochs = 40L, lr = 0.01, optimizer = "adam",
            validation = 0.1, verbose = FALSE, plot = FALSE)
  nd = list(env = d$env[te, ], img = d$img[te, , , , drop = FALSE])
  Y = d$Y[te, ]
  ll = function(p) -mean(Y * log(p) + (1 - Y) * log(1 - p))
  cond = sapply(1:6, function(j) {
    Yg = Y
    Yg[, j] = NA
    predict(fit, newdata = nd, Y = Yg, type = "response")[, j]
  })
  expect_lt(ll(cond), ll(predict(fit, newdata = nd, type = "response")) - 0.03)
  expect_true(all(is.na(predict(fit, newdata = nd, Y = Y))))
  nd$env$b1 = NA
  expect_false(anyNA(predict(fit, newdata = nd)))
})

test_that("mmn() masking of predictors and responses works through the S3 surface and refuses what it cannot do", {
  testthat::skip_on_cran()
  skip_if_no_torch()
  d = mmn_species(200, 1, 2)
  d$Y[sample(length(d$Y), 40)] = NA
  arch = create_architecture(conv(2), linear(4))
  pars = list(formula = Y ~ dnn(~ ., data = env) + cnn(X = img, architecture = arch),
              dataList = list(Y = d$Y, env = d$env, img = d$img), loss = "bernoulli", masking = ~ sp1 + sp2 + b2,
              epochs = 2L, validation = 0.2, plot = FALSE, verbose = FALSE)
  fit = do.call(mmn, pars)
  expect_equal(fit$model_properties$masking$resp, 1:2)
  expect_equal(fit$model_properties$masking$pred_cols[[1]], 2L)
  Yg = d$Y[, 1:2]
  p = predict(fit, Y = Yg)
  expect_equal(as.vector(is.na(p[, 1:2])), as.vector(!is.na(Yg)))
  expect_false(anyNA(p[, 3:6]))
  expect_warning(summary(fit, n_permute = 2L), "also inputs")
  f = tempfile(fileext = ".rds")
  saveRDS(fit, f)
  expect_equal(predict(readRDS(f), Y = Yg), p)
  expect_error(continue_training(fit, epochs = 1L, verbose = FALSE), NA)
  complete = list(Y = replace(d$Y, is.na(d$Y), 0L), env = d$env, img = d$img)
  expect_error(predict(do.call(mmn, modifyList(pars, list(masking = ~ img, dataList = complete))), Y = Yg), "needs a model")
  expect_error(do.call(mmn, modifyList(pars, list(loss = "mvp"))), "elementwise")
  d2 = d
  d2$Y[, 3] = NA
  expect_error(do.call(mmn, modifyList(pars, list(dataList = list(Y = d2$Y, env = d$env, img = d$img)))), "never observed")
})

test_that("cnn() with the response as input works through the S3 surface and refuses what it cannot do", {
  testthat::skip_on_cran()
  skip_if_no_torch()
  d = mmn_species(200, 1, 3)
  d$Y[sample(length(d$Y), 40)] = NA
  arch = create_architecture(conv(2), linear(4))
  pars = list(X = d$img, Y = d$Y, architecture = arch, loss = "bernoulli", masking = ~ .,
              epochs = 2L, validation = 0.2, plot = FALSE, verbose = FALSE)
  wrap_cnn(pars)
  fit = do.call(cnn, pars)
  expect_equal(fit$model_properties$masking$resp, 1:6)
  expect_output(print(fit), "responses given as input")
  Yg = d$Y
  Yg[, 1] = NA
  p = predict(fit, Y = Yg)
  expect_equal(as.vector(is.na(p)), as.vector(!is.na(Yg)))
  expect_equal(dim(predict(fit, return_embeddings = TRUE)), c(200L, 32L))
  f = tempfile(fileext = ".rds")
  saveRDS(fit, f)
  expect_equal(predict(readRDS(f), Y = Yg), p)
  sub = modifyList(pars, list(masking = ~ sp2 + sp4))
  fit2 = do.call(cnn, modifyList(sub, list(Y = replace(d$Y, is.na(d$Y), 0L))))
  expect_equal(fit2$model_properties$masking$resp, c(2L, 4L))
  expect_true(all(is.na(predict(fit2, Y = d$Y[, c("sp2", "sp4")])[, c(2, 4)][!is.na(d$Y[, c(2, 4)])])))
  # NA in a response that is not an input is not scored
  expect_true(all(is.finite(do.call(cnn, sub)$losses$train_l)))
  expect_error(do.call(cnn, modifyList(pars, list(masking = ~ b1))), "names response columns only")
  expect_error(do.call(cnn, modifyList(pars, list(Y = d$Y[, 1, drop = FALSE]))), "several response columns")
  expect_error(do.call(cnn, modifyList(pars, list(loss = "mvp"))), "elementwise")
  expect_error(predict(do.call(cnn, modifyList(pars, list(masking = NULL, Y = replace(d$Y, is.na(d$Y), 0L)))), Y = Yg), "needs a model")
  expect_warning(mmn(Y ~ cnn(X = img, architecture = arch, masking = ~ .), dataList = list(Y = replace(d$Y, is.na(d$Y), 0L), img = d$img),
                     loss = "bernoulli", epochs = 1L, plot = FALSE, verbose = FALSE), "'masking' here has no effect")
})

test_that("cnn() with the response as input predicts a species better given the others, also after transfer()", {
  testthat::skip_on_cran()
  skip_if_no_torch()
  skip_if_not_extended()
  d = mmn_species(1500, 2, 1)
  tr = 1:1200
  te = 1201:1500
  torch::torch_manual_seed(1)
  fit = cnn(d$img[tr, , , , drop = FALSE], d$Y[tr, ], create_architecture(conv(4), linear(16)), loss = "bernoulli",
            masking = ~ ., epochs = 40L, lr = 0.01, optimizer = "adam", validation = 0.1, verbose = FALSE, plot = FALSE)
  nd = d$img[te, , , , drop = FALSE]
  Y = d$Y[te, ]
  ll = function(p) -mean(Y * log(p) + (1 - Y) * log(1 - p))
  cond = sapply(1:6, function(j) {
    Yg = Y
    Yg[, j] = NA
    predict(fit, nd, Y = Yg, type = "response")[, j]
  })
  expect_lt(ll(cond), ll(predict(fit, nd, type = "response")) - 0.03)
  img3 = array(rnorm(60 * 3 * 32 * 32), c(60, 3, 32, 32))
  tf = cnn(img3, d$Y[1:60, ], create_architecture(transfer("resnet18", pretrained = FALSE), linear(8)), loss = "bernoulli",
           masking = ~ ., epochs = 1L, verbose = FALSE, plot = FALSE)
  expect_equal(dim(predict(tf, img3, Y = d$Y[1:60, ])), c(60L, 6L))
})

test_that("masking works with bootstrap and with hyperparameter tuning", {
  testthat::skip_on_cran()
  skip_if_no_torch()
  d = sim_mask(n = 150)
  Yg = d$Y
  Yg[, 1] = NA
  b = dnn(X = d$env, Y = d$Y, loss = "bernoulli", masking = ~ ., epochs = 2L, bootstrap = 2L, plot = FALSE, verbose = FALSE)
  expect_true(all(vapply(b$models, function(m) identical(m$model_properties$masking$resp, 1:5), logical(1))))
  p = predict(b, newdata = d$env, Y = Yg, type = "response")
  expect_true(all(is.na(p[, -1])) && all(is.finite(p[, 1])))
  expect_false(isTRUE(all.equal(p[, 1], predict(b, newdata = d$env, type = "response")[, 1])))
  expect_warning(summary(b$models[[1]]), "also inputs")
  m = dnn(X = d$env, Y = d$Y, loss = "bernoulli", masking = ~ . + X.2, epochs = 2L, lr = tune(0.001, 0.01),
          tuning = config_tuning(steps = 2L, CV = 2L), plot = FALSE, verbose = FALSE)
  expect_s3_class(m, "citodnn")
  expect_equal(m$model_properties$masking$resp, 1:5)
  expect_true(all(is.finite(m$tuning$test)))
  # a fold is scored on the hidden cells only: the given responses do not enter the score
  fl = fold_loss(m, d$env[1:50, ], torch::torch_tensor(d$Y[1:50, ]), NULL, "cpu")
  expect_true(is.finite(fl) && fl > 0)
})

test_that("the validation loss is the pooled mean over the scored cells, also with NA in a response that is not an input", {
  testthat::skip_on_cran()
  skip_if_no_torch()
  set.seed(2)
  n = 400
  d = data.frame(a = rnorm(n), b = rnorm(n))
  d$y1 = d$a + rnorm(n, sd = 0.5)
  d$y2 = d$b + rnorm(n, sd = 0.5)
  d$y3 = d$a - d$b + rnorm(n, sd = 0.5)
  d$y3[sample(n, 200)] = NA
  f = dnn(cbind(y1, y2, y3) ~ a + b, data = d, loss = "mse", epochs = 3L, validation = 0.3, masking = ~ y1 + y2, batchsize = 50L, verbose = FALSE, plot = FALSE)
  v = f$data$validation
  vh = f$data$val_hidden[v, , drop = FALSE]
  given = as.matrix(d[v, c("y1", "y2")])
  given[vh] = NA
  f$use_model_epoch = "last"
  pv = predict(f, newdata = d[v, ], Y = given)
  Yv = as.matrix(d[v, c("y1", "y2", "y3")])
  scored = cbind(vh, !is.na(Yv[, 3]))
  expect_equal(tail(f$losses$valid_l, 1), mean(((pv - Yv)^2)[scored]), tolerance = 1e-4)
})

test_that("masked predictors alone keep the training scheme in the validation mask", {
  testthat::skip_on_cran()
  skip_if_no_torch()
  set.seed(3)
  n = 2000
  d = data.frame(a = rnorm(n), b = rnorm(n), c = rnorm(n))
  d$y = d$a + d$b + rnorm(n)
  f = dnn(y ~ ., data = d, masking = ~ a + b, epochs = 1L, validation = 0.5, verbose = FALSE, plot = FALSE)
  vh = f$data$val_hidden[f$data$validation, , drop = FALSE]
  expect_equal(length(f$data$validation), n / 2)
  # p ~ U(0,1) per row: half of the cells hidden, a third of the rows with nothing hidden
  expect_equal(mean(vh), 0.5, tolerance = 0.05)
  expect_equal(mean(rowSums(vh) == 0), 1 / 3, tolerance = 0.05)
})

test_that("metrics of a response-as-input model score only hidden cells", {
  testthat::skip_on_cran()
  skip_if_no_torch()
  d = sim_mask()
  fit = dnn(X = d$env, Y = d$Y, loss = "bernoulli", masking = ~ ., epochs = 1L, validation = 0.3, metrics = "logloss", verbose = FALSE, plot = FALSE)
  hidden = matrix(c(TRUE, FALSE, FALSE, TRUE), 2, 2)
  out = list(pred = torch::torch_zeros(2, 2), hidden = torch::torch_tensor(hidden))
  b = metric_batch(fit, out, torch::torch_ones(2, 2))
  expect_equal(is.na(b$true), !hidden)
  expect_true(all(is.finite(fit$metrics$value)))
})

test_that("type = 'class' with the response as input gives the 0/1 matrix of a multi-response bernoulli model", {
  skip_if_no_torch()
  set.seed(1)
  n = 40L
  img = array(rnorm(n * 3 * 5 * 5), c(n, 3, 5, 5))
  Y2 = matrix(rbinom(n * 2, 1, 0.5), n, 2, dimnames = list(NULL, c("a", "b")))
  m = mmn(Y2 ~ cnn(X = img, architecture = create_architecture(conv(2), linear(5))), dataList = list(Y2 = Y2, img = img),
          loss = "bernoulli", epochs = 1L, batchsize = 16L, plot = FALSE, verbose = FALSE, masking = ~ a + b)
  p = predict(m, type = "class")
  expect_true(is.matrix(p))
  expect_true(all(p %in% c(0, 1)))
})
