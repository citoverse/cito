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
  fit = dnn(X = cbind(env, Y), Y = Y, loss = "bernoulli", masking = ~ X.2, epochs = 2L, validation = 0.2, plot = FALSE, verbose = FALSE)
  expect_equal(nrow(fit$data$X), 299)
  expect_equal(sum(is.nan(fit$data$X[, "X.2"])), 20)
  expect_true(all(is.nan(fit$data$X[10:29, "X.2"])))
  expect_true(is.finite(fit$losses$train_l[2]) && is.finite(fit$losses$valid_l[2]))
  dd = data.frame(d$Y, d$env)
  dd$sp1[1:10] = NA
  # naming the response inputs in masking as well changes nothing
  fit = dnn(cbind(sp1, sp2, sp3) ~ X.1 + X.2 + sp1 + sp2, data = dd, loss = "bernoulli", masking = ~ sp1 + sp2, epochs = 2L, plot = FALSE, verbose = FALSE)
  expect_equal(fit$model_properties$masking$resp, 1:2)
  expect_equal(nrow(fit$data$X), 300)
  expect_true(is.finite(fit$losses$train_l[2]))
  expect_equal(nrow(predict(fit, newdata = dd)), 300)
})

test_that("a response given as input is scored only where hidden, and hidden values do not reach the prediction", {
  testthat::skip_on_cran()
  skip_if_no_torch()
  d = sim_mask()
  fit = dnn(X = cbind(d$env, d$Y), Y = d$Y, loss = "bernoulli", epochs = 3L, validation = 0.2, plot = FALSE, verbose = FALSE)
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

test_that("predict() of a dnn() with the responses as predictors conditions on the responses in newdata", {
  testthat::skip_on_cran()
  skip_if_no_torch()
  d = sim_mask()
  dd = data.frame(d$env, d$Y)
  fit = dnn(cbind(sp1, sp2, sp3, sp4, sp5) ~ X.1 + X.2 + X.3 + sp1 + sp2 + sp3, data = dd, loss = "bernoulli", epochs = 3L, plot = FALSE, verbose = FALSE)
  expect_equal(fit$model_properties$masking$resp, 1:3)
  expect_output(print(fit), "sp1 \\+ sp2 \\+ sp3, data = dd")
  expect_output(print(fit), "Responses as input, hidden at random in training: sp1, sp2, sp3")
  p0 = predict(fit)
  expect_equal(dim(p0), dim(d$Y))
  expect_equal(unname(p0), unname(predict(fit, newdata = d$env)))
  expect_equal(unname(p0), unname(predict(fit, newdata = data.frame(d$env, sp1 = NA, sp2 = NA, sp3 = NA))))
  # sp2 given, sp1 NA, sp3 absent: sp1 and sp3 are predicted given sp2
  nd = data.frame(d$env, sp2 = d$Y[, "sp2"], sp1 = NA)
  p1 = predict(fit, newdata = nd)
  expect_true(all(is.na(p1[, 2])))
  expect_false(anyNA(p1[, c(1, 3:5)]))
  expect_false(isTRUE(all.equal(p0[, 1], p1[, 1])))
  # responses that are no predictors are always predicted, given ones never
  p2 = expect_warning(predict(fit, newdata = dd), "Every response input")
  expect_false(anyNA(p2[, 4:5]))
  expect_true(all(is.na(p2[, 1:3])))
  f = tempfile(fileext = ".rds")
  saveRDS(fit, f)
  expect_equal(predict(readRDS(f), newdata = nd), p1)
  expect_error(continue_training(fit, epochs = 1L, verbose = FALSE), NA)
  expect_warning(summary(fit), "also predictors")
  # xAI on data that holds the responses refers to the unconditional prediction
  expect_equal(suppressWarnings(PDP(fit, variable = "X.1", data = dd, plot = FALSE))[[1]]$data,
               suppressWarnings(PDP(fit, variable = "X.1", data = transform(dd, sp1 = NA, sp2 = NA, sp3 = NA), plot = FALSE))[[1]]$data)
})

test_that("dnn() masking refuses what it cannot do", {
  testthat::skip_on_cran()
  skip_if_no_torch()
  d = sim_mask()
  dat = data.frame(d$env, f = factor(sample(letters[1:3], 300, TRUE)), y = d$y)
  expect_error(dnn(y ~ ., data = dat, masking = ~ f, epochs = 1L, plot = FALSE, verbose = FALSE), "numeric")
  expect_error(dnn(y ~ ., data = dat, masking = ~ nope, epochs = 1L, plot = FALSE, verbose = FALSE), "no numeric predictor")
  expect_error(dnn(y ~ ., data = dat, masking = ~ log(X.1), epochs = 1L, plot = FALSE, verbose = FALSE), "Only names")
  expect_error(dnn(y ~ X.1 + I(X.1^2) + X.2, data = dat, masking = ~ X.1, epochs = 1L, plot = FALSE, verbose = FALSE), "plain terms")
  expect_error(dnn(y ~ X.1 * X.2, data = dat, masking = ~ X.1, epochs = 1L, plot = FALSE, verbose = FALSE), "plain terms")
  # '.' masks the numeric predictors that enter as plain terms
  expect_equal(dnn(y ~ ., data = dat, masking = ~ ., epochs = 1L, plot = FALSE, verbose = FALSE)$model_properties$masking$names, c("X.1", "X.2", "X.3"))
  dd = data.frame(d$Y, d$env)
  expect_error(dnn(sp1 ~ X.1 + sp1, data = dd, loss = "bernoulli", epochs = 1L, plot = FALSE, verbose = FALSE), "several response")
  expect_error(dnn(cbind(sp1, sp2) ~ X.1, data = dd, loss = "bernoulli", masking = ~ sp1, epochs = 1L, plot = FALSE, verbose = FALSE), "no predictors")
  expect_error(dnn(cbind(sp1, sp2) ~ X.1 + log(sp1 + 1), data = dd, loss = "bernoulli", epochs = 1L, plot = FALSE, verbose = FALSE), "plain term")
  expect_error(dnn(cbind(sp1, sp2) ~ X.1 + sp1 + sp2, data = dd, loss = "bernoulli", weights = rep(1, 300), epochs = 1L, plot = FALSE, verbose = FALSE), "weights")
  expect_error(dnn(X = cbind(d$env, d$Y[, 1:2]), Y = d$Y[, 1:2], loss = "cross-entropy", epochs = 1L, plot = FALSE, verbose = FALSE), "elementwise")
  expect_error(dnn(X = cbind(d$env, sp1 = 1 - d$Y[, 1]), Y = d$Y[, 1:2], loss = "bernoulli", epochs = 1L, plot = FALSE, verbose = FALSE), "must equal")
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


test_that("a masked dnn() keeps the own lambda of embeddings", {
  testthat::skip_on_cran()
  skip_if_no_torch()
  set.seed(1)
  d = data.frame(y = rnorm(100), x = rnorm(100), w = rnorm(100), g = factor(sample(letters[1:4], 100, TRUE)))
  fit = dnn(y ~ x + w + e(g, lambda = 0.5, alpha = 1), data = d, masking = ~ x, lambda = 0.01,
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
  fit = dnn(X = cbind(X, Y), Y = Y, loss = "poisson", epochs = 3L, verbose = FALSE, plot = FALSE)
  ll = logLik(fit)
  expect_true(is.finite(as.numeric(ll)))
  expect_equal(dim(simulate(fit, nsim = 2)), c(200, 3, 2))
  expect_equal(sum(is.na(residuals(fit, type = "pearson"))), 30)
  expect_true(all(is.finite(predict(fit, newdata = X, interval = "prediction")$upr)))
  expect_error(predict(fit, newdata = data.frame(X, Y), interval = "prediction"), "unconditional")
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
  fit = mmn(Y ~ dnn(~ ., data = env, hidden = 16L) + cnn(X = img, architecture = arch) + dnn(~ ., data = Y),
            dataList = list(Y = d$Y[tr, ], env = d$env[tr, ], img = d$img[tr, , , , drop = FALSE]),
            loss = "bernoulli", masking = ~ b1 + img, epochs = 40L, lr = 0.01, optimizer = "adam",
            validation = 0.1, verbose = FALSE, plot = FALSE)
  nd = list(env = d$env[te, ], img = d$img[te, , , , drop = FALSE])
  Y = d$Y[te, ]
  ll = function(p) -mean(Y * log(p) + (1 - Y) * log(1 - p))
  cond = sapply(1:6, function(j) {
    Yg = Y
    Yg[, j] = NA
    predict(fit, newdata = c(nd, list(Y = Yg)), type = "response")[, j]
  })
  expect_lt(ll(cond), ll(predict(fit, newdata = nd, type = "response")) - 0.03)
  expect_true(all(is.na(suppressWarnings(predict(fit, newdata = c(nd, list(Y = Y)))))))
  nd$env$b1 = NA
  expect_false(anyNA(predict(fit, newdata = nd)))
})

test_that("mmn() masking of predictors and responses works through the S3 surface and refuses what it cannot do", {
  testthat::skip_on_cran()
  skip_if_no_torch()
  d = mmn_species(200, 1, 2)
  d$Y[sample(length(d$Y), 40)] = NA
  arch = create_architecture(conv(2), linear(4))
  pars = list(formula = Y ~ dnn(~ ., data = env) + cnn(X = img, architecture = arch) + dnn(~ sp1 + sp2, data = Y),
              dataList = list(Y = d$Y, env = d$env, img = d$img), loss = "bernoulli", masking = ~ b2,
              epochs = 2L, validation = 0.2, plot = FALSE, verbose = FALSE)
  fit = do.call(mmn, pars)
  expect_equal(fit$model_properties$masking$resp, 1:2)
  expect_equal(fit$model_properties$masking$pred_cols[[1]], 2L)
  expect_equal(fit$model_properties$masking$masked, c(FALSE, FALSE))
  Yg = d$Y[, 1:2]
  nd = list(env = d$env, img = d$img, Y = Yg)
  p = predict(fit, newdata = nd)
  expect_equal(as.vector(is.na(p[, 1:2])), as.vector(!is.na(Yg)))
  expect_false(anyNA(p[, 3:6]))
  expect_false(anyNA(predict(fit)))
  expect_warning(summary(fit, n_permute = 2L), "also predictors")
  f = tempfile(fileext = ".rds")
  saveRDS(fit, f)
  expect_equal(predict(readRDS(f), newdata = nd), p)
  expect_error(continue_training(fit, epochs = 1L, verbose = FALSE), NA)
  # naming the response inputs in masking as well changes nothing, '.' masks the modalities
  fit2 = do.call(mmn, modifyList(pars, list(masking = ~ . + sp1 + sp2, epochs = 1L)))
  expect_equal(fit2$model_properties$masking$resp, 1:2)
  expect_equal(fit2$model_properties$masking$masked, c(TRUE, TRUE))
  expect_error(do.call(mmn, modifyList(pars, list(formula = Y ~ dnn(~ ., data = env) + cnn(X = img, architecture = arch), masking = ~ sp1))), "no inputs")
  mix = list(Y = d$Y, mix = data.frame(d$env, d$Y), img = d$img)
  expect_error(do.call(mmn, modifyList(pars, list(formula = Y ~ cnn(X = img, architecture = arch) + dnn(~ ., data = mix), dataList = mix, masking = NULL))), "responses only")
  expect_error(do.call(mmn, modifyList(pars, list(formula = Y ~ dnn(~ ., data = Y), masking = NULL))), "besides the responses")
  expect_error(do.call(mmn, modifyList(pars, list(loss = "mvp"))), "elementwise")
  d2 = d
  d2$Y[, 3] = NA
  expect_error(do.call(mmn, modifyList(pars, list(dataList = list(Y = d2$Y, env = d$env, img = d$img)))), "never observed")
})

test_that("mmn() with images and the responses as input predicts a species better given the others, also after transfer()", {
  testthat::skip_on_cran()
  skip_if_no_torch()
  skip_if_not_extended()
  d = mmn_species(1500, 2, 1)
  tr = 1:1200
  te = 1201:1500
  torch::torch_manual_seed(1)
  fit = mmn(Y ~ cnn(X = img, architecture = create_architecture(conv(4), linear(16))) + dnn(~ ., data = Y),
            dataList = list(Y = d$Y[tr, ], img = d$img[tr, , , , drop = FALSE]), loss = "bernoulli",
            epochs = 40L, lr = 0.01, optimizer = "adam", validation = 0.1, verbose = FALSE, plot = FALSE)
  nd = list(img = d$img[te, , , , drop = FALSE])
  Y = d$Y[te, ]
  ll = function(p) -mean(Y * log(p) + (1 - Y) * log(1 - p))
  cond = sapply(1:6, function(j) {
    Yg = Y
    Yg[, j] = NA
    predict(fit, newdata = c(nd, list(Y = Yg)), type = "response")[, j]
  })
  expect_lt(ll(cond), ll(predict(fit, newdata = nd, type = "response")) - 0.03)
  img3 = array(rnorm(60 * 3 * 32 * 32), c(60, 3, 32, 32))
  tf = mmn(Y ~ cnn(X = img3, architecture = create_architecture(transfer("resnet18", pretrained = FALSE), linear(8))) + dnn(~ ., data = Y),
           dataList = list(Y = d$Y[1:60, ], img3 = img3), loss = "bernoulli", epochs = 1L, verbose = FALSE, plot = FALSE)
  expect_equal(dim(suppressWarnings(predict(tf, newdata = list(img3 = img3, Y = d$Y[1:60, ])))), c(60L, 6L))
})

test_that("masking works with bootstrap and with hyperparameter tuning", {
  testthat::skip_on_cran()
  skip_if_no_torch()
  d = sim_mask(n = 150)
  Yg = d$Y
  Yg[, 1] = NA
  b = dnn(X = cbind(d$env, d$Y), Y = d$Y, loss = "bernoulli", epochs = 2L, bootstrap = 2L, plot = FALSE, verbose = FALSE)
  expect_true(all(vapply(b$models, function(m) identical(m$model_properties$masking$resp, 1:5), logical(1))))
  p = predict(b, newdata = data.frame(d$env, Yg), type = "response")
  expect_true(all(is.na(p[, -1])) && all(is.finite(p[, 1])))
  expect_false(isTRUE(all.equal(p[, 1], predict(b, newdata = d$env, type = "response")[, 1])))
  expect_equal(dim(predict(b)), dim(d$Y))
  expect_false(anyNA(predict(b)))
  expect_warning(summary(b$models[[1]]), "also predictors")
  m = dnn(X = cbind(d$env, d$Y), Y = d$Y, loss = "bernoulli", masking = ~ X.2, epochs = 2L, lr = tune(0.001, 0.01),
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
  f = dnn(cbind(y1, y2, y3) ~ a + b + y1 + y2, data = d, loss = "mse", epochs = 3L, validation = 0.3, batchsize = 50L, verbose = FALSE, plot = FALSE)
  v = f$data$validation
  vh = f$data$val_hidden[v, , drop = FALSE]
  given = as.matrix(d[v, c("y1", "y2")])
  given[vh] = NA
  f$use_model_epoch = "last"
  nd = d[v, ]
  nd[, c("y1", "y2")] = given
  pv = predict(f, newdata = nd)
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
  fit = dnn(X = cbind(d$env, d$Y), Y = d$Y, loss = "bernoulli", epochs = 1L, validation = 0.3, metrics = "logloss", verbose = FALSE, plot = FALSE)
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
  m = mmn(Y2 ~ cnn(X = img, architecture = create_architecture(conv(2), linear(5))) + dnn(~ ., data = Y2), dataList = list(Y2 = Y2, img = img),
          loss = "bernoulli", epochs = 1L, batchsize = 16L, plot = FALSE, verbose = FALSE)
  p = predict(m, type = "class")
  expect_true(is.matrix(p))
  expect_true(all(p %in% c(0, 1)))
})

test_that("responses as predictors: unnamed copies, fe(), '.', non-syntactic names, no other predictor, transformed responses", {
  testthat::skip_on_cran()
  skip_if_no_torch()
  d = sim_mask(n = 200)
  dd = data.frame(d$env, d$Y)
  fit = function(...) dnn(..., loss = "bernoulli", epochs = 1L, plot = FALSE, verbose = FALSE)
  # a response under another name would reach the network unmasked
  Yu = unname(d$Y)
  expect_error(fit(X = cbind(d$env, Yu), Y = Yu), "equals response column")
  expect_error(mmn(Y ~ dnn(~ ., data = env) + dnn(~ ., data = Y), dataList = list(Y = Yu, env = d$env), loss = "bernoulli",
                   epochs = 1L, plot = FALSE, verbose = FALSE), "equals response column")
  expect_error(fit(cbind(sp1, sp2, sp3) ~ X.1 + fe(X.2) + sp1 + sp2 + sp3, data = dd), "fe\\(\\) is not available")
  m = suppressWarnings(fit(cbind(sp1, sp2, sp3) ~ . + sp1 + sp2 + sp3, data = dd[, 1:6]))
  expect_equal(colnames(m$data$X), c("X.1", "X.2", "X.3"))
  expect_equal(m$model_properties$masking$resp, 1:3)
  Yb = `colnames<-`(d$Y, c("Parus major", "Sitta europaea", "Turdus merula", "Erithacus rubecula", "Fringilla coelebs"))
  m = fit(X = cbind(`colnames<-`(d$env, c("bio-1", "bio-2", "bio-3")), Yb), Y = Yb)
  expect_equal(length(m$model_properties$masking$resp), 5L)
  expect_equal(ncol(m$data$X), 3L)
  m = fit(cbind(sp1, sp2, sp3) ~ sp1 + sp2 + sp3, data = dd)
  expect_equal(ncol(m$data$X), 0L)
  expect_equal(dim(predict(m, newdata = transform(dd, sp1 = NA))), c(200L, 3L))
  expect_error(dnn(cbind(log(sp1 + 1), sp2) ~ X.1 + sp1 + sp2, data = dd, loss = "mse", epochs = 1L, plot = FALSE, verbose = FALSE), "untransformed")
  # '.' in masking leaves out predictors that also enter an interaction
  expect_equal(dnn(y ~ X.1 * X.2 + X.3, data = data.frame(d$env, y = d$y), masking = ~ ., epochs = 1L, plot = FALSE, verbose = FALSE)$model_properties$masking$names, "X.3")
  # NA responses keep their rows also without data =
  sp1 = d$Y[, 1]
  sp2 = replace(d$Y[, 2], 1:5, NA)
  X.1 = d$env$X.1
  expect_equal(nrow(fit(cbind(sp1, sp2) ~ X.1 + sp1 + sp2)$data$X), 200L)
})

test_that("bootstrapped responses-as-predictors models: tuning scores hidden cells and PDP works", {
  testthat::skip_on_cran()
  skip_if_no_torch()
  d = sim_mask(n = 150)
  dd = data.frame(d$env, d$Y)
  f = cbind(sp1, sp2, sp3, sp4, sp5) ~ X.1 + X.2 + X.3 + sp1 + sp2 + sp3 + sp4 + sp5
  m = expect_no_warning(dnn(f, data = dd, loss = "bernoulli", epochs = 2L, bootstrap = 2L, lr = tune(0.001, 0.01),
                            tuning = config_tuning(steps = 2L, CV = 2L), plot = FALSE, verbose = FALSE))
  expect_true(all(is.finite(m$tuning$test)))
  b = dnn(f, data = dd, loss = "bernoulli", epochs = 2L, bootstrap = 2L, plot = FALSE, verbose = FALSE)
  expect_error(suppressWarnings(PDP(b, variable = "X.1", plot = FALSE)), NA)
})
