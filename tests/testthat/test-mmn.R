source("utils.R")
library(cito)
set.seed(42)

testthat::test_that("MMN with an image folder next to tabular data", {
  testthat::skip_on_cran()
  skip_if_no_torch()

  set.seed(42)
  torch::torch_manual_seed(42)
  dir = tempfile("cito-mmn-folder")
  dir.create(dir)
  on.exit(unlink(dir, recursive = TRUE))
  n = 30
  for(i in 1:n) png::writePNG(array(runif(16*16*3), dim = c(16, 16, 3)), file.path(dir, paste0(i, "_.png")))
  tab = data.frame(X1 = rnorm(n), X2 = rnorm(n))
  arch = create_architecture(conv(3), maxPool(), linear(5))
  wrap_mmn(list(formula = Y ~ dnn(~., data = tab) + cnn(X = img, architecture = arch),
                dataList = list(Y = rnorm(n), tab = tab, img = dir), loss = "mse", epochs = 2L, verbose = FALSE, plot = FALSE))
})


testthat::test_that("MMN with tabular and image data", {
  testthat::skip_on_cran()
  skip_if_no_torch()

  set.seed(42)
  n <- 60
  shapes <- simulate_shapes(n, 20)
  tab <- data.frame(X1 = rnorm(n), X2 = rnorm(n))
  dataList <- list(Y = rnorm(n), tab = tab, img = shapes$data)
  architecture <- create_architecture(conv(3), maxPool(), linear(5))

  wrap_mmn(list(formula = Y ~ dnn(~., data = tab) + cnn(X = img, architecture = architecture),
                dataList = dataList, loss = "mse", epochs = 2L, verbose = FALSE, plot = FALSE))

  m <- mmn(Y ~ dnn(~., data = tab) + cnn(X = img, architecture = architecture),
           dataList = dataList, loss = "mse", epochs = 2L, verbose = FALSE, plot = FALSE)
  testthat::expect_s3_class(m, "citommn")
  testthat::expect_equal(nrow(predict(m)), n)

  # saveRDS/readRDS has to rebuild the net (invalid pointers)
  f <- tempfile(fileext = ".RDS")
  saveRDS(m, f)
  testthat::expect_error({.p <- predict(readRDS(f))}, NA)
})


testthat::test_that("MMN accepts custom submodules", {
  testthat::skip_on_cran()
  skip_if_no_torch()

  set.seed(42)
  n <- 60
  shapes <- simulate_shapes(n, 20)
  tab <- data.frame(X1 = rnorm(n), X2 = rnorm(n))
  dataList <- list(Y = rnorm(n), tab = tab, img = shapes$data)
  architecture <- create_architecture(conv(3), maxPool(), linear(5))

  custom_dnn <- torch::nn_module(initialize = function(input, output) {self$l <- torch::nn_linear(input, output)},
                                 forward = function(x) self$l(x))
  custom_cnn <- torch::nn_module(initialize = function(output) {self$l <- torch::nn_linear(400, output)},
                                 forward = function(x) self$l(torch::torch_flatten(x, start_dim = 2)))

  # custom submodules are supported, so they must not warn
  testthat::expect_no_warning({
    m <- mmn(Y ~ dnn(~., data = tab, custom = list(module = custom_dnn, output_dim = 4L)) +
                 cnn(X = img, architecture = architecture),
             dataList = dataList, loss = "mse", epochs = 1L, verbose = FALSE, plot = FALSE)
  })
  testthat::expect_equal(nrow(predict(m)), n)

  m <- mmn(Y ~ dnn(~., data = tab) + cnn(X = img, custom = list(module = custom_cnn, output_dim = 5L)),
           dataList = dataList, loss = "mse", epochs = 1L, verbose = FALSE, plot = FALSE)
  testthat::expect_equal(nrow(predict(m)), n)
})

testthat::test_that("modality importance recovers which data stream carries the signal", {
  testthat::skip_on_cran()
  skip_if_no_torch()
  set.seed(42)
  torch::torch_manual_seed(42)
  n <- 160
  shapes <- cito:::simulate_shapes(n = n, size = 16, channels = 3)
  X_dnn <- matrix(runif(n*3), n, 3)
  # Y is driven by the images and only weakly by one tabular column, so the ordering is known
  Y <- as.vector(scale(3*(as.integer(shapes$labels) - 1) + 0.3*X_dnn[,1] + rnorm(n, sd = 0.2)))
  data <- list(Y = Y, X_cnn = shapes$data, X_dnn = X_dnn)
  arch <- create_architecture(conv(6), maxPool(), linear(8))
  m <- mmn(Y ~ dnn(~., data = X_dnn, hidden = c(8, 8)) + cnn(X = X_cnn, architecture = arch),
           dataList = data, loss = "mse", epochs = 60L, lr = 0.003, optimizer = "adam", verbose = FALSE, plot = FALSE)
  # final/baseline loss over 12 seeds: mean 0.006, max 0.012
  expect_fitted(m, below_baseline = 0.1)

  s <- summary(m, n_permute = 4L)
  testthat::expect_s3_class(s, "summary.citommn")
  imp <- s$importance
  testthat::expect_equal(nrow(imp), 2L)
  testthat::expect_true(all(c("modality", "loss_increase", "sd", "share") %in% names(imp)))
  # the image stream must come out ahead of the tabular one
  cnn_row <- grep("cnn", imp$modality)
  testthat::expect_gt(imp$loss_increase[cnn_row], imp$loss_increase[-cnn_row])
  testthat::expect_equal(sum(imp$share), 1, tolerance = 1e-8)
  testthat::expect_output(print(s), "Baseline loss")

  f <- tempfile(fileext = ".pdf")
  pdf(f)
  on.exit(unlink(f))
  testthat::expect_error({ back <- plot(m, n_permute = 2L) }, NA)
  testthat::expect_error(plot(m, plot_type = "arch"), NA)
  # the architecture plot draws the whole graph, so it must not need a convolutional submodel
  m_dnn <- mmn(Y ~ dnn(~., data = X_dnn, hidden = c(8, 8)), dataList = data, loss = "mse",
               epochs = 2L, verbose = FALSE, plot = FALSE)
  testthat::expect_error(plot(m_dnn, plot_type = "arch"), NA)
  dev.off()
  testthat::expect_true(is.data.frame(back))
})

testthat::test_that("mmn() accepts weights and predict() checks the shape of newdata", {
  testthat::skip_on_cran()
  skip_if_no_torch()
  set.seed(5)
  torch::torch_manual_seed(5)
  n <- 60
  sh <- cito:::simulate_shapes(n = n, size = 16, channels = 3)
  Xd <- matrix(runif(n*2), n, 2)
  Y <- matrix(as.numeric(as.integer(sh$labels) == 1), ncol = 1)
  data <- list(Y = Y, X_cnn = sh$data, X_dnn = Xd)
  arch <- create_architecture(conv(4), maxPool(), linear(6))
  wloss <- function(pred, true, weights) weights * (pred - true)^2

  fit <- function(w) mmn(Y ~ dnn(~., data = X_dnn, hidden = c(6, 6)) + cnn(X = X_cnn, architecture = arch),
                         dataList = data, loss = wloss, weights = w, epochs = 5L,
                         verbose = FALSE, plot = FALSE)
  m <- fit(matrix(rep(1, n), ncol = 1))
  testthat::expect_true(m$training_properties$has_weights)

  # a fitted MMN is routinely stripped of its training data before saving, and predict() has to
  # survive that -- the shape check cannot demand a reference it no longer has
  stripped <- m
  stripped$data <- list(ylvls = NULL)
  testthat::expect_error(predict(stripped, newdata = list(X_cnn = sh$data, X_dnn = Xd)), NA)

  # predict() has to carry the sample names through: without them a downstream
  # metadata[rownames(pred), ] yields nothing and an accuracy comes back as NA, not as an error
  named_img <- sh$data
  dimnames(named_img) <- list(paste0("rec", seq_len(n)), NULL, NULL, NULL)
  named_tab <- Xd
  rownames(named_tab) <- paste0("rec", seq_len(n))
  p <- predict(m, newdata = list(X_cnn = named_img, X_dnn = named_tab))
  testthat::expect_equal(rownames(p), paste0("rec", seq_len(n)))
  testthat::expect_null(rownames(predict(m, newdata = list(X_cnn = sh$data, X_dnn = Xd))))
  # zeroing half the weights must change the loss, otherwise they never reach the likelihood
  half <- fit(matrix(rep(c(1, 0), each = n/2), ncol = 1))
  testthat::expect_lt(tail(half$losses$train_l, 1), tail(m$losses$train_l, 1))

  # a wrong image size used to surface as a torch matmul error several frames down
  wrong <- list(X_cnn = cito:::simulate_shapes(n = 5, size = 24, channels = 3)$data,
                X_dnn = Xd[1:5, , drop = FALSE])
  testthat::expect_error(predict(m, newdata = wrong), "3x16x16")
  # streams of different length used to be silently truncated to the shortest
  ragged <- list(X_cnn = sh$data[1:5, , , , drop = FALSE], X_dnn = Xd[1:3, , drop = FALSE])
  testthat::expect_error(predict(m, newdata = ragged), "different numbers of samples")

  ok <- list(X_cnn = sh$data[1:5, , , , drop = FALSE], X_dnn = Xd[1:5, , drop = FALSE])
  testthat::expect_equal(nrow(predict(m, newdata = ok)), 5L)
  # the weights are stored, so summary() and continue_training() pass them to the loss
  testthat::expect_error(summary(m, n_permute = 2L), NA)
  m2 <- continue_training(m, epochs = 1L)
  testthat::expect_true(m2$training_properties$has_weights)
  testthat::expect_equal(nrow(m2$data$weights), n)
})

testthat::test_that("mmn() refuses streams of different length, e.g. after NA rows were dropped", {
  testthat::skip_on_cran()
  skip_if_no_torch()
  set.seed(1)
  a = data.frame(x = rnorm(60))
  b = data.frame(z = rnorm(60))
  b$z[1:5] = NA
  y = matrix(rnorm(60))
  testthat::expect_error(mmn(y ~ dnn(~ x, data = a) + dnn(~ z, data = b), dataList = list(y = y, a = a, b = b),
                             epochs = 1L, plot = FALSE, verbose = FALSE), "different numbers of samples")
  # a character response holds class labels, not a folder
  yc = sample(c("u", "v", "w"), 60, TRUE)
  testthat::expect_error(mmn(yc ~ dnn(~ x, data = a) + dnn(~ x, data = a2), dataList = list(yc = yc, a = a, a2 = a),
                             loss = "cross-entropy", epochs = 1L, plot = FALSE, verbose = FALSE), NA)
})


testthat::test_that("residuals() and fitted() of an mmn() use the training rows", {
  testthat::skip_on_cran()
  skip_if_no_torch()
  set.seed(5)
  n = 60
  img = array(runif(n * 36), c(n, 1, 6, 6))
  env = data.frame(a = rnorm(n))
  y = rnorm(n)
  m = mmn(y ~ dnn(~ a, data = env) + cnn(X = img, architecture = create_architecture(conv(2), linear(4))),
          dataList = list(y = y, env = env, img = img), loss = "gaussian", epochs = 1L, validation = 0.2, verbose = FALSE, plot = FALSE)
  rows = setdiff(seq_len(n), m$data$validation)
  testthat::expect_equal(as.vector(fitted(m)), as.vector(predict(m, type = "response"))[rows], tolerance = 1e-6)
  testthat::expect_equal(as.vector(residuals(m)), y[rows] - as.vector(fitted(m)), tolerance = 1e-6)
  testthat::expect_length(residuals(m, type = "pearson"), length(rows))
})


testthat::test_that("data augmentation transforms all images of a sample alike, unless sync_augmentation = FALSE", {
  testthat::skip_on_cran()
  skip_if_no_torch()
  set.seed(6)
  A = torch::torch_tensor(array(runif(2 * 3 * 8 * 8), c(2, 3, 8, 8)))
  same = function(aug) {
    ds = cito_dataset(A, A, torch::torch_tensor(matrix(1:2)), data_augmentation = aug)
    mean(replicate(50, {
      b = ds$.getbatch(1:2)
      torch::torch_equal(b[[1]], b[[2]])
    }))
  }
  shift = function(x) x$roll(sample(0:7, 1), 3)
  aug = check_data_augmentation(list("flip", "rotate90", shift))
  testthat::expect_equal(same(aug), 1)
  attr(aug, "sync") = FALSE
  testthat::expect_lt(same(aug), 0.5)
  # the global stream is advanced, not reset
  set.seed(1)
  a = runif(1)
  set.seed(1)
  ds = cito_dataset(A, data_augmentation = check_data_augmentation(list("flip")))
  ds$.getbatch(1:2)
  testthat::expect_false(identical(runif(1), a))
  n = 40
  img = array(runif(n * 36), c(n, 1, 6, 6))
  arch = create_architecture(conv(2), linear(4))
  m = mmn(y ~ cnn(X = img, architecture = arch) + cnn(X = img2, architecture = arch), dataList = list(y = rnorm(n), img = img, img2 = img),
          loss = "mse", epochs = 1L, data_augmentation = list("flip"), verbose = FALSE, plot = FALSE)
  testthat::expect_true(attr(m$training_properties$data_augmentation, "sync"))
  testthat::expect_error(mmn(y ~ cnn(X = img, architecture = arch), dataList = list(y = rnorm(n), img = img), loss = "mse", epochs = 1L,
                             data_augmentation = list("flip"), sync_augmentation = FALSE, verbose = FALSE, plot = FALSE), NA)
})

testthat::test_that("MMN metrics", {
  testthat::skip_on_cran()
  skip_if_no_torch()
  set.seed(8)
  X = array(rnorm(40 * 1 * 8 * 8), c(40, 1, 8, 8))
  tab = data.frame(x1 = rnorm(40))
  Y = cbind(rbinom(40, 1, 0.5), rbinom(40, 1, 0.5))
  m = mmn(Y ~ cnn(X = X, architecture = create_architecture(conv(4), linear(10))) + dnn(~ x1, data = tab),
          dataList = list(X = X, Y = Y, tab = tab), loss = "bernoulli", epochs = 2L, validation = 0.25,
          verbose = FALSE, plot = FALSE, metrics = "auc")
  testthat::expect_equal(unique(m$metrics$set), "valid")
  m = continue_training(m, epochs = 1L)
  testthat::expect_equal(max(m$metrics$epoch), 3)
})
