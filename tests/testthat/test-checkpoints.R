source("utils.R")
library(cito)

net_weights = function(m) unlist(lapply(check_model(m)$net$state_dict(), as.numeric))

# a training resumed from the checkpoint of epoch 5 has to end with the weights and losses of the uninterrupted run:
# optimizer, scheduler, early stopping and the random draws carry on. With hooks (dnn) the first run is stopped by an
# error at epoch 7, otherwise (cnn, mmn) it ends after 5 epochs
expect_resume_identical = function(fit, hooks = TRUE) {
  path = tempfile("cito-ckpt")
  on.exit(unlink(path, recursive = TRUE))
  set.seed(1)
  torch::torch_manual_seed(1)
  full = fit(NULL, 10L)
  set.seed(1)
  torch::torch_manual_seed(1)
  if(hooks) expect_error(fit(config_checkpoints(path, every = 5L), 10L, list(function() if(epoch == 7) stop("killed"))), "killed")
  else fit(config_checkpoints(path, every = 5L), 5L)
  resumed = load_checkpoint(path)
  expect_equal(nrow(resumed$losses), 5L)
  set.seed(99)
  after = runif(1)
  set.seed(99)
  resumed = continue_training(resumed, epochs = 5L, changed_params = if(hooks) list(hooks = NULL))
  expect_equal(runif(1), after)
  expect_equal(resumed$losses, full$losses)
  expect_equal(net_weights(resumed), net_weights(full), tolerance = 0)
  resumed$use_model_epoch = full$use_model_epoch = "best"
  expect_equal(net_weights(resumed), net_weights(full), tolerance = 0)
}

testthat::test_that("dnn: an interrupted training resumes from the checkpoint as if uninterrupted", {
  testthat::skip_on_cran()
  skip_if_no_torch()
  expect_resume_identical(function(checkpoints, epochs, hooks = NULL) {
    dnn(Sepal.Length ~ ., data = datasets::iris, epochs = epochs, validation = 0.2, dropout = 0.2, optimizer = "adam",
        lr_scheduler = config_lr_scheduler("step", step_size = 3, gamma = 0.7), early_stopping = 20L,
        hooks = hooks, checkpoints = checkpoints, plot = FALSE, verbose = FALSE)
  })
})

testthat::test_that("dnn with responses as inputs: the masks drawn after a resume are those of the uninterrupted run", {
  testthat::skip_on_cran()
  skip_if_no_torch()
  set.seed(2)
  X = matrix(rnorm(300), 100, 3, dimnames = list(NULL, paste0("x", 1:3)))
  Y = matrix(rbinom(400, 1, 0.5), 100, 4, dimnames = list(NULL, paste0("y", 1:4)))
  expect_resume_identical(function(checkpoints, epochs, hooks = NULL) {
    dnn(X = cbind(X, Y), Y = Y, loss = "bernoulli", epochs = epochs, validation = 0.2,
        hooks = hooks, checkpoints = checkpoints, plot = FALSE, verbose = FALSE)
  })
})

testthat::test_that("cnn and mmn: an interrupted training resumes from the checkpoint as if uninterrupted", {
  testthat::skip_on_cran()
  skip_if_no_torch()
  set.seed(3)
  shapes = simulate_shapes(40, 12)
  tab = data.frame(X1 = rnorm(40))
  arch = create_architecture(conv(2), maxPool(), linear(4, dropout = 0.2))
  expect_resume_identical(function(checkpoints, epochs) {
    cnn(X = shapes$data, Y = shapes$labels, architecture = arch, loss = "cross-entropy", epochs = epochs, validation = 0.2,
        optimizer = "adam", data_augmentation = list("rotate90", "flip"), checkpoints = checkpoints, plot = FALSE, verbose = FALSE)
  }, hooks = FALSE)
  expect_resume_identical(function(checkpoints, epochs) {
    mmn(Y ~ dnn(~., data = tab) + cnn(X = img, architecture = arch), dataList = list(Y = rnorm(40), tab = tab, img = shapes$data),
        loss = "mse", epochs = epochs, validation = 0.2, checkpoints = checkpoints, plot = FALSE, verbose = FALSE)
  }, hooks = FALSE)
})

testthat::test_that("load_checkpoint() after a completed training equals the fitted model, last and best epoch", {
  testthat::skip_on_cran()
  skip_if_no_torch()
  path = tempfile("cito-ckpt")
  on.exit(unlink(path, recursive = TRUE))
  fit = dnn(Sepal.Length ~ ., data = datasets::iris, epochs = 12L, validation = 0.2, checkpoints = config_checkpoints(path, every = 5L),
            plot = FALSE, verbose = FALSE)
  expect_equal(sort(list.files(path, all.files = TRUE, no.. = TRUE)), c("model.rds", "state.rds"))
  expect_equal(predict(load_checkpoint(path)), predict(fit))
  fit$use_model_epoch = "best"
  expect_equal(predict(load_checkpoint(path, epoch = "best")), predict(fit))
  expect_error(load_checkpoint(tempfile()), "No checkpoint")
})

testthat::test_that("a NaN loss keeps the last checkpoint written before it", {
  testthat::skip_on_cran()
  skip_if_no_torch()
  path = tempfile("cito-ckpt")
  on.exit(unlink(path, recursive = TRUE))
  diverge = function() if(epoch == 5) torch::with_no_grad(for(p in model$net$parameters) p$fill_(NaN))
  fit = suppressWarnings(dnn(Sepal.Length ~ ., data = datasets::iris, epochs = 10L, hooks = list(diverge),
                             checkpoints = config_checkpoints(path, every = 2L), plot = FALSE, verbose = FALSE))
  ck = load_checkpoint(path)
  expect_equal(nrow(ck$losses), 4L)
  expect_true(all(is.finite(net_weights(ck))))
  unlink(path, recursive = TRUE)
  fit = suppressWarnings(dnn(Sepal.Length ~ ., data = datasets::iris, epochs = 10L, hooks = list(diverge),
                             checkpoints = config_checkpoints(path, every = 1L), plot = FALSE, verbose = FALSE))
  ck = load_checkpoint(path)
  expect_equal(nrow(ck$losses), 4L)
  expect_true(all(is.finite(net_weights(ck))))
})

testthat::test_that("a second training in the same folder never combines with the checkpoint of the first", {
  testthat::skip_on_cran()
  skip_if_no_torch()
  path = tempfile("cito-ckpt")
  other = tempfile("cito-ckpt")
  on.exit(unlink(c(path, other), recursive = TRUE))
  dnn(Sepal.Length ~ ., data = datasets::iris[1:100, ], epochs = 10L, checkpoints = config_checkpoints(path), plot = FALSE, verbose = FALSE)
  expect_error(dnn(Sepal.Length ~ ., data = datasets::iris[51:150, ], epochs = 10L, hooks = list(function() if(epoch == 2) stop("killed")),
                   checkpoints = config_checkpoints(path, every = 5L), plot = FALSE, verbose = FALSE), "killed")
  ck = load_checkpoint(path)
  expect_null(ck$losses)
  expect_equal(rownames(ck$data$data), as.character(51:150))
  dnn(Sepal.Length ~ ., data = datasets::iris, epochs = 2L, checkpoints = config_checkpoints(other), plot = FALSE, verbose = FALSE)
  file.copy(file.path(other, "state.rds"), path, overwrite = TRUE)
  expect_error(load_checkpoint(path), "different trainings")
})

testthat::test_that("after continue_training() with new data the checkpoint holds the new data", {
  testthat::skip_on_cran()
  skip_if_no_torch()
  path = tempfile("cito-ckpt")
  on.exit(unlink(path, recursive = TRUE))
  set.seed(4)
  X = matrix(rnorm(300), 100, 3, dimnames = list(NULL, paste0("x", 1:3)))
  Y = matrix(rbinom(400, 1, 0.5), 100, 4, dimnames = list(NULL, paste0("y", 1:4)))
  fit = dnn(X = cbind(X, Y), Y = Y, loss = "bernoulli", epochs = 3L, validation = 0.2,
            checkpoints = config_checkpoints(path), plot = FALSE, verbose = FALSE)
  fit = continue_training(fit, X = cbind(X, Y)[1:60, ], Y = Y[1:60, ], epochs = 2L)
  ck = load_checkpoint(path)
  expect_equal(nrow(ck$data$X), 60L)
  expect_equal(nrow(ck$data$val_hidden), 60L)
  expect_equal(predict(ck), predict(fit))
})

testthat::test_that("bootstrap writes one checkpoint folder per replicate, tuning only the final model", {
  testthat::skip_on_cran()
  skip_if_no_torch()
  path = tempfile("cito-ckpt")
  on.exit(unlink(path, recursive = TRUE))
  fit = dnn(Sepal.Length ~ ., data = datasets::iris, epochs = 3L, bootstrap = 2L, checkpoints = config_checkpoints(path),
            plot = FALSE, verbose = FALSE)
  expect_equal(sort(list.files(path)), c("replicate_1", "replicate_2"))
  expect_s3_class(load_checkpoint(file.path(path, "replicate_2")), "citodnn")
  unlink(path, recursive = TRUE)
  set.seed(5)
  fit = dnn(Sepal.Length ~ ., data = datasets::iris, epochs = 3L, lr = tune(values = c(0.001, 0.002)),
            tuning = config_tuning(CV = 2, steps = 2), checkpoints = config_checkpoints(path), plot = FALSE, verbose = FALSE)
  expect_equal(nrow(load_checkpoint(path)$losses), 3L)
  expect_equal(predict(load_checkpoint(path)), predict(fit))
})
