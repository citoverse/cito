source("utils.R")
library(cito)
set.seed(42)

architecture <- create_architecture(conv(), maxPool(), conv(), avgPool(), linear())

testthat::test_that("CNN dimensions", {
  testthat::skip_on_cran()
  skip_if_no_torch()

  if(torch::cuda_is_available()) {
    device <- "cuda"
  } else if(torch::backends_mps_is_available()) {
    device <- "cpu"
  } else {
    device <- "cpu"
  }

  set.seed(42)
  array_dims <- list(c(100,1,10),
                     c(100,1,10,10),
                     c(100,1,10,10,10),
                     c(100,3,10),
                     c(100,3,10,10),
                     c(100,3,10,10,10))
  X <- lapply(array_dims, function(x) array(runif(prod(x)), dim = x))
  Y <- factor(sample(c("a","b","c"), 100, replace=TRUE))

  for (x in X) {
    .n <- wrap_cnn(list(X=x, Y=Y, architecture=architecture, loss="cross-entropy", device=device, epochs=1, plot=FALSE, verbose=FALSE))
  }
})

testthat::test_that("CNN learns the simulated shapes", {
  testthat::skip_on_cran()
  skip_if_no_torch()

  set.seed(1)
  torch::torch_manual_seed(1)
  shapes <- cito:::simulate_shapes(100, 20)
  # with relu 4 of 100 seeds never left the baseline, leaky_relu reached at most 0.47 of it
  arch <- create_architecture(conv(4, activation = "leaky_relu"), maxPool(), linear(8, activation = "leaky_relu"))
  m <- cnn(shapes$data, shapes$labels, architecture = arch, loss = "cross-entropy", optimizer = "adam", lr = 0.01,
           epochs = 20L, verbose = FALSE, plot = FALSE)
  # heavy tail: mean + 5 SD of final/baseline over 30 seeds is 0.32, below the 100-seed maximum above
  expect_fitted(m, below_baseline = 0.6)
})

testthat::test_that("CNN data augmentation", {
  testthat::skip_on_cran()
  skip_if_not_extended()
  skip_if_no_torch()

  if(torch::cuda_is_available()) {
    device <- "cuda"
  } else if(torch::backends_mps_is_available()) {
    device <- "cpu"
  } else {
    device <- "cpu"
  }

  set.seed(42)
  array_dims <- list(c(100,1,10),
                     c(100,1,10,10),
                     c(100,1,10,10,10),
                     c(100,3,10),
                     c(100,3,10,10),
                     c(100,3,10,10,10))
  X <- lapply(array_dims, function(x) array(runif(prod(x)), dim = x))
  Y <- factor(sample(c("a","b","c"), 100, replace=TRUE))

  fn <- function(x) {return(x+1)}
  data_augmentation <- list("flip", "noise", fn)

  for (x in X) {
    .n <- wrap_cnn(list(X=x, Y=Y, architecture=architecture, loss="cross-entropy", device=device, epochs=1, plot=FALSE, verbose=FALSE, data_augmentation=data_augmentation))
  }

  array_dims <- list(c(100,1,10,10),
                     c(100,1,10,10,10),
                     c(100,3,10,10),
                     c(100,3,20,10,20))
  X <- lapply(array_dims, function(x) array(runif(prod(x)), dim = x))
  data_augmentation <- list("rotate90")
  for (x in X) {
    .n <- wrap_cnn(list(X=x, Y=Y, architecture=architecture, loss="cross-entropy", device=device, epochs=1, plot=FALSE, verbose=FALSE, data_augmentation=data_augmentation))
  }

})


# testthat::test_that("CNN accuracy", {
#   testthat::skip_on_cran()
#   skip_if_no_torch()
#
#   if(torch::cuda_is_available()) {
#     device <- "cuda"
#   } else if(torch::backends_mps_is_available()) {
#     device <- "cpu"
#   } else {
#     device <- "cpu"
#   }
#
#   set.seed(42)
#   torch::torch_manual_seed(42)
#   n <- 1000
#   shapes <- cito:::simulate_shapes(n, 50)
#   test <- sample.int(n, 0.1*n)
#   train <- c(1:n)[-test]
#   cnn.fit <- cnn(X=shapes$data[train,,,,drop=F], Y=shapes$labels[train], architecture=architecture, loss="cross-entropy", device=device, validation=0.1, epochs=400, early_stopping = 10, lambda = 0.001, plot=FALSE, verbose=FALSE)
#   pred <- predict(cnn.fit, newdata=shapes$data[test,,,,drop=F], type="class")
#   true <- shapes$labels[test]
#   accuracy <- length(which(pred==true))/length(test)
#   testthat::expect_gt(accuracy, 0.75)
# })

testthat::test_that("CNN transfer learning", {
  testthat::skip_on_cran()
  skip_if_not_extended()
  skip_if_no_torch()

  if(torch::cuda_is_available()) {
    device <- "cuda"
  } else if(torch::backends_mps_is_available()) {
    device <- "cpu"
  } else {
    device <- "cpu"
  }

  set.seed(42)
  shapes <- cito:::simulate_shapes(2, 100, 3)

  models <- list(
    "alexnet"
    # "inception_v3",
    # "mobilenet_v2",
    # "resnet101",
    # "resnet152",
    # "resnet18",
    # "resnet34",
    # "resnet50",
    # "resnext101_32x8d",
    # "resnext50_32x4d",
    # "vgg11",
    # "vgg11_bn",
    # "vgg13",
    # "vgg13_bn",
    # "vgg16",
    # "vgg16_bn",
    # "vgg19",
    # "vgg19_bn",
    # "wide_resnet101_2",
    # "wide_resnet50_2"
  )

  for (transfer_model in models) {
    architecture <- create_architecture(transfer(transfer_model, pretrained=FALSE))
    .n = wrap_cnn(list(X=shapes$data, Y=shapes$labels, architecture=architecture, epochs=1, batchsize = 2L, loss="cross-entropy", plot=FALSE, verbose=FALSE, device=device))

    architecture <- create_architecture(transfer(transfer_model, pretrained=FALSE), linear(), linear())
    .n = wrap_cnn(list(X=shapes$data, Y=shapes$labels, architecture=architecture, epochs=1, batchsize = 2L, loss="cross-entropy", plot=FALSE, verbose=FALSE, device=device))
  }
})

testthat::test_that("CNN pretrained", {
  testthat::skip_on_cran()
  skip_if_not_extended()
  testthat::skip_if_offline()
  skip_if_no_torch()

  if(torch::cuda_is_available()) {
    device <- "cuda"
  } else if(torch::backends_mps_is_available()) {
    device <- "cpu"
  } else {
    device <- "cpu"
  }

  architecture <- create_architecture(transfer("alexnet", pretrained=TRUE, freeze=TRUE))

  set.seed(42)
  torch::torch_manual_seed(42)
  n <- 500
  shapes <- cito:::simulate_shapes(n, 100, 3)
  test <- sample.int(n, 0.1*n)
  train <- c(1:n)[-test]
  cnn.fit <- cnn(X=shapes$data[train,,,,drop=F], Y=shapes$labels[train], architecture=architecture, loss="cross-entropy", device=device, epochs=10, plot=FALSE, verbose=FALSE)
  pred <- predict(cnn.fit, newdata=shapes$data[test,,,,drop=F], type="class")
  true <- shapes$labels[test]
  accuracy <- length(which(pred==true))/length(test)
  testthat::expect_gt(accuracy, 0.95)
})




testthat::test_that("CNN folder inputs png/jpeg and tiffs", {
  testthat::skip_on_cran()
  skip_if_not_extended()
  skip_if_no_torch()

  dirs = sapply(c(jpeg = "jpeg", png = "png", tiff = "tiff"), function(f) tempfile(paste0("cito-cnn-", f)))
  on.exit(unlink(dirs, recursive = TRUE))
  dir.create(dirs[["jpeg"]])
  for(i in 1:100) {
    X = array(0.5, dim = c(50, 70, 3))
    jpeg::writeJPEG(X, file.path(dirs[["jpeg"]], paste0(i, "_.jpeg")))
  }

  dir.create(dirs[["png"]])
  for(i in 1:100) {
    X = array(0.5, dim = c(50, 70, 3))
    png::writePNG(X, file.path(dirs[["png"]], paste0(i, "_.png")))
  }

  dir.create(dirs[["tiff"]])
  for(i in 1:100) {
    X = array(runif(50*70*20, 0, 5), dim = c(50, 70, 20))
    raster::writeRaster(raster::brick(X), filename = file.path(dirs[["tiff"]], paste0(i, "_.tiff")), overwrite=TRUE)
  }


  Y = runif(100)
  architecture <- create_architecture(conv(5), maxPool(), conv(5), maxPool(), linear(10))
  wrap_cnn(list(X = dirs[["jpeg"]], Y = Y, loss = "mse", epochs = 1L, architecture = architecture, optim = "adam", plot = FALSE, verbose = FALSE))

  m = cnn(X = dirs[["jpeg"]], Y = Y, loss = "mse", epochs = 1L, architecture = architecture, optim = "adam", plot = FALSE, verbose = FALSE)
  .p = predict(m, newdata = dirs[["jpeg"]])
  X = array(0.5, dim = c(5, 3, 50, 70))
  .p = predict(m, newdata = X)
  .m = continue_training(m, X = X, Y = runif(5), epochs = 2L, verbose = FALSE)
  .m = continue_training(m, X = dirs[["jpeg"]], Y = Y, epochs = 2L, verbose = FALSE)

  wrap_cnn(list(X = dirs[["png"]], Y = Y, loss = "mse", epochs = 1L, architecture = architecture, optim = "adam", plot = FALSE, verbose = FALSE))
  m = cnn(X = dirs[["png"]], Y = Y, loss = "mse", epochs = 1L, architecture = architecture, optim = "adam", plot = FALSE, verbose = FALSE)
  .p = predict(m, newdata = dirs[["png"]])
  X = array(0.5, dim = c(5, 3, 50, 70))
  .p = predict(m, newdata = X)
  .m = continue_training(m, X = X, Y = runif(5), epochs = 2L, verbose = FALSE)
  .m = continue_training(m, X = dirs[["png"]], Y = Y, epochs = 2L, verbose = FALSE)

  wrap_cnn(list(X = dirs[["tiff"]], Y = Y, loss = "mse", epochs = 1L, architecture = architecture, optim = "adam", plot = FALSE, verbose = FALSE))
  m = cnn(X = dirs[["tiff"]], Y = Y, loss = "mse", epochs = 1L, architecture = architecture, optim = "adam", plot = FALSE, verbose = FALSE)
  .p = predict(m, newdata = dirs[["tiff"]])
  X = array(0.5, dim = c(5, 20, 50, 70))
  .p = predict(m, newdata = X)
  .m = continue_training(m, X = X, Y = runif(5), epochs = 2L, verbose = FALSE)
  .m = continue_training(m, X = dirs[["tiff"]], Y = Y, epochs = 2L, verbose = FALSE)
})


testthat::test_that("continue_training() keeps the data augmentation", {
  testthat::skip_on_cran()
  skip_if_no_torch()
  set.seed(7)
  n = 30
  img = array(runif(n * 36), c(n, 1, 6, 6))
  arch = create_architecture(conv(2), linear(4))
  calls = new.env()
  calls$n = 0
  count = function(x) {
    calls$n = calls$n + 1
    x
  }
  m = cnn(img, rnorm(n), arch, loss = "mse", epochs = 1L, data_augmentation = list(count), verbose = FALSE, plot = FALSE)
  calls$n = 0
  m = continue_training(m, epochs = 1L)
  testthat::expect_gt(calls$n, 0)
  m = mmn(y ~ cnn(X = img, architecture = arch), dataList = list(y = rnorm(n), img = img), loss = "mse", epochs = 1L,
          data_augmentation = list(count), verbose = FALSE, plot = FALSE)
  calls$n = 0
  m = continue_training(m, epochs = 1L)
  testthat::expect_gt(calls$n, 0)
})

testthat::test_that("CNN metrics", {
  testthat::skip_on_cran()
  skip_if_no_torch()
  set.seed(7)
  X = array(rnorm(40 * 1 * 8 * 8), c(40, 1, 8, 8))
  Y = cbind(rbinom(40, 1, 0.5), rbinom(40, 1, 0.5))
  m = cnn(X, Y, create_architecture(conv(4), linear(10)), loss = "bernoulli", epochs = 2L, validation = 0.25,
          verbose = FALSE, plot = FALSE, metrics = c("auc", "tjur"), metrics_train = TRUE)
  testthat::expect_equal(nrow(m$metrics), 2 * 2 * 2 * 3)
  m = continue_training(m, epochs = 1L)
  testthat::expect_equal(max(m$metrics$epoch), 3)
})
