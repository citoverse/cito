skip_if_no_torch = function() {
  if (!torch::torch_is_installed())
    skip("required torch version not available for testing")
}

# parallel workers are fresh R sessions that resolve cito from their own library, so anything
# using parallel = only tests the version under development when that is also the installed one
skip_if_not_installed_version = function() {
  desc = file.path(.libPaths()[1], "cito", "DESCRIPTION")
  installed = if(file.exists(desc)) as.character(read.dcf(desc, "Version")) else NA
  testthat::skip_if(is.na(installed) || installed != as.character(utils::packageVersion("cito")),
                    "installed cito differs from the version under test")
}

# set by the nightly cron: skip_on_ci() would skip the cron as well, it also runs with CI=true
skip_if_not_extended = function() {
  testthat::skip_if_not(Sys.getenv("CITO_EXTENDED_TESTS") == "true", "extended tier, set CITO_EXTENDED_TESTS=true")
}

iris_s = datasets::iris
iris_s[1:4] = lapply(iris_s[1:4], function(x) as.vector(scale(x)))

# losses are preallocated with NA, so an early stop leaves an NA tail, a NaN epoch is kept.
# below_baseline = TRUE asserts loss < baseloss, a number f asserts loss < f*baseloss
expect_fitted = function(m, below_baseline = FALSE) {
  models = if(inherits(m, "citodnnBootstrap")) m$models else list(m)
  for(r in models) {
    l = r$losses$train_l
    l = l[seq_len(max(c(0, which(!is.na(l) | is.nan(l)))))]
    testthat::expect_equal(r$successfull, 1, label = "successfull")
    testthat::expect_true(length(l) > 0 && all(is.finite(l)), label = "all training losses finite")
    if(!isFALSE(below_baseline)) testthat::expect_lt(l[length(l)], below_baseline*r$training_properties$baseloss, label = "final training loss")
  }
  invisible(m)
}

expect_finite_predictions = function(m, ...) {
  p = predict(m, ...)
  testthat::expect_true(all(is.finite(as.matrix(p))), label = "all predictions finite")
}

wrap_dnn = function(pars) {
  testthat::expect_error({model = do.call(dnn, pars)}, NA)
  expect_fitted(model)
  expect_finite_predictions(model, newdata = pars$data)
  testthat::expect_error({.n = continue_training(model, epochs = 1L)}, NA)
  expect_fitted(.n)
  testthat::expect_error({.n = predict(model)}, NA)
  testthat::expect_error({.n = predict(model, type = "response")}, NA)
  testthat::expect_error({.n = coef(model)}, NA)
  testthat::expect_error({.n = plot(model)}, NA)
  # residuals() stops for bootstrapped models, asserted once in test-bootstrap.R
  if(!inherits(model, "citodnnBootstrap")) testthat::expect_error({.n = residuals(model)}, NA)
  testthat::expect_error({.n = summary(model)}, NA)
  suppressWarnings(testthat::expect_error({.n = PDP(model, variable = "X.1", plot = FALSE)}, NA))
  suppressWarnings(testthat::expect_error({.n = ALE(model, variable = "X.1", plot = FALSE)}, NA))
}

wrap_cnn = function(pars) {
  testthat::expect_error({model = do.call(cnn, pars)}, NA)
  expect_fitted(model)
  expect_finite_predictions(model, newdata = pars$X)
  testthat::expect_error({.n = continue_training(model, epochs = 1L)}, NA)
  expect_fitted(.n)
  testthat::expect_error({.n = predict(model)}, NA)
  testthat::expect_error({.n = predict(model, type = "response")}, NA)
  testthat::expect_error({.n = coef(model)}, NA)
  testthat::expect_error({.n = plot(model)}, NA)
  testthat::expect_error({.n = residuals(model)}, NA)
  testthat::expect_output(summary(model))
}

wrap_mmn = function(pars) {
  testthat::expect_error({model = do.call(mmn, pars)}, NA)
  expect_fitted(model)
  expect_finite_predictions(model, newdata = pars$dataList)
  testthat::expect_error({.n = continue_training(model, epochs = 1L)}, NA)
  expect_fitted(.n)
  testthat::expect_error({.n = predict(model)}, NA)
  testthat::expect_error({.n = predict(model, type = "response")}, NA)
  testthat::expect_error({.n = coef(model)}, NA)
  testthat::expect_error({.n = residuals(model)}, NA)
  testthat::expect_error({.n = summary(model)}, NA)
}
