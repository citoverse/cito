#' Continues training of a model generated with \code{\link{dnn}}, \code{\link{cnn}} or \code{\link{mmn}} for additional epochs.
#'
#' @description
#' If the training/validation loss is still decreasing at the end of the training, it is often a sign that the NN has not yet converged. You can use this function to continue training instead of re-training the entire model.
#'
#' @details
#' Everything else is taken from the original fit: the loss and its parameters, the data augmentation of \code{\link{cnn}} and \code{\link{mmn}}, \code{metrics}, and for masked models the masking and, on the original data, the fixed validation mask (new data get a new one). Rows with \code{NA} in the response are kept as in the original fit (see "Missing values" in \code{\link{dnn}}); new data with \code{NA} in some responses are scored on their observed cells even if the original data had none. Losses and metrics of the new epochs are appended to \code{losses} and \code{metrics}.
#'
#' A model loaded with \code{\link{load_checkpoint}} resumes the interrupted training: on the stored data, the random number generators of R and torch are set to their state at the checkpoint for the duration of the training and put back afterwards (see \code{\link{load_checkpoint}}). The training keeps writing checkpoints into the folder of the original fit; change it with \code{changed_params = list(checkpoints = config_checkpoints(...))} or turn it off with \code{changed_params = list(checkpoints = NULL)}.
#'
#'
#' @param model a model created by \code{\link{dnn}}, \code{\link{cnn}} or \code{\link{mmn}}
#' @param ... class-specific arguments
#' @param epochs additional epochs the training should continue for
#' @param data matrix or data.frame. If not provided data from original training will be used
#' @param X Predictor data. If not provided X from original training will be used
#' @param Y Target data. If not provided Y from original training will be used
#' @param weights observation weights (vector or matrix) passed to the likelihood. If not provided, the weights from the original training are reused when continuing on the original data
#' @param dataList A list containing the data for training the model. The list should contain all variables used in the formula. If not provided dataList from original training will be used
#' @param device can be used to overwrite device used in previous training
#' @param changed_params list of arguments to change compared to original training setup, see \code{\link{dnn}} which parameter can be changed
#' @param parallel train bootstrapped model in parallel
#' @param init_optimizer if FALSE (default), the optimizer and learning rate scheduler continue from their state at the end of the previous training (learning rate, momentum, Adam moments). TRUE starts with a fresh optimizer and scheduler, as in cito <= 1.2. A fresh optimizer is also used, with a message, when \code{changed_params} changes \code{lr}, \code{optimizer} or \code{lr_scheduler}, when the previous training did not converge, or when the model stores no optimizer state
#' @return a model of class citodnn, citodnnBootstrap, citocnn or citommn created by \code{\link{dnn}}, \code{\link{cnn}} or \code{\link{mmn}}
#'
#' @example /inst/examples/continue_training-example.R
#'
#' @import checkmate
#'
#' @export
continue_training <- function(model, ...){UseMethod("continue_training")}

#' @rdname continue_training
#' @export
continue_training.citodnn <- function(model,
                              epochs = 32,
                              data = NULL,
                              device = NULL,
                              changed_params = NULL,
                              init_optimizer = FALSE,
                              X = NULL,
                              Y = NULL,
                              weights = NULL,
                              ...) {

  if(is.null(device)) device = model$training_properties$device

  device <- check_device(device)

  model$use_model_epoch <- "last"
  model <- own_modules(check_model(model))

  if(!is.null(changed_params)) {
    for(name in names(changed_params)) {
      model$training_properties[[name]] <- changed_params[[name]]
    }
  }

  new_validation_split = TRUE
  if(is.null(data) & is.null(X)) {
    data <- model$data$data
    new_validation_split = FALSE
  }

  if(!is.null(X) & is.null(Y)) stop("Y missing.")

  # weights: an explicitly supplied 'weights' argument takes precedence; otherwise
  # reuse the weights stored during the original training when continuing on the
  # original data (mirrors how data/X/Y are reused).
  if(is.null(weights) && !new_validation_split) weights <- model$data$weights
  if(!is.null(weights) && is.vector(weights)) weights <- matrix(weights, ncol = 1L)

  if(!is.null(data)) data = prepare_newdata(model, data)
  tmp_data = get_X_Y_masked(model$old_formula, X, Y, data, if(is.null(model$data$keep_vars)) model$model_properties$masking$vars else model$data$keep_vars)
  X = tmp_data$X
  Y = tmp_data$Y
  Z = tmp_data$Z
  if(!is.null(Z)) Z = embedding_codes(model, tmp_data$data)
  data = tmp_data$data
  X_r = X
  Z_r = Z
  weights_r = weights

  X <- torch::torch_tensor(X, dtype = torch::torch_float32())
  model$loss <- na_loss(model$loss, as.matrix(Y))
  Y <- format_Y_na(model$loss, Y)
  if(!is.null(Z)) Z = torch::torch_tensor(Z, dtype=torch::torch_long())

  has_weights <- !is.null(weights)
  model$training_properties$has_weights <- has_weights
  if(has_weights) {
    if(nrow(weights) != dim(X)[1]) stop(paste0("weights (", nrow(weights), " rows) must have the same number of samples as the data (", dim(X)[1], ")."))
    weights <- torch::torch_tensor(weights)
  }

  bs <- model$training_properties$batchsize
  sh <- model$training_properties$shuffle

  if(length(model$training_properties$validation) == 1 && model$training_properties$validation == 0) {
    valid <- NULL
  } else {
    n_samples <- dim(Y)[1]
    if(new_validation_split | is.null(model$data$validation)) {
      if(length(model$training_properties$validation)>1) {
        if(!"validation" %in% names(changed_params)) warning("You provided new training data, but did not provide new validation indices. The validation indices of the initial training will be used.")
        if(any(model$training_properties$validation>n_samples)) stop("Validation indices mustn't exceed the number of samples.")
        valid  <- model$training_properties$validation
      } else {
        valid <- sort(sample(c(1:n_samples), replace=FALSE, size = round(model$training_properties$validation*n_samples)))
      }
    } else {
      valid <- model$data$validation
    }
  }

  m <- model$model_properties$masking
  val_hidden <- NULL
  if(!is.null(m)) {
    if(!new_validation_split && !is.null(model$data$val_hidden)) {
      val_hidden <- model$data$val_hidden
    } else {
      vm <- dnn_validation_mask(X_r, as.matrix(Y), valid, m)
      valid <- vm$valid
      val_hidden <- vm$mask
    }
    X <- torch::torch_tensor(masked_dnn_X(X_r, as.matrix(Y), m, val_hidden), dtype = torch::torch_float32())
    model$data$validation <- valid
    model$data$val_hidden <- val_hidden
    if(length(m$resp) > 0) set_dnn_eval_scale(model)
  }
  inputs <- if(is.null(Z)) list(X) else list(X, Z)
  dls <- build_loaders(inputs, Y, weights = weights, valid = valid, batch_size = bs, shuffle = sh)
  train_dl <- dls$train_dl
  valid_dl <- dls$valid_dl

  # model$data describes the data of this training, for predict(), summary(), xAI and the checkpoint; xlvls is
  # kept, the contrasts of the original fit define the input layer and must stay valid for newdata
  model$data$X = X_r
  model$data$Y = as.matrix(Y)
  model$data$data = data
  model$data$Z = Z_r
  model$data$weights = weights_r
  model$data$validation = valid
  model$data$val_hidden = val_hidden

  model <- train_model(model = model,epochs = epochs, device = device, train_dl = train_dl, valid_dl = valid_dl, plot_new = TRUE, init_optimizer = init_optimizer, resume = !new_validation_split)

  # the stored conditional effects refer to the weights before this call, summary(), plot()
  # and the analytical ALE would otherwise report the effects of the previous model
  if(!is.null(model$conditional_effects)) {
    ce = ACEanalytical(model, interactions = FALSE, subsample = FALSE, device = model$training_properties$device,
                       indices = NULL, data = NULL, batchsize = model$training_properties$batchsize, return_vars = TRUE)
    model$conditional_effects = list(link = ce[[1]], response = ce[[2]], vars = ce$vars,
                                     row_indices = ce$row_indices, any = ce$any, epoch = model$use_model_epoch)
  }

  return(model)
}


#' @rdname continue_training
#' @export
continue_training.citodnnBootstrap <- function(model,
                                      epochs = 32,
                                      data = NULL,
                                      device = NULL,
                                      changed_params = NULL,
                                      parallel = FALSE,
                                      init_optimizer = FALSE,
                                      X = NULL,
                                      Y = NULL,
                                      ...) {

  model$models = lapply(model$models, replicate_data)
  if(parallel == FALSE) {
    pb = progress::progress_bar$new(total = length(model$models), format = "[:bar] :percent :eta", width = round(getOption("width")/2))

    for(b in 1:length(model$models)) {
      model$models[[b]] = muffle_na_loss(continue_training(model$models[[b]], epochs = epochs, data = data, device = device, changed_params = changed_params, init_optimizer = init_optimizer, X = X, Y = Y))
      pb$tick()
    }
  } else {
    if(is.logical(parallel)) {
      if(parallel) {
        parallel = parallel::detectCores() -1
      }
    }
    if(is.numeric(parallel)) {
      backend = parabar::start_backend(parallel)
      parabar::export(backend, ls(environment()), environment())
    }

    parabar::configure_bar(type = "modern", format = "[:bar] :percent :eta", width = round(getOption("width")/2))
    model$models <- parabar::par_lapply(backend, 1:length(model$models), function(b) {
      return(continue_training(model$models[[b]], epochs = epochs, data = data, device = device, changed_params = changed_params, init_optimizer = init_optimizer, X = X, Y = Y))

    })
    parabar::stop_backend(backend)

  }

  # all replicates were continued on the same new data, the ensemble has to report it too
  if(!is.null(data) | !is.null(X)) {
    new = model$models[[1]]$data
    new = new[setdiff(names(new), c("indices", "original", "source"))]
    model$data$weights = NULL # the old weights do not belong to the new data
    model$data[names(new)] = new
    model$models = lapply(model$models, slim_replicate, indices = seq_len(nrow(model$data$X)), source = data_source(model$data))
  } else {
    model$models = lapply(model$models, function(m) if(is.null(m$data$source)) m else slim_replicate(m, m$data$indices, m$data$source))
  }
  model$successfull = bootstrap_status(model$models)

  return(model)
}

#' @rdname continue_training
#' @export
continue_training.citocnn <- function(model,
                                      epochs = 32,
                                      X = NULL,
                                      Y = NULL,
                                      weights = NULL,
                                      device = NULL,
                                      changed_params = NULL,
                                      init_optimizer = FALSE,
                                      ...) {

  checkmate::assert(checkmate::checkArray(X, mode = "numeric", min.d = 3, max.d = 5, any.missing = FALSE), checkmate::check_character(X), checkmate::check_class(X, "citoraster"), checkmate::checkNull(X))
  checkmate::qassert(epochs, "X1[1,)")

  if(is.null(device)) device <- model$training_properties$device
  device <- check_device(device)

  model$use_model_epoch <- "last"
  model <- own_modules(check_model(model))

  if(!is.null(changed_params)) {
    for(name in names(changed_params)) {
      model$training_properties[[name]] <- changed_params[[name]]
    }
  }

  if((is.null(X) & !is.null(Y)) | (!is.null(X) & is.null(Y))) stop("X and Y must either be both assigned or both NULL.")

  if(!lazy_input(X) & !lazy_input(model$data$X)) {
    if(!is.null(X) && !all(dim(X)[-1] == dim(model$data$X)[-1])) stop(paste0("Wrong dimensions of X [",paste0(dim(X), collapse = ","),"]. Correct dimensions: [N,",paste0(dim(model$data$X)[-1]), "]"))
  }

  new_validation_split = TRUE
  if(is.null(X) & is.null(Y)) {
    X <- model$data$X
    Y <- model$data$Y
    new_validation_split = FALSE
  }

  # weights: explicit argument takes precedence; otherwise reuse the weights stored
  # during the original training when continuing on the original data.
  if(is.null(weights) && !new_validation_split) weights <- model$data$weights
  if(!is.null(weights) && is.vector(weights)) weights <- matrix(weights, ncol = 1L)

  from_folder = FALSE

  X_r = X
  Y_r = Y
  weights_r = weights
  m <- model$model_properties$masking
  model$loss <- na_loss(model$loss, as.matrix(Y))
  Y <- format_Y_na(model$loss, Y)

  if(new_validation_split) check_raster_newdata(X, model$data$X, model$model_properties$input)

  if(lazy_input(X)) {
    X <- expand_input(X)
    from_folder = TRUE
    if(dim(Y)[1] != length(X)) stop(paste0("Y (", dim(Y)[1], ") has to have an equal number of samples as X (", length(X), ")."))
  } else {
    X <- torch::torch_tensor(X, dtype = torch::torch_float32())
    if(dim(Y)[1] != dim(X)[1]) stop(paste0("Y (", dim(Y)[1], ") has to have an equal number of samples as X (", dim(X)[1], ")."))
  }

  has_weights <- !is.null(weights)
  model$training_properties$has_weights <- has_weights
  if(has_weights) {
    if(nrow(weights) != dim(Y)[1]) stop(paste0("weights (", nrow(weights), " rows) must have the same number of samples as the data (", dim(Y)[1], ")."))
    weights <- torch::torch_tensor(weights)
  }

  bs <- model$training_properties$batchsize
  sh <- model$training_properties$shuffle

  if(length(model$training_properties$validation) == 1 && model$training_properties$validation == 0) {
    valid <- NULL
  } else {
    n_samples <- dim(Y)[1]
    if(new_validation_split | is.null(model$data$validation)) {
      if(length(model$training_properties$validation)>1) {
        if(!"validation" %in% names(changed_params)) warning("You provided new training data, but did not provide new validation indices. The validation indices of the initial training will be used.")
        if(any(model$training_properties$validation>n_samples)) stop("Validation indices mustn't exceed the number of samples.")
        valid  <- model$training_properties$validation
      } else {
        valid <- sort(sample(c(1:n_samples), replace=FALSE, size = round(model$training_properties$validation*n_samples)))
      }
    } else {
      valid <- model$data$validation
    }
  }

  resp_in <- NULL
  if(!is.null(m)) {
    rh <- model$data$resp_hidden
    if(new_validation_split || is.null(rh) || !identical(valid, model$data$validation)) {
      vm <- response_validation_mask(Y_r, valid, m)
      valid <- vm$valid
      rh <- vm$mask
    }
    resp_in <- response_input_tensor(Y_r, m, rh)
    model$data$resp_hidden <- rh
    model$data$validation <- valid
    set_response_eval_scale(model)
  }

  nw <- if(is.null(model$training_properties$num_workers)) 0L else model$training_properties$num_workers
  nt <- if(is.null(model$training_properties$num_threads)) 4L else model$training_properties$num_threads
  dls <- build_loaders(c(list(X), resp_in), Y, weights = weights, valid = valid, batch_size = bs, shuffle = sh,
                       from_folder = from_folder, data_augmentation = model$training_properties$data_augmentation,
                       num_workers = nw, num_threads = nt)
  train_dl <- dls$train_dl
  valid_dl <- dls$valid_dl

  model$data$X = X_r
  model$data$Y = Y_r
  model$data$weights = weights_r
  model$data$validation = valid

  model <- train_model(model = model, epochs = epochs, device = device, train_dl = train_dl, valid_dl = valid_dl, plot_new = TRUE, init_optimizer = init_optimizer, resume = !new_validation_split)

  return(model)
}

#' @rdname continue_training
#' @export
continue_training.citommn <- function(model,
                                      epochs = 32,
                                      dataList = NULL,
                                      device = NULL,
                                      changed_params = NULL,
                                      init_optimizer = FALSE,
                                      weights = NULL,
                                      ...) {

  checkmate::assert(checkmate::checkList(dataList), checkmate::checkNull(dataList))
  checkmate::qassert(epochs, "X1[1,)")


  if(is.null(device)) device <- model$training_properties$device
  device <- check_device(device)

  model$use_model_epoch <- "last"
  model <- own_modules(check_model(model))

  if(!is.null(changed_params)) {
    for(name in names(changed_params)) {
      model$training_properties[[name]] <- changed_params[[name]]
    }
  }

  new_validation_split = TRUE
  if(is.null(dataList)) {
    dataList <- model$data$dataList
    new_validation_split = FALSE
  }

  if(!as.character(model$call$formula[[2]]) %in% names(dataList)) stop(paste0("In '", deparse1(model$call$formula), "': Couldn't find '", as.character(model$call$formula[[2]]), "' in names of dataList."))
  Y <- eval(model$call$formula[[2]], envir = dataList)

  X <- format_input_data(model$call$formula[[3]], dataList, model$model_properties$masking)
  check_newdata_shape(c(X, list(Y)), NULL)

  from_folder = any(vapply(X, lazy_input, logical(1)))

  X <- lapply(X, function(x) {
    if(is.character(x)) x = list.files(x, full.names = TRUE)
    return(x)
  })

  Y_raw <- Y
  model$loss <- na_loss(model$loss, as.matrix(Y))
  Y <- format_Y_na(model$loss, Y)

  if(is.null(weights) && !new_validation_split) weights <- model$data$weights
  if(!is.null(weights)) {
    weights <- matrix(weights, nrow = dim(Y)[1])
  }
  model$training_properties$has_weights <- !is.null(weights)

  if(length(model$training_properties$validation) == 1 && model$training_properties$validation == 0) {
    valid <- NULL
  } else {
    n_samples <- dim(Y)[1]
    if(new_validation_split | is.null(model$data$validation)) {
      if(length(model$training_properties$validation)>1) {
        if(!"validation" %in% names(changed_params)) warning("You provided new training data, but did not provide new validation indices. The validation indices of the initial training will be used.")
        if(any(model$training_properties$validation>n_samples)) stop("Validation indices mustn't exceed the number of samples.")
        valid  <- model$training_properties$validation
      } else {
        valid <- sort(sample(c(1:n_samples), replace=FALSE, size = round(model$training_properties$validation*n_samples)))
      }
    } else {
      valid <- model$data$validation
    }
  }

  m <- model$model_properties$masking
  resp_in <- NULL
  if(length(m$resp) > 0) {
    rh <- model$data$resp_hidden
    if(new_validation_split || is.null(rh) || nrow(rh) != dim(Y)[1] || !identical(valid, model$data$validation)) {
      vm <- response_validation_mask(Y_raw, valid, m)
      valid <- vm$valid
      rh <- vm$mask
    }
    resp_in <- response_input_tensor(Y_raw, m, rh)
    model$data$resp_hidden <- rh
    model$data$validation <- valid
    set_response_eval_scale(model)
  }
  masked <- mmn_masked(model)
  if(!is.null(masked)) {
    vh <- model$data$val_hidden
    if(new_validation_split || is.null(vh) || nrow(vh) != dim(Y)[1] || !identical(valid, model$data$validation))
      vh <- mmn_validation_mask(dim(Y)[1], valid, masked)
    X <- mmn_apply_mask(X, vh)
    model$data$val_hidden <- vh
  }
  nw <- if(is.null(model$training_properties$num_workers)) 0L else model$training_properties$num_workers
  nt <- if(is.null(model$training_properties$num_threads)) 4L else model$training_properties$num_threads
  dls <- build_loaders(c(X, resp_in), Y, weights = if(is.null(weights)) NULL else torch::torch_tensor(weights), valid = valid, batch_size = model$training_properties$batchsize,
                       shuffle = model$training_properties$shuffle, from_folder = from_folder,
                       data_augmentation = model$training_properties$data_augmentation, num_workers = nw, num_threads = nt)
  train_dl <- dls$train_dl
  valid_dl <- dls$valid_dl

  model$data$dataList = dataList
  model$data$weights = weights
  model$data$validation = valid

  model <- train_model(model = model, epochs = epochs, device = device, train_dl = train_dl, valid_dl = valid_dl, plot_new = TRUE, init_optimizer = init_optimizer, resume = !new_validation_split)

  return(model)
}



