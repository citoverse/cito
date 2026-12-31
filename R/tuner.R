#' Tune hyperparameter
#'
#' Control hyperparameter tuning
#'
#' @param lower numeric, numeric vector, character, lower boundaries of tuning space
#' @param upper numeric, numeric vector, character, upper boundaries of tuning space
#' @param fixed character, used for multi-dimensional hyperparameters such as hidden, which dimensions should be fixed
#' @param additional numeric, additional control parameter which sets the value of the fixed argument
#' @param values custom values from which hyperparameters are sampled, must be a matrix for hidden layers (first column == nodes, second column == number of layers)
#'
#' @return An object of class \code{"tune"} that marks a hyperparameter of \code{\link{dnn}} for tuning.
#'
#' @export

tune = function(lower = NULL, upper = NULL, fixed = NULL, additional = NULL, values = NULL) {
  out = list()
  out$lower = lower
  out$upper = upper
  out$fixed = fixed
  out$additional = additional
  out$values = values
  class(out) = "tune"
  return(out)
}


#' Config hyperparameter tuning
#'
#' @param CV numeric, specifies k-folded cross validation
#' @param steps numeric, number of random tuning steps
#' @param parallel numeric, number of parallel cores (tuning steps are parallelized)
#' @param NGPU numeric, set if more than one GPU is available, tuning will be parallelized over CPU cores and GPUs, only works for NCPU > 1
#' @param cancel if TRUE, the CV of a hyperparameter set is stopped and the set scored as Inf as soon as one fit is cancelled (loss not below the baseline after burnin, or NA loss). If FALSE, all folds are fitted and scored
#' @param bootstrap_final bootstrap final model, if all models should be boostrapped it must be set globally via the bootstrap argument in the [dnn()] function
#' @param bootstrap_parallel should the bootstrapping be parallelized or not
#' @param blocking blocking variable, must be a factor
#' @param return_models return individual models
#'
#' @return A list with the tuning settings, passed to the \code{tuning} argument of \code{\link{dnn}}.
#'
#' @details
#' Every fold is scored with the loss of the model on its held-out rows, summed over the rows, from the linear predictor. Cells with \code{NA} in the response are not scored. For a \code{dnn()} whose responses are also predictors (MLP++), the held-out rows get one random mask from the training scheme, the same for every tuning step; the visible responses are given to \code{predict()} in \code{newdata} and only the hidden cells are scored.
#'
#' Note that hyperparameter tuning can be expensive. We have implemented an option to parallelize hyperparameter tuning, including parallelization over one or more GPUs (the hyperparameter evaluation is parallelized, not the CV). This can be especially useful for small models. For example, if you have 4 GPUs, 20 CPU cores, and 20 steps (random samples from the random search), you could run `dnn(..., device="cuda",lr = tune(), batchsize=tune(), tuning=config_tuning(parallel=20, NGPU=4)', which will distribute 20 model fits across 4 GPUs, so that each GPU will process 5 models (in parallel).
#'
#'
#' @export
config_tuning = function(CV = 5, steps = 10, parallel = FALSE, NGPU = 1, cancel = TRUE, bootstrap_final = NULL, bootstrap_parallel = FALSE,blocking = NULL, return_models=FALSE) {
  out = list()
  out$CV = CV
  out$steps = steps
  out$parallel = parallel
  out$NGPU = NGPU
  out$cancel = cancel
  out$bootstrap = bootstrap_final
  out$bootstrap_parallel = bootstrap_parallel
  out$return_models = return_models
  out$blocking = blocking
  return(out)
}


# a NA loss is an expected outcome for some tuning steps, which are scored as failed instead
# Summed loss of a held-out fold, from the linear predictor (link(invlink(eta)) is not eta for mvp). With the
# response as input, each row gets one random mask from the training scheme, the same for every tuning step
# (seed per fold), the visible responses are given to predict() in newdata, and only the hidden cells are scored.
fold_loss = function(m, newdata, Y, weights, device, seed = NULL) {
  loss = na_loss(m$loss, as.matrix(Y$cpu()))
  ms = (if(inherits(m, "citodnnBootstrap")) m$models[[1]] else m)$model_properties$masking
  if(is.null(ms) || length(ms$resp) == 0) {
    eta = torch::torch_tensor(stats::predict(m, newdata = newdata, type = "link"), dtype = torch::torch_float32(), device = device)
    l = if(is.null(weights)) loss(eta, Y$to(device = device)) else loss(eta, Y$to(device = device), torch::torch_tensor(weights, device = device))
    return(as.numeric(l$sum()$cpu()))
  }
  Y = as.matrix(Y$cpu())
  draw = function() response_validation_mask(Y, seq_len(nrow(Y)), ms)$mask
  hidden = if(is.null(seed)) draw() else with_seed(seed, draw())
  given = Y[, ms$resp, drop = FALSE]
  given[hidden] = NA
  newdata = data.frame(newdata, check.names = FALSE)
  newdata[, ms$responses[ms$resp]] = given
  eta = stats::predict(m, newdata = newdata, type = "link")
  scored = matrix(TRUE, nrow(Y), ncol(Y))
  scored[, ms$resp] = hidden
  scored = scored & !is.na(Y)
  eta[!scored] = 0
  inner = cell_loss(loss)
  l = as.matrix(torch::with_no_grad(inner(torch::torch_tensor(eta, dtype = torch::torch_float32()), torch::torch_tensor(replace(Y, is.na(Y), 0), dtype = torch::torch_float32()))))
  sum(l[scored])
}

muffle_na_loss = function(expr) {
  withCallingHandlers(expr, cito_loss_na = function(w) invokeRestart("muffleWarning"))
}

# a bootstrapped fit fails only if no replicate converged, predict() uses the converged ones
fit_failed = function(m) if(inherits(m, "citodnnBootstrap")) !any(replicate_converged(m$models)) else !m$successfull

#' @import tibble
tuning_function = function(tuner, parameters, X, Y,Z, weights, data, formula, tuning, Y_torch, loss, device) {

  parallel = tuning$parallel
  NGPU = tuning$NGPU
  return_models = tuning$return_models

  cat("Starting hyperparameter tuning...\n")
  # only the final model is checkpointed, the cross-validation fits would overwrite each other
  final_checkpoints = parameters$checkpoints
  parameters$checkpoints = NULL

  blocks = parameters$bootstrap_blocking_variable
  if(is.null(tuning$blocking) && !is.null(blocks)) {
    message("Tuning folds are blocked by bootstrap_blocking_variable.")
    tuning$blocking = factor(blocks)
  }

  if(is.null(tuning$blocking)) {
    set = sample.int(tuning$CV, size = nrow(X), replace = TRUE)
    test_indices = lapply(unique(set), function(s) which(set == s, arr.ind = TRUE))
  } else {
    if(tuning$CV > length(unique(tuning$blocking))) {
      message("WARNING: CV > number of unique values in blocking factor...setting CV = number of levles")
      tuning$CV = length(unique(tuning$blocking))
    }
    # same assignment as matrix(1:CV, nrow = n_blocks)[,1] but without the recycling warning
    # when the number of blocks is not a multiple of CV
    set = sample(rep_len(1:tuning$CV, length(unique(tuning$blocking))))
    set = set[as.integer((tuning$blocking))]
    test_indices = lapply(unique(set), function(s) which(set == s, arr.ind = TRUE))
  }

  for(k in seq_along(test_indices)) attr(test_indices[[k]], "seed") = sample.int(.Machine$integer.max, 1L)

  steps = tuning$steps
  tune_df = tibble::tibble(steps = 1:steps, test = 0, train = 0, models =  NA)
  for(i in 1:length(tuner)) {
    if(names(tuner)[[i]] == "hidden") {
      s = (lapply(1:steps, function(j) tuner[[i]]$sampler()))
      tune_df[["hidden"]] = s
    } else {
      tune_df[[names(tuner)[i]]] = sapply(1:steps, function(j) tuner[[i]]$sampler())
    }
  }



  parameters$formula = formula
  parameters$plot = FALSE
  parameters$verbose = FALSE


  if(parallel == FALSE) {
    pb = progress::progress_bar$new(total = steps,
                                    format = ":percent :eta || Hyperparameters: :hp || Test loss: :test_loss \n", clear = FALSE)
    results_boot = list()
    # start non parallel block
    for(i in 1:steps) {
      tmp_hp = tune_df[i,-(1:4)]
      format_hp = format_hyperparameters(tmp_hp)
        for(j in 1:ncol(tmp_hp)) {
          if(colnames(tmp_hp)[j] == "hidden") {
            parameters[[colnames(tmp_hp)[j]]] = rep(tmp_hp[1,j][[1]][[1]][1], tmp_hp[1,j][[1]][[1]][2])
          } else {
            parameters[[colnames(tmp_hp)[j]]] = unlist(tmp_hp[1,j])
          }
        }

        # start CV
        # Stop if training is aborted
        for(cv in test_indices) {
          #parameters$X = X[-cv,,drop=FALSE]
          #if(is.matrix(Y)) parameters$Y = Y[-cv,,drop=FALSE]
          #else parameters$Y = Y[-cv]
          parameters$data = data[-cv,,drop=FALSE]
          if(!is.null(weights)) parameters$weights = weights[-cv,,drop=FALSE]
          if(!is.null(blocks)) parameters$bootstrap_blocking_variable = blocks[-cv]
          m = muffle_na_loss(do.call(dnn, parameters))

          loss.fkt <- m$loss

          if(return_models) tune_df$models[[i]] = list(m)
          #tune_df$train[i] = tune_df$train[i]+ rev(m$losses$train_l[complete.cases(m$losses$train_l)])[1]*nrow(m$data$X)
          if(fit_failed(m) && !isFALSE(tuning$cancel)) {
            tune_df$test[i] = Inf
            break
          } else {
            tune_df$test[i] = tune_df$test[i] + fold_loss(m, data[cv,,drop=FALSE], Y_torch[cv], if(is.null(weights)) NULL else weights[cv, , drop = FALSE], device, attr(cv, "seed"))
          }
        }
      pb$tick(tokens = list(hp = format_hp, test_loss = round(tune_df$test[i], digits = 3)))
    }
  } else {
    if(is.logical(parallel)) {
      if(parallel) {
        parallel = parallel::detectCores() -1
      }
    }
    if(is.numeric(parallel)) {
      #backend = parabar::start_backend(parallel)
      #nodes = parabar::evaluate(backend, paste(Sys.info()[['nodename']], Sys.getpid(), sep='-'))
      #parabar::export(backend, ls(environment()), environment())
      backend = parallel::makeCluster(parallel)
      nodes = parallel::clusterEvalQ(backend, {paste(Sys.info()[['nodename']], Sys.getpid(), sep='-')})
      parallel::clusterExport(backend, ls(environment()), envir = environment())
    }
    # start parallel block
    # parabar::configure_bar(type = "modern", format = "[:bar] :percent :eta", width = round(getOption("width")/2), clear=FALSE)

    #tune_df <- parabar::par_lapply(backend, 1:steps, function(i) {
    tune_df = parallel::parLapply(backend, 1:steps, function(i) {

      requireNamespace("tibble")
      loss_obj <- response_loss(loss, Y, parameters$custom_parameters, NULL, weights)

      Y_torch <- format_Y_na(loss_obj, Y)

      if(NGPU > 1) {
        # who am I
        myself = paste(Sys.info()[['nodename']], Sys.getpid(), sep='-')
        dist = cbind(nodes,0:NGPU)
        dev = as.integer(as.numeric(dist[which(dist[,1] %in% myself, arr.ind = TRUE), 2]))
        Sys.setenv(CUDA_VISIBLE_DEVICES=dev)
      }


      tmp_hp = tune_df[i,-(1:4)]
      format_hp = format_hyperparameters(tmp_hp)
      for(j in 1:ncol(tmp_hp)) {
        if(colnames(tmp_hp)[j] == "hidden") {
          parameters[[colnames(tmp_hp)[j]]] = rep(tmp_hp[1,j][[1]][[1]][1], tmp_hp[1,j][[1]][[1]][2])
        } else {
          parameters[[colnames(tmp_hp)[j]]] = unlist(tmp_hp[1,j])
        }
      }
      # start CV
      # Stop if training is aborted
      for(cv in test_indices) {
        #parameters$X = X[-cv,,drop=FALSE]
        #if(is.matrix(Y)) parameters$Y = Y[-cv,,drop=FALSE]
        #else parameters$Y = Y[-cv]
        parameters$data = data[-cv,,drop=FALSE]
        if(!is.null(weights)) parameters$weights = weights[-cv,,drop=FALSE]
        if(!is.null(blocks)) parameters$bootstrap_blocking_variable = blocks[-cv]

        m = muffle_na_loss(do.call(dnn, parameters))

        loss.fkt <- m$loss

        if(return_models) tune_df$models[[i]] = list(m)
        tune_df$train[i] = tune_df$train[i]+ rev(m$losses$train_l[stats::complete.cases(m$losses$train_l)])[1]*nrow(m$data$X)

        if(fit_failed(m) && !isFALSE(tuning$cancel)) {
          tune_df$test[i] = Inf
          break
        } else {
          tune_df$test[i] = tune_df$test[i] + fold_loss(m, data[cv,,drop=FALSE], Y_torch[cv], if(is.null(weights)) NULL else weights[cv, , drop = FALSE], device, attr(cv, "seed"))
        }
      }
      return(tune_df[i,])
    })
    #parabar::stop_backend(backend)
    parallel::stopCluster(backend)
    tune_df = do.call(rbind, tune_df)
  }

  #parameters$X = X
  #parameters$Y = Y
  #parameters$Z = Z
  parameters$data = data
  parameters$weights = weights # reset to the full weights for the final model fit (was subset per CV fold above)
  parameters$bootstrap_blocking_variable = blocks

  parameters$bootstrap = tuning$bootstrap
  parameters$bootstrap_parallel = tuning$bootstrap_parallel

  tmp_hp = tune_df[which.min(tune_df$test),-(1:4)]
  for(j in 1:ncol(tmp_hp)) {
    if(colnames(tmp_hp)[j] == "hidden") {
      parameters[[colnames(tmp_hp)[j]]] = rep(tmp_hp[1,j][[1]][[1]][1], tmp_hp[1,j][[1]][[1]][2])
    } else {
      parameters[[colnames(tmp_hp)[j]]] = unlist(tmp_hp[1,j])
    }
  }

  # fit best model
  cat("Fitting final model...\n")
  parameters$checkpoints = final_checkpoints
  m = do.call(dnn, parameters)
  m$tuning = tune_df
  tuning$set = set
  tuning$test_indices = test_indices
  m$tuning_config = tuning
  return(m)

}

format_hyperparameters = function(hp) {
  res = ""
  for(i in 1:ncol(hp)) {
    if(colnames(hp)[i] == "hidden") {
      res = paste0(res, paste0("hidden = [", hp[i][[1]][[1]][1], " units, ", hp[i][[1]][[1]][2], " layers], "))
    } else {
      if(is.numeric(hp[1,i])) res = paste0(res, colnames(hp)[i], " = ", round(hp[1,i], 4), " ")
      else res = paste0(res, colnames(hp)[i], " = ", hp[1,i], " ")
    }
  }
  return(res)
}




check_hyperparameters = function(hidden  ,
                                 bias ,
                                 lambda ,
                                 alpha ,
                                 dropout,
                                 lr ,
                                 activation,
                                 batchsize,
                                 epochs) {

  out = list()
  if(inherits(hidden, "tune")) {

    if(is.null(hidden$values)) {
      if(is.null(hidden$lower)) hidden$lower = c(5, 1)
      if(is.null(hidden$upper)) hidden$upper = c(100, 10)
      if(is.null(hidden$fixed)) hidden$fixed = "both"

      if(hidden$fixed == "depth") {
        out$hidden$sampler = function() {
          return(c(sample(hidden$lower[1]:hidden$upper[1], 1), hidden$additional))
        }
      } else if(hidden$fixed == "width") {
        out$hidden$sampler = function() {
          return(c(hidden$additional, sample(hidden$lower[1]:hidden$upper[1], 1)))
        }
      } else {
        out$hidden$sampler = function() {
          return(c(sample(hidden$lower[1]:hidden$upper[1], 1), sample(hidden$lower[2]:hidden$upper[2], 1)))
        }
      }

    } else {
      checkmate::qassert(hidden$values,"M" )
      out$hidden$sampler = function() {

        indices = nrow(hidden$values)
        candidate = hidden$values[sample.int(indices, 1),]

        return(c(candidate[1], candidate[2]))
      }
    }

  }

  if(inherits(bias, "tune")) {

    if(is.null(bias$values)) {
      out$bias$sampler = function() {
        return(sample(c(TRUE, FALSE), 1))
      }
    } else {
      out$bias$sampler = function() {
        if(length(bias$values) > 1) return(sample(bias$values, 1))
        else return(bias$values)
      }
    }
  } else {
    checkmate::qassert(bias, "B+")
  }

  if(inherits(lambda, "tune")) {

    if(is.null(lambda$values)) {
      if(is.null(lambda$lower)) lambda$lower = 0.0
      if(is.null(lambda$upper)) lambda$upper = 0.5
      out$lambda$sampler = function() {
        return(stats::runif(1, lambda$lower, lambda$upper))
      }
    } else {

      out$lambda$sampler = function() {
        if(length(lambda$values) > 1) return(sample(lambda$values, 1))
        else return(lambda$values)
      }
    }
  } else {
    checkmate::qassert(lambda, "R1[0,)")
  }

  if(inherits(alpha, "tune")) {

    if(is.null(alpha$values)) {

      if(is.null(alpha$lower)) alpha$lower = 0.0
      if(is.null(alpha$upper)) alpha$upper = 1.0
      out$alpha$sampler = function() {
        return(stats::runif(1, alpha$lower, alpha$upper))
      }
    } else {
      out$alpha$sampler = function() {
        if(length(alpha$values) > 1) return(sample(alpha$values, 1))
        else return(alpha$values)
      }
    }
  } else {
    checkmate::qassert(alpha, "R1[0,1]")
  }

  if(inherits(activation, "tune")) {

    if(is.null(activation$values)) {

      if(is.null(activation$lower)) activation$lower = c("relu", "leaky_relu", "tanh", "elu", "rrelu", "prelu", "softplus",
                                                         "celu", "selu", "gelu", "relu6", "sigmoid", "softsign", "hardtanh", "tanhshrink",
                                                         "softshrink", "hardshrink", "log_sigmoid")
      out$activation$sampler = function() {
        return(sample(activation$lower, 1))
      }
    } else {
      out$activation$sampler = function() {
        if(length(activation$values) > 1) return(sample(activation$values, 1))
        else return(activation$values)
      }
    }
  } else {
    checkmate::qassert(activation, "S+[1,)")
  }


  if(inherits(dropout, "tune")) {
    if(is.null(dropout$values )) {
      if(is.null(dropout$lower)) dropout$lower = 0.0
      if(is.null(dropout$upper)) dropout$upper = 1.0
      out$dropout$sampler = function() {
        return(stats::runif(1, dropout$lower, dropout$upper))
      }
    } else {
      out$dropout$sampler = function() {
        if(length(dropout$values) > 1) return(sample(dropout$values, 1))
        else return(dropout$values)
      }
    }
  } else {
    checkmate::qassert(dropout, "R1[0,1]")
  }

  if(inherits(lr, "tune")) {
    if(is.null(lr$values)) {
      if(is.null(lr$lower)) lr$lower = 0.0
      if(is.null(lr$upper)) lr$upper = 1.0
      out$lr$sampler = function() {
        return(stats::runif(1, lr$lower, lr$upper))
      }
    } else {
      out$lr$sampler = function() {
        if(length(lr$values) > 1) return(sample(lr$values, 1))
        else return(lr$values)
      }
    }
  } else {
    checkmate::qassert(lr, "R1[0,100]")
  }


  if(inherits(batchsize, "tune")) {
    if(is.null(batchsize$values)) {
      if(is.null(batchsize$lower)) batchsize$lower = 1
      if(is.null(batchsize$upper)) batchsize$upper = 100
      out$batchsize$sampler = function() {
        return(sample(batchsize$lower:batchsize$upper, 1))
      }
    } else {
      out$batchsize$sampler = function() {
        if(length(batchsize$values) > 1) return(sample(batchsize$values, 1))
        else return(batchsize$values)
      }
    }
  }

  if(inherits(epochs, "tune")) {
    if(is.null(epochs$values)) {
      if(is.null(epochs$lower)) epochs$lower = 1
      if(is.null(epochs$upper)) epochs$upper = 300
      out$epochs$sampler = function() {
        return(sample(epochs$lower:epochs$upper, 1))
      }
    } else {
      out$epochs$sampler = function() {
        if(length(epochs$values) > 1) return(sample(epochs$values, 1))
        else return(epochs$values)
      }
    }
  }
  return(out)
}



