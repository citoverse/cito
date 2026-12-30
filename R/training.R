train_model <- function(model,  epochs, device, train_dl, valid_dl=NULL, plot_new = FALSE, init_optimizer=TRUE, resume = FALSE){
  checkpoints = model$training_properties$checkpoints
  model$net$to(device = device)
  model$loss$to(device = device)
  model$net$train(TRUE)
  model$loss$train(TRUE)
  previous_ok = !identical(model$successfull, 0)
  model$successfull = 1
  model$use_model_epoch <- "last"
  model$loaded_model_epoch <- "last"
  model$net$cito_loaded_epoch = "last"

  has_weights = model$training_properties$has_weights

  hooks = model$training_properties$hooks
  model$hooks_result = list()

  # built on the target device and then loaded: an optimizer kept across a device move holds disconnected tensors
  net_parameters = model$net$parameters
  parameters = c(net_parameters, model$loss$parameters)
  optimizer <- get_optimizer(optimizer = model$training_properties$optimizer,
                             parameters = parameters,
                             lr = model$training_properties$lr)
  scheduler <- NULL
  if(!is.null(model$training_properties$lr_scheduler)){
    scheduler <- get_lr_scheduler(lr_scheduler = model$training_properties$lr_scheduler, optimizer = optimizer)
  }
  if(!init_optimizer) {
    problem = optimizer_state_problem(model, parameters, previous_ok, epochs)
    if(is.null(problem)) {
      optimizer$load_state_dict(torch::torch_load(model$optimizer_state$optimizer, device = device))
      if(!is.null(scheduler)) scheduler$load_state_dict(model$optimizer_state$scheduler)
    } else {
      message(paste0("Optimizer and learning rate scheduler are re-initialized: ", problem, "."))
    }
  }

  best_train_loss = Inf
  best_val_loss = Inf
  counter = 0
  # continuing on the same data: early stopping and the best epoch carry on from the previous training
  if(resume && !is.null(model$losses)) {
    done = model$losses[!is.na(model$losses$train_l), , drop = FALSE]
    previous = if(is.null(valid_dl)) done$train_l else done$valid_l
    if(any(is.finite(previous))) {
      best = which.min(previous)
      if(is.null(valid_dl)) best_train_loss = previous[best] else best_val_loss = previous[best]
      counter = nrow(done) - best + 1
    }
  }

  # a checkpoint continued on its own data repeats the uninterrupted run (data order, dropout, masks)
  # the caller's generators are put back afterwards, a resume must not reset the session's random stream
  if(resume && !is.null(model$checkpoint_rng)) {
    caller = current_rng()
    on.exit(restore_rng(caller), add = TRUE)
    restore_rng(model$checkpoint_rng)
  }
  model$checkpoint_rng = NULL

  # model.rds (data, settings) once per training, then the state it starts from; both carry the same id, so a
  # state.rds left in the folder by another training is never combined with this model.rds
  if(!is.null(checkpoints)) {
    model$checkpoint_id = paste0(Sys.getpid(), "-", format(as.numeric(Sys.time()), digits = 16))
    skeleton = model
    skeleton$net = NULL
    write_checkpoint(checkpoints$path, "model.rds", skeleton)
    write_checkpoint(checkpoints$path, "state.rds", checkpoint_state(model, sum(!is.na(model$losses$train_l)), optimizer, scheduler, parameters), compress = FALSE)
  }

  if(is.null(model$losses)){
    model$losses <- data.frame(epoch=c(1:epochs),train_l=NA,valid_l= NA)
  }else{
    model$losses <- rbind(model$losses,
                          data.frame(epoch=c((max(model$losses$epoch)+1):(max(model$losses$epoch)+epochs)),train_l=NA,valid_l= NA))
  }

  penalty = penalty_groups(model, net_parameters)
  metrics = model$training_properties$metrics
  score_train = !is.null(metrics) && (is.null(valid_dl) || isTRUE(model$training_properties$metrics_train))

  if(in_fork() && !is.null(fork_state$trained) && fork_state$trained != Sys.getpid())
    stop("Training in a forked process (parallel::mclapply(), future::multicore) deadlocks once the parent R session has trained a torch model. ",
         "Use a PSOCK cluster (parallel::makePSOCKcluster(), future::multisession), callr, or the parallel options of cito (bootstrap_parallel, config_tuning(parallel = )).", call. = FALSE)
  fork_state$trained = Sys.getpid()
  stopped_early = FALSE
  for (epoch in min(which(is.na(model$losses$train_l))):(epochs+ min(which(is.na(model$losses$train_l))) - 1)) {
    train_l <- c()
    train_batches = list()
    model$training_properties$epoch <- epoch

    ### Batch evaluation ###
    coro::loop(for (b in train_dl) {
      optimizer$zero_grad()

      b <- lapply(b, function(x) x$to(device=device, non_blocking= TRUE))

      weights <- if (has_weights) b[[length(b) - 1]] else NULL
      inputs  <- if (has_weights) b[-c(length(b) - 1, length(b))] else b[-length(b)]
      target = b[[length(b)]]

      output <- forward_net(model, inputs)

      loss <- if (has_weights) {
        model$loss(output, target, weights = weights)$mean()
      } else  {
        model$loss(output, target)$mean()
      }

      loss$backward()
      penalty_gradient(penalty, optimizer)

      optimizer$step()
      penalty_prox(penalty, optimizer)

      train_l <- c(train_l, loss$item())
      if(score_train) train_batches = c(train_batches, list(metric_batch(model, output, target)))
    })

    # the epoch mean, not the last batch: a NaN or Inf in any batch has already corrupted the weights
    if(!is.finite(mean(train_l))) {
      warning(loss_na_warning(model, inputs, target))
      model$successfull = 0
      break
    }

    model$losses$train_l[epoch] <- mean(train_l)

    if(score_train) model$metrics = rbind(model$metrics, metric_rows(metrics, train_batches, epoch, "train", model$loss$responses))

    if(epoch >= model$training_properties$burnin) {
      if(model$losses$train_l[epoch] > model$training_properties$baseloss) {
        if(model$training_properties$verbose) cat("Cancel training because loss is still above baseline, please adjust hyperparameters. See vignette('B-Training_neural_networks') for help.\n")
        model$successfull = 0
        break
      }
    }

    if(!is.null(hooks)) {

      # Assume that hooks is a list of functions...and we will just pass everything to the hooks, maybe as an environment?

      hook_result = lapply(hooks, function(f) {
        environment(f) = environment()
        return(f())
      })

      if(!is.null(unlist(hook_result))) model$hooks_result = append(model$hooks_result,  hook_result)

      .null = lapply(hooks, function(f) {
        environment(f) = rlang::env()
        return(NULL)
      })

    }

    if(!is.null(valid_dl)) {
      model$net$train(FALSE)
      model$loss$train(FALSE)

      valid_l <- c()
      valid_batches = list()

      # $train(FALSE) only switches dropout and batch norm; autograd stays on, so without this
      # every validation batch builds a graph it never uses. On a fine-tuned MobileNetV2 that is
      # the difference between fitting on a 24 GB card and an out-of-memory error.
      torch::with_no_grad({
      coro::loop(for (b in valid_dl) {
        b <- lapply(b, function(x) x$to(device=device, non_blocking= TRUE))

        weights <- if (has_weights) b[[length(b) - 1]] else NULL
        inputs  <- if (has_weights) b[-c(length(b) - 1, length(b))] else b[-length(b)]
        target  <- b[[length(b)]]

        output <- forward_net(model, inputs)

        loss <- if (has_weights) model$loss(output, target, weights = weights)$mean()
                else model$loss(output, target)$mean()
        valid_l <- c(valid_l, loss$item())
        if(!is.null(metrics)) valid_batches = c(valid_batches, list(metric_batch(model, output, target)))
      })
      })
      model$losses$valid_l[epoch] <- mean(valid_l)
      if(!is.null(metrics)) model$metrics = rbind(model$metrics, metric_rows(metrics, valid_batches, epoch, "valid", model$loss$responses))

      model$net$train(TRUE)
      model$loss$train(TRUE)
    }

    ### learning rate scheduler ###
    if(!is.null(scheduler)){
      if(model$training_properties$lr_scheduler$lr_scheduler == "reduce_on_plateau"){
        if(!is.null(valid_dl)){
          scheduler$step(model$losses$valid_l[epoch])
        }else{
          scheduler$step(model$losses$train_l[epoch])
        }
      }else{
        scheduler$step()
      }
    }

    if(!is.null(valid_dl)){
      if(model$training_properties$verbose) cat(sprintf("Loss at epoch %d: training: %3.3f, validation: %3.3f, lr: %3.5f%s\n",
                              epoch, model$losses$train_l[epoch], model$losses$valid_l[epoch],optimizer$param_groups[[1]]$lr, metric_text(model$metrics, epoch)))
    }else{
      if (model$training_properties$verbose) cat(sprintf("Loss at epoch %d: %3f, lr: %3.5f%s\n", epoch, model$losses$train_l[epoch],optimizer$param_groups[[1]]$lr, metric_text(model$metrics, epoch)))
    }

    ### create plot ###
    main <- switch (class(model),
      citodnn = "Training of DNN",
      citocnn = "Training of CNN",
      citommn = "Training of MMN"
    )
    if(model$training_properties$plot && !is.null(metrics)) visualize_with_metrics(model, epoch, main)
    else if(model$training_properties$plot) visualize.training(model$losses,epoch, main = main, new = plot_new, baseline = model$training_properties$baseloss)
    plot_new <- FALSE

    # Save best weights
    if(!is.null(valid_dl)) {
      if(model$losses$valid_l[epoch] < best_val_loss) {
        best_val_loss = model$losses$valid_l[epoch]
        # model$net$to(device = "cpu") # do not move object back to cpu during training, otherwise tensors will be disconnected from optimizer!!!
        # model$loss$to(device = "cpu")
        model$best_epoch_net_state_dict <- torch::torch_serialize(model$net$state_dict())
        model$best_epoch_loss_state_dict <- torch::torch_serialize(model$loss$state_dict())
        # model$net$to(device = device)
        # model$loss$to(device = device)
        counter = 0
      }
    } else {
      if(model$losses$train_l[epoch] < best_train_loss) {
        best_train_loss = model$losses$train_l[epoch]
        # model$net$to(device = "cpu")
        # model$loss$to(device = "cpu")
        model$best_epoch_net_state_dict <- torch::torch_serialize(model$net$state_dict())
        model$best_epoch_loss_state_dict <- torch::torch_serialize(model$loss$state_dict())
        # model$net$to(device = device)
        # model$loss$to(device = device)
        counter = 0
      }
    }

    if(!is.null(checkpoints) && epoch %% checkpoints$every == 0 && finite_weights(parameters)) {
      write_checkpoint(checkpoints$path, "state.rds", checkpoint_state(model, epoch, optimizer, scheduler, parameters), compress = FALSE)
    }

    ### early stopping ###
    if(counter >= model$training_properties$early_stopping) {
      stopped_early = TRUE
      break
    }
    counter = counter + 1


  }

  model$net$to(device = "cpu")
  model$loss$to(device = "cpu")

  model$last_epoch_net_state_dict <- torch::torch_serialize(model$net$state_dict())
  model$last_epoch_loss_state_dict <- torch::torch_serialize(model$loss$state_dict())

  model$optimizer_state = optimizer_snapshot(model, optimizer, scheduler, parameters)
  model$optimizer = NULL
  # non-finite weights (a diverged training) never overwrite the last checkpoint
  if(!is.null(checkpoints) && finite_weights(parameters)) {
    write_checkpoint(checkpoints$path, "state.rds", checkpoint_state(model, sum(!is.na(model$losses$train_l)), optimizer, scheduler, parameters), compress = FALSE)
  }

  # early stopping ran on past the best epoch by its patience, so the model continues with the weights of the best epoch
  use = if(stopped_early) "best" else "last"
  if(stopped_early) {
    model$net$load_state_dict(torch::torch_load(model$best_epoch_net_state_dict))
    model$loss$load_state_dict(torch::torch_load(model$best_epoch_loss_state_dict))
  }
  model$use_model_epoch <- use
  model$loaded_model_epoch <- use
  model$net$cito_loaded_epoch = use

  model$net$eval()
  model$loss$eval()

  return(model)
}

optimizer_snapshot = function(model, optimizer, scheduler, parameters) {
  list(optimizer = torch::torch_serialize(optimizer$state_dict()),
       scheduler = scheduler_state(scheduler),
       shapes = lapply(parameters, dim),
       config = model$training_properties[c("optimizer", "lr", "lr_scheduler")])
}

# everything train_model() changes; model.rds holds the rest, data included, so a checkpoint costs about three
# copies of the weights (last, best, optimizer moments) however large the data are
checkpoint_state = function(model, epoch, optimizer, scheduler, parameters) {
  cpu = function(sd) torch::torch_serialize(lapply(sd, function(t) t$cpu()))
  list(epoch = epoch,
       checkpoint_id = model$checkpoint_id,
       losses = if(epoch > 0) model$losses[seq_len(epoch), , drop = FALSE],
       metrics = model$metrics,
       hooks_result = model$hooks_result,
       successfull = model$successfull,
       last_epoch_net_state_dict = cpu(model$net$state_dict()),
       last_epoch_loss_state_dict = cpu(model$loss$state_dict()),
       best_epoch_net_state_dict = model$best_epoch_net_state_dict,
       best_epoch_loss_state_dict = model$best_epoch_loss_state_dict,
       optimizer_state = optimizer_snapshot(model, optimizer, scheduler, parameters),
       checkpoint_rng = current_rng())
}

finite_weights = function(parameters) all(vapply(parameters, function(p) as.logical(p$isfinite()$all()$item()), logical(1)))

current_rng = function() list(r = get0(".Random.seed", envir = globalenv(), inherits = FALSE), torch = torch::as_array(torch::torch_get_rng_state()))

# saved under a temporary name and renamed, so that a job killed while writing leaves the previous checkpoint intact
write_checkpoint = function(path, file, object, compress = TRUE) {
  dir.create(path, showWarnings = FALSE, recursive = TRUE)
  final = file.path(path, file)
  tmp = file.path(path, paste0(".", file, ".tmp", Sys.getpid()))
  saveRDS(object, tmp, compress = compress)
  if(!file.rename(tmp, final)) {
    unlink(tmp)
    warning(sprintf("Could not write the checkpoint '%s'.", final), call. = FALSE)
  }
}

replicate_checkpoints = function(checkpoints, b) {
  if(!is.null(checkpoints)) checkpoints$path = file.path(checkpoints$path, paste0("replicate_", b))
  checkpoints
}

restore_rng = function(rng) {
  if(!is.null(rng$r)) assign(".Random.seed", rng$r, envir = globalenv())
  else if(exists(".Random.seed", envir = globalenv(), inherits = FALSE)) rm(".Random.seed", envir = globalenv())
  torch::torch_set_rng_state(torch::torch_tensor(rng$torch, dtype = torch::torch_uint8()))
}

# one penalty group for the network and one per e() and fe(); biases, frozen weights and loss parameters are never penalized (#106)
penalty_groups = function(model, net_parameters) {
  props = model$model_properties
  # a masked dnn() wraps the network, so its parameters carry the prefix "inner."
  pre = if(inherits(model, "citodnn") && !is.null(props$masking)) "inner." else ""
  own = embedding_groups(props$embeddings, pre)
  if(inherits(model, "citommn")) for(j in seq_along(props$subModules)) {
    own = c(own, embedding_groups(props$subModules[[j]]$embeddings, paste0("subModules.", j - 1, ".")))
  }
  if(!is.null(props$fe)) own = c(own, list(c(list(names = paste0(pre, "fe.weight")), props$fe[c("lambda", "alpha")])))
  network = list(names = setdiff(names(net_parameters), unlist(lapply(own, function(g) g$names))),
                 lambda = model$training_properties$lambda, alpha = model$training_properties$alpha)
  groups = lapply(c(list(network), own), function(g) {
    g$params = Filter(function(p) p$requires_grad && p$dim() > 1, net_parameters[intersect(g$names, names(net_parameters))])
    g
  })
  Filter(function(g) g$lambda > 0 && length(g$params) > 0, groups)
}

embedding_groups = function(embeddings, prefix) {
  lapply(seq_along(embeddings$args), function(i) {
    c(list(names = paste0(prefix, "e_", i, ".weight")), embeddings$args[[i]][c("lambda", "alpha")])
  })
}

has_prox = function(optimizer) inherits(optimizer, c("optim_sgd", "optim_adam"))

# L2 enters the gradient (coupled); L1 only where the optimizer has no proximal step (subgradient, no exact zeros)
penalty_gradient = function(groups, optimizer) {
  prox = has_prox(optimizer)
  torch::with_no_grad(for(g in groups) for(p in g$params) {
    if(torch::is_undefined_tensor(p$grad)) next
    if(g$alpha > 0) p$grad$add_(p, alpha = 2 * g$lambda * g$alpha)
    if(!prox && g$alpha < 1) p$grad$add_(p$sign(), alpha = g$lambda * (1 - g$alpha))
  })
}

# L1 as soft-thresholding after the step, scaled by the step the optimizer takes per unit of gradient
penalty_prox = function(groups, optimizer) {
  if(!has_prox(optimizer)) return(invisible(NULL))
  h = optimizer$param_groups[[1]]
  torch::with_no_grad(for(g in groups) for(p in g$params) {
    if(g$alpha == 1 || torch::is_undefined_tensor(p$grad)) next
    tau = g$lambda * (1 - g$alpha) * step_multiplier(optimizer, h, p)
    p$copy_(p$sign() * (p$abs() - tau)$clamp(min = 0))
  })
}

step_multiplier = function(optimizer, h, p) {
  if(inherits(optimizer, "optim_sgd")) {
    m = h$momentum
    if(m == 0) return(h$lr)
    # optim_sgd keeps no step count; its first step copies the gradient into the buffer undampened
    s = optimizer$state$get(p)
    s$cito_step = if(is.null(s$cito_step)) 1 else s$cito_step + 1
    optimizer$state$set(p, s)
    buf = m^(s$cito_step - 1) + (1 - h$dampening) * (1 - m^(s$cito_step - 1)) / (1 - m)
    if(isTRUE(h$nesterov)) return(h$lr * (1 + m * buf))
    return(h$lr * buf)
  }
  s = optimizer$state$get(p)
  v = if(isTRUE(h$amsgrad)) s$max_exp_avg_sq else s$exp_avg_sq
  # a constant gradient makes exp_avg carry (1 - beta1^t), which cancels the 1/bias_correction1 of the step
  mult = h$lr / (v$sqrt() / sqrt(1 - h$betas[[2]]^s$step) + h$eps)
  # without any gradient so far, lr/eps would zero the weight in one step
  mult$masked_fill(v == 0, h$lr)
}



visualize.training <- function(losses,epoch, main, new = FALSE, baseline = NULL){
  if (epoch==1|new){

    # training that aborted on an NA loss leaves no finite value to scale the axis with
    ymax = suppressWarnings(max(losses$train_l, losses$valid_l, baseline, na.rm = TRUE))
    if(!is.finite(ymax)) ymax = 1

    graphics::plot(c(),c(),xlim=c(1,nrow(losses)),ylim=c(0,ymax),
                   main= main,
                   xlab= "epoch",
                   ylab= "loss",
                   las = 1)
    if(!is.na(losses$valid_l[1])) {
      if(!is.logical(baseline))  {
        graphics::legend("topright",legend= c("training","validation", "baseline"),
                         col= c("#5B84B1FF","#FC766AFF", "#00c49aAA"),lty=1, cex=0.8,
                         title="Line types", bg='white', bty = "n")
      } else {
        graphics::legend("topright",legend= c("training","validation"),
                         col= c("#5B84B1FF","#FC766AFF"),lty=1, cex=0.8,
                         title="Line types", bg='white', bty = "n")
      }
    } else {
      if(!is.logical(baseline))  {
        graphics::legend("topright",legend= c("training", "baseline"),
                         col= c("#5B84B1FF","#00c49aAA"),lty=1, cex=0.8,
                         title="Line types", bg='white', bty = "n")
      } else {
        graphics::legend("topright",legend= c("training"),
                         col= c("#5B84B1FF"),lty=1, cex=0.8,
                         title="Line types", bg='white', bty = "n")
        }



    }
    graphics::points(x=c(1),y=c(losses$train_l[1]),pch=19, col="#5B84B1FF", lty=1)
    graphics::points(x=c(1),y=c(losses$valid_l[1]),pch=18, col="#FC766AFF", lty=1)
    if(!is.logical(baseline)) graphics::abline(h = baseline, col = "#00c49aAA", lwd = 1.8)
    if(epoch > 1){
      for ( i in c(2:epoch)){
        graphics::lines(c(i-1,i), c(losses$train_l[i-1],losses$train_l[i]), pch=19, col="#5B84B1FF", type="b", lty=1)
        graphics::lines(c(i-1,i), c(losses$valid_l[i-1],losses$valid_l[i]), pch=18, col="#FC766AFF", type="b", lty=1)
      }
    }
  } else{

    graphics::lines(c(epoch-1,epoch), c(losses$train_l[epoch-1],losses$train_l[epoch]), pch=19, col="#5B84B1FF", type="b", lty=1)
    graphics::lines(c(epoch-1,epoch), c(losses$valid_l[epoch-1],losses$valid_l[epoch]), pch=18, col="#FC766AFF", type="b", lty=1)
  }
}

#' Visualize training of Neural Network
#'
#' @description
#'
#' After training a model with cito, this function helps to analyze the training process and decide on best performing model.
#' Creates a 'plotly' figure which allows to zoom in and out on training graph
#'
#' @details
#' The baseline loss is the most important reference. If the model was not able to achieve a better (lower) loss than the baseline (which is the loss for a intercept only model), the model probably did not converge. Possible reasons include an improper learning rate, too few epochs, or too much regularization. See the `?dnn` help or the `vignette("B-Training_neural_networks")`.
#'
#'
#' @param object a model created by \code{\link{dnn}}, \code{\link{cnn}} or \code{\link{mmn}}
#' @return a 'plotly' figure
#' @example /inst/examples/analyze_training-example.R
#' @export

analyze_training<- function(object){

  if (!requireNamespace("plotly", quietly = TRUE)) {
    stop(
      "Package \"plotly\" must be installed to use this function.",
      call. = FALSE
    )
  }

  if(!inherits(object, c("citodnn", "citodnnBootstrap", "citocnn", "citommn"))) stop("Function requires an object of class citodnn, citodnnBootstrap, citocnn or citommn")


  if(inherits(object, c("citodnn", "citocnn", "citommn"))) {
    fig <- plotly::plot_ly(object$losses, type = 'scatter', mode = 'lines+markers',
                           width = 900)

    fig<- plotly::add_trace(fig,x = ~epoch, y = ~train_l,text = "Training Loss",
                            line = list(color = "#5B84B1FF"),
                            marker =list(color = "#5B84B1FF"), name = "Training loss" )
    if(length(object$training_properties$validation) > 1 || object$training_properties$validation>0)  {
      fig<- plotly::add_trace(fig,x = ~epoch, y = ~valid_l, text ="Validation loss",
                              line = list(color = "#FC766AFF"),
                              marker =list(color = "#FC766AFF"), name = "Validation loss")
    }

    # "#5B84B1FF","#FC766AFF" training, validation
    fig <- plotly::layout(fig, shapes = list(type = "line",
                                             x0 = 0,
                                             x1 = 1,
                                             showlegend = TRUE,
                                             name = "Baseline loss",
                                             xref = "paper",
                                             y0 = object$training_properties$baseloss,
                                             y1 = object$training_properties$baseloss,
                                             line = list(color = "#00c49aAA")
    ))
    if(inherits(object, "citodnn")) title <- 'DNN Training'
    else if(inherits(object, "citocnn")) title <- 'CNN Training'
    else if(inherits(object, "citommn")) title <- 'MMN Training'
    fig<- plotly::layout(fig,
                         title=title,
                         xaxis = list(zeroline = FALSE),
                         yaxis = list(zeroline = FALSE,
                                      fixedrange = FALSE,
                                      title = "Training loss"))

    return(fig)
  }

  if(inherits(object, "citodnnBootstrap")) {

    train_l = sapply(object$models, function(i) i$losses$train_l)
    base_loss = mean(sapply(object$models, function(i) i$training_properties$baseloss))
    fig <- plotly::plot_ly(type = 'scatter', mode = 'lines+markers',
                           width = 900)

    fig <- plotly::layout(fig, shapes = list(type = "line",
                                             x0 = 0,
                                             x1 = 1,
                                             showlegend = TRUE,
                                             name = "Baseline loss",
                                             xref = "paper",
                                             y0 = base_loss,
                                             y1 = base_loss,
                                             line = list(color = "#00c49aAA")
    ))

    for(i in 1:length(object$models)) {
      fig = plotly::add_trace(fig, x = object$models[[1]]$losses$epoch, name = i,
                              y = train_l[,i])
    }
    fig<- plotly::layout(fig,
                         title='DNN Training',
                         xaxis = list(zeroline = FALSE),
                         yaxis = list(zeroline = FALSE,
                                      fixedrange = FALSE,
                                      title = "Training loss"))
    return(fig)
  }

}




#' Creation of customized learning rate scheduler objects
#'
#' Helps create custom learning rate schedulers for \code{\link{dnn}}.
#'
#' @param type String defining which type of scheduler should be used. See Details.
#' @param verbose If TRUE, additional information about scheduler will be printed to console.
#' @param ... additional arguments to be passed to scheduler. See Details.
#' @return object of class cito_lr_scheduler to give to \code{\link{dnn}}
#'
#' @details
#'
#' different learning rate scheduler need different variables, these functions will tell you which variables can be set:
#' - lambda: \code{\link[torch]{lr_lambda}}
#' - multiplicative: \code{\link[torch]{lr_multiplicative}}
#' - reduce_on_plateau: \code{\link[torch]{lr_reduce_on_plateau}}
#' - one_cycle: \code{\link[torch]{lr_one_cycle}}
#' - step: \code{\link[torch]{lr_step}}
#'
#'
#' @example /inst/examples/config_lr_scheduler-example.R
#'
#' @export

config_lr_scheduler <- function(type = c("lambda", "multiplicative", "reduce_on_plateau", "one_cycle", "step"),
                                verbose = FALSE, ...){

  checkmate::qassert(verbose,"B1")
  type <- match.arg(tolower(type), choices =  c("lambda", "multiplicative", "reduce_on_plateau", "one_cycle", "step"))
  out <- list()
  out$lr_scheduler <- type
  class(out) <- "cito_lr_scheduler"
  # evaluated values, a symbol from match.call() is not found inside a function or on a tuning worker (#140)
  mc <- list(..., verbose = verbose)
  if (verbose) cat(paste0("Learning rate Scheduler ",out$lr_scheduler, "\n"))
  if (out$lr_scheduler == "lambda"){
    if("lr_lambda" %in% names(mc)){
      out$lr_lambda <- mc$lr_lambda
      if (verbose) cat(paste0("lr_lambda: [", deparse1(out$lr_lambda), "]\n"))
    } else{
      warning("You need to supply lr_lambda to this function")
    }
    out$last_epoch <- check_call_config(mc = mc, "last_epoch", standards = formals(torch::lr_lambda),
                                        check_var = "R1", verbose = verbose)
    out$verbose <- check_call_config(mc = mc, "verbose", standards =formals(torch::lr_lambda),
                                     check_var = "B1", verbose = verbose)

  }else if (out$lr_scheduler == "multiplicative"){
    if("lr_lambda" %in% names(mc)){
      out$lr_lambda <- mc$lr_lambda
      if (verbose) cat(paste0("lr_lambda: [", deparse1(out$lr_lambda), "]\n"))
    } else{
      warning("You need to supply lr_lambda to this function")
    }
    out$last_epoch <- check_call_config(mc = mc, "last_epoch", standards = formals(torch::lr_multiplicative),
                                        check_var = "R1", verbose = verbose)
    out$verbose <- check_call_config(mc = mc, "verbose", standards = formals(torch::lr_multiplicative),
                                     check_var = "B1", verbose = verbose)

  }else if (out$lr_scheduler == "reduce_on_plateau"){
    out$mode <- check_call_config(mc = mc, "mode", standards = formals(torch::lr_reduce_on_plateau),
                                  check_var = F, verbose = verbose)
    out$factor <- check_call_config(mc = mc, "factor", standards = formals(torch::lr_reduce_on_plateau),
                                    check_var = "R1", verbose = verbose)
    out$patience <- check_call_config(mc = mc, "patience", standards = formals(torch::lr_reduce_on_plateau),
                                      check_var = "R1", verbose = verbose)
    out$threshold <-  check_call_config(mc = mc, "threshold", standards = formals(torch::lr_reduce_on_plateau),
                                        check_var = "R1", verbose = verbose)
    out$threshold_mode <- check_call_config(mc = mc, "threshold_mode", standards = formals(torch::lr_reduce_on_plateau),
                                            check_var = F, verbose = verbose)
    out$cooldown <- check_call_config(mc = mc, "cooldown", standards = formals(torch::lr_reduce_on_plateau),
                                      check_var = "R1", verbose = verbose)
    out$min_lr <- check_call_config(mc = mc, "min_lr", standards = formals(torch::lr_reduce_on_plateau),
                                    check_var = F, verbose = verbose)
    out$eps <- check_call_config(mc = mc, "eps", standards = formals(torch::lr_reduce_on_plateau),
                                 check_var = "R1", verbose = verbose)
    out$verbose <- check_call_config(mc = mc, "verbose", standards = formals(torch::lr_reduce_on_plateau),
                                       check_var = "B1", verbose = verbose)




  }else if (out$lr_scheduler == "one_cycle"){
    if("max_lr" %in% names(mc)){
      out$max_lr <- mc$max_lr
      if (verbose) cat(paste0("max_lr: [", out$max_lr, "]\n"))
    } else{
      warning("You need to supply max_lr to this function")
    }
    out$total_steps <- check_call_config(mc = mc, "total_steps", standards = formals(torch::lr_one_cycle),
                                         check_var = F, verbose = verbose)
    out$epochs <- check_call_config(mc = mc, "epochs", standards = formals(torch::lr_one_cycle),
                                    check_var = F, verbose = verbose)
    out$steps_per_epoch <- check_call_config(mc = mc, "steps_per_epoch", standards = formals(torch::lr_one_cycle),
                                             check_var = F, verbose = verbose)
    out$pct_start <- check_call_config(mc = mc, "pct_start", standards = formals(torch::lr_one_cycle),
                                       check_var = "R1", verbose = verbose)
    out$anneal_strategy <- check_call_config(mc = mc, "anneal_strategy", standards = formals(torch::lr_one_cycle),
                                             check_var = "S+", verbose = verbose)
    out$cycle_momentum <- check_call_config(mc = mc, "cycle_momentum", standards = formals(torch::lr_one_cycle),
                                            check_var = "B1", verbose = verbose)
    out$base_momentum <- check_call_config(mc = mc, "base_momentum", standards = formals(torch::lr_one_cycle),
                                           check_var = F, verbose = verbose)
    out$max_momentum <- check_call_config(mc = mc, "max_momentum", standards = formals(torch::lr_one_cycle),
                                          check_var = F, verbose = verbose)
    out$div_factor <- check_call_config(mc = mc, "div_factor", standards = formals(torch::lr_one_cycle),
                                        check_var = "R1", verbose = verbose)

    out$last_epoch <- check_call_config(mc = mc, "last_epoch", standards = formals(torch::lr_one_cycle),
                                        check_var = "R1", verbose = verbose)

    out$final_div_factor <- check_call_config(mc = mc, "final_div_factor", standards = formals(torch::lr_one_cycle),
                                              check_var = "R1", verbose = verbose)
    out$verbose <- check_call_config(mc = mc, "verbose", standards = formals(torch::lr_one_cycle),
                                     check_var = "B1", verbose = verbose)


  }else if (out$lr_scheduler == "step"){
    if("step_size" %in% names(mc)){
      out$step_size <- mc$step_size
      if (verbose) cat(paste0("step_size: [", out$step_size, "]\n"))
    } else{
      warning("You need to supply step_size to this function")
    }
    out$gamma <- check_call_config(mc = mc, "gamma", standards = formals(torch::lr_step),
                                   check_var = "R1", verbose = verbose)
    out$last_epoch <- check_call_config(mc = mc, "last_epoch", standards = formals(torch::lr_step),
                                        check_var = "R1", verbose = verbose)



  }

  for(var in names(mc)){
    if(!(var %in%c( "type", "verbose"))){
      if(!(var%in% names(out))){
        warning(paste0(var, " could not be assigned to ", out$lr_scheduler," scheduler \n"))
      }
    }
  }

  return(out)
}


get_lr_scheduler<- function(lr_scheduler, optimizer){

  if(!inherits(lr_scheduler, "cito_lr_scheduler")){
    stop( "Please provide a learning rate scheduler config object created by config_lr_scheduler()")
  }

  # by name: positionally, one_cycle received last_epoch and final_div_factor swapped
  args <- lr_scheduler[names(lr_scheduler) != "lr_scheduler"]
  # values not given in the call are taken from the torch formals and are still unevaluated
  args <- lapply(args, function(a) {
    if(is.list(a) && length(a) == 1) a <- a[[1]]
    if(is.language(a)) a <- eval(a)
    a
  })
  param_lr_scheduler <- c(list(optimizer = optimizer), args)
  scheduler <- switch(tolower(lr_scheduler$lr_scheduler),
                      "step" = do.call(torch::lr_step,param_lr_scheduler),
                      "one_cycle" = do.call(torch::lr_one_cycle,param_lr_scheduler),
                      "multiplicative" = do.call(torch::lr_multiplicative,param_lr_scheduler),
                      "reduce_on_plateau" = do.call(torch::lr_reduce_on_plateau,param_lr_scheduler),
                      "lambda" = do.call(torch::lr_lambda,param_lr_scheduler),
                      stop(paste0("lr_scheduler = ",lr_scheduler," is not supported")))

  return(scheduler)
}

# A masked dnn(), cnn() or mmn() scores only the hidden cells of a response given as input, so in training and
# validation it returns them with the prediction.
forward_net = function(model, inputs) {
  if(inherits(model, "citommn")) return(model$net(inputs, scored = length(model$model_properties$masking$resp) > 0))
  if(inherits(model, "citocnn") && !is.null(model$model_properties$masking)) return(model$net(inputs[[1]], inputs[[2]], scored = TRUE))
  scored = if(is.null(model$model_properties$masking)) list() else list(scored = TRUE)
  if(inherits(model, "citodnn") && isTRUE(model$net$has_embeddings)) do.call(model$net, c(list(inputs[[1]], inputs[[2]]), scored))
  else do.call(model$net, c(list(inputs[[1]]), scored))
}

#' Checkpoints during training
#'
#' Configures \code{checkpoints} in \code{\link{dnn}}, \code{\link{cnn}} and \code{\link{mmn}}: the training is saved to a folder while it runs, so that a job that is killed (time limit, crash, lost connection) can be resumed with \code{\link{load_checkpoint}} and \code{\link{continue_training}}.
#'
#' @details
#' The folder holds two files. \code{model.rds} is written once at the start of every training (\code{dnn()}, \code{cnn()}, \code{mmn()} or \code{continue_training()}) and holds the model object with its data, architecture and settings, but not its weights. \code{state.rds} is written right after it, then every \code{every} epochs and at the end of the training; it holds only what changes during training: the weights of the last and of the best epoch, the state of the optimizer and the learning rate scheduler, the losses and metrics so far, the epoch, and the state of the random number generators of R and torch. A checkpoint therefore costs two copies of the weights plus the optimizer state (none for "sgd" without momentum, two more copies for "adam"), however large the data are, and the data are written once per training. Both files are written under a temporary name and then renamed, so a job killed while writing leaves the previous checkpoint intact. Both carry an identifier of the training that wrote them, and \code{\link{load_checkpoint}} refuses a pair from different trainings.
#'
#' Only the latest state is kept. A state with non-finite weights (a diverged training) is not written, so the last finite one is kept. If the training stops because the loss stays above the baseline (\code{burnin}), the weights at the cancellation are written.
#'
#' Bootstrapped models (\code{dnn(bootstrap = )}) write one subfolder per replicate, \code{replicate_1}, \code{replicate_2}, ..., each of which can be loaded as a single model of class \code{citodnn}; an interrupted bootstrap cannot be resumed as a whole, as the resampled rows of the replicates are not saved. With hyperparameter tuning only the final model is saved, not the cross-validation fits.
#'
#' Use one folder per model: a new training in the same folder replaces the checkpoint of the previous one.
#'
#' @param path folder for the checkpoint files, created if it does not exist
#' @param every write the training state every \code{every} epochs, counted over all trainings of the model (with \code{continue_training()}, its first epoch is epoch \code{nrow(losses) + 1}). The state is also written at the end of the training
#' @return object of class \code{cito_checkpoints} to give to \code{\link{dnn}}, \code{\link{cnn}} or \code{\link{mmn}}
#' @seealso \code{\link{load_checkpoint}}, \code{\link{continue_training}}
#' @example /inst/examples/config_checkpoints-example.R
#' @export
config_checkpoints = function(path, every = 1L) {
  checkmate::qassert(path, "S1")
  checkmate::qassert(every, "X1[1,)")
  structure(list(path = path, every = as.integer(every)), class = "cito_checkpoints")
}

#' Load a checkpoint
#'
#' Loads the model saved by \code{\link{config_checkpoints}} during training, as it was at the last written epoch.
#'
#' @details
#' The returned model can be used like a fitted model (\code{predict()}, \code{summary()}, ...) or trained further with \code{\link{continue_training}}. Conditional effects are not loaded; \code{summary()} computes them for the loaded weights.
#'
#' \code{continue_training()} on the stored data resumes the training where it stopped: the optimizer and learning rate scheduler continue from their saved state, early stopping and the best epoch carry on from the saved losses, and the training keeps writing checkpoints into the same folder. For the duration of that training it also sets the random number generators of R and torch to their state at the checkpoint, so that on the CPU the resumed training gives the same weights as a training that was not interrupted; afterwards the session's generators are put back to their state before the call. On a GPU, dropout and the masks of \code{masking} draw from the CUDA generator, which is not saved, so the resumed run is equivalent but not identical. To finish the original budget, pass the remaining epochs, \code{epochs - nrow(model$losses)}.
#'
#' The stored data are those of the training that wrote the checkpoint, also after \code{continue_training()} with new data.
#'
#' @param path the folder given to \code{\link{config_checkpoints}}, or for a bootstrapped model one of its \code{replicate_} subfolders
#' @param epoch "last" loads the weights of the last saved epoch, "best" those of the epoch with the lowest validation loss (or training loss without validation) so far
#' @return a model of class citodnn, citocnn or citommn
#' @seealso \code{\link{config_checkpoints}}, \code{\link{continue_training}}
#' @example /inst/examples/config_checkpoints-example.R
#' @export
load_checkpoint = function(path, epoch = c("last", "best")) {
  epoch = match.arg(epoch)
  files = file.path(path, c("model.rds", "state.rds"))
  if(!all(file.exists(files))) stop(sprintf("No checkpoint in '%s' (model.rds and state.rds are needed).", path), call. = FALSE)
  model = readRDS(files[1])
  state = readRDS(files[2])
  if(!identical(model$checkpoint_id, state$checkpoint_id)) stop(sprintf("model.rds and state.rds in '%s' were written by different trainings. Use one folder per model.", path), call. = FALSE)
  for(n in setdiff(names(state), "epoch")) model[n] = list(state[[n]])
  model$training_properties$epoch = state$epoch
  if(epoch == "best" && is.null(model$best_epoch_net_state_dict)) stop("The checkpoint has no best epoch yet.", call. = FALSE)
  model$use_model_epoch = epoch
  model$loaded_model_epoch = "none"
  # computed after the training that wrote model.rds, so they belong to earlier weights; summary() recomputes them
  model$conditional_effects = NULL
  check_model(model)
}
