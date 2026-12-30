build_model <- function(object) {
  if(inherits(object, "citodnn")) {
    net <- build_dnn(object$model_properties)
  } else if(inherits(object, "citodnn_properties")) {
    net <- build_dnn(object)
  } else if(inherits(object, "citocnn")) {
    net <- build_cnn(object$model_properties)
  } else if(inherits(object, "citocnn_properties")) {
    net <- build_cnn(object)
  } else if(inherits(object, "citommn")) {
    net <- build_mmn(object$model_properties)
  } else if(inherits(object, "citommn_properties")) {
    net <- build_mmn(object)
  } else {
    stop("Object not of class citodnn, citodnn_properties, citocnn, citocnn_properties, citommn or citommn_properties")
  }
  return(net)
}


# builds a cito-compatible net from a user-provided nn_module
# the adapter provides the classname, the has_embeddings field, and the (x, z, return_embeddings) signature
# that the training loop, the predict methods, mmn() and the xAI functions rely on
build_custom = function(model_properties, classname) {
  custom = model_properties$custom

  if(!is.null(custom$serialized)) {
    inner = torch::torch_load(custom$serialized) # user passed an instantiated module
  } else {
    # the generator has the same formals as the initialize method, if it accepts
    # input/output/embeddings, they are filled in automatically (unless provided in args),
    # so that custom modules don't have to hard code e.g. the number of predictors
    args = custom$args
    supported = names(formals(custom$module))
    output = model_properties$output
    if(is.null(output)) output = custom$output_dim # within mmn() there is no output, submodules are sized via output_dim
    if("input" %in% supported && is.null(args$input)) args$input = model_properties$input
    if("output" %in% supported && is.null(args$output)) args$output = output
    if("embeddings" %in% supported && is.null(args$embeddings)) args$embeddings = model_properties$embeddings$dims
    inner = do.call(custom$module, args)
  }

  has_embeddings = !is.null(model_properties$embeddings)
  pass_re = "return_embeddings" %in% names(formals(inner))

  self = NULL
  adapter = torch::nn_module(
    classname = classname,
    initialize = function() {
      self$custom = inner
      self$has_embeddings = has_embeddings
    },
    forward = function(x, z = NULL, return_embeddings = FALSE) {
      if(return_embeddings && !pass_re) stop("return_embeddings is not supported for this custom module. Add a return_embeddings argument to the forward method of your custom module.")
      args = list(x)
      if(has_embeddings) args = append(args, list(z))
      if(pass_re) args = append(args, list(return_embeddings = return_embeddings))
      return(do.call(self$custom, args))
    }
  )
  return(adapter())
}


build_dnn = function(model_properties) {
  m = model_properties$masking
  if(!is.null(m)) {
    model_properties$masking = NULL
    model_properties$input = m$n_x - length(m$pred) + 2L * (length(m$pred) + length(m$resp))
    return(MaskedDNN(build_dnn(model_properties), m))
  }
  if(!is.null(model_properties$custom)) return(build_custom(model_properties, classname = "DNN"))

  input = model_properties$input
  output = model_properties$output
  hidden = model_properties$hidden
  activation = model_properties$activation
  bias = model_properties$bias
  dropout = model_properties$dropout
  embeddings = model_properties$embeddings
  fe = model_properties$fe
  # the fixed-effect columns of X bypass the DNN and are added on the link scale
  if(!is.null(fe)) {
    dnn_cols = setdiff(seq_len(input), fe$cols)
    input = length(dnn_cols)
  }
  split_input = function(x) {
    index = function(cols) torch::torch_tensor(cols, dtype = torch::torch_long(), device = x$device)
    list(x$index_select(2L, index(dnn_cols)), x$index_select(2L, index(fe$cols)))
  }

  layers = list()
  if(is.null(hidden)) {
    if(is.null(embeddings)) layers[[1]] = torch::nn_linear(input, out_features = output, bias = bias)
    else layers[[1]] = torch::nn_linear(input+sum(sapply(embeddings$args, function(a) a$dim)), out_features = output, bias = bias)
  } else {
    if(length(hidden) != length(activation)) activation = rep(activation, length(hidden))
    if(length(hidden)+1 != length(bias)) bias = rep(bias, (length(hidden)+1))
    if(length(hidden) != length(dropout)) dropout = rep(dropout,length(hidden))

    counter = 1
    for(i in 1:length(hidden)) {
      if(counter == 1) {
        if(is.null(embeddings)) layers[[1]] = torch::nn_linear(input, out_features = hidden[1], bias = bias[1])
        else layers[[1]] = torch::nn_linear(input+sum(sapply(embeddings$args, function(a) a$dim)), out_features = hidden[1], bias = bias[1])
      } else {
        layers[[counter]] = torch::nn_linear(hidden[i-1], out_features = hidden[i], bias = bias[i])
      }
      counter = counter + 1
      #layers[[counter]] = torch::nn_batch_norm1d(num_features = hidden[[i]])
      #counter = counter + 1
      layers[[counter]]<- get_activation_layer(activation[i])

      counter = counter+1
      if(dropout[i]>0) {
        layers[[counter]] = torch::nn_dropout(dropout[i])
        counter = counter+1
      }
    }

    if(!is.null(output)) layers[[length(layers)+1]] = torch::nn_linear(hidden[i], out_features = output, bias = bias[i+1])
  }
  self = NULL
  if(!is.null(embeddings)) {
    net_embed <- torch::nn_module(
      classname = "DNN",
      initialize = function() {
        for(i in 1:length(embeddings$dims)) {
          self[[paste0("e_", i)]] = torch::nn_embedding(embeddings$dims[i], embeddings$args[[i]]$dim  )
        }
        for(i in 1:length(layers)) {
          self[[paste0("l_",i)]] = layers[[i]]
        }
        self$has_embeddings = TRUE
        if(!is.null(fe)) self$fe = torch::nn_linear(length(fe$cols), output, bias = FALSE)
      },
      forward = function(input_hidden, input_embeddings, return_embeddings = FALSE) {
        if(!is.null(fe)) {
          parts = split_input(input_hidden)
          input_hidden = parts[[1]]
        }
        n_em = length(embeddings$dims)
        embeds =
          lapply(1:n_em, function(j) {
          return( torch::torch_squeeze( self[[paste0("e_", j)]](input_embeddings[,j,drop=FALSE]) ,2))
        })

        x = torch::torch_cat(c(embeds, input_hidden ), 2L)
        for(i in 1:length(layers)) {
          x = self[[paste0("l_",i)]](x)
          if(return_embeddings) {
            if(i == (length(layers)-1)) {
              return(x)
            }
          }
        }
        if(!is.null(fe)) x = x + self$fe(parts[[2]])
        return(x)
      }
    )
    net = net_embed()

    # set weights if provided by function
    for(i in 1:length(embeddings$dims)) {
      if(!is.null(embeddings$args[[i]]$weights)) net[[paste0("e_", i)]]$weight$set_data( torch::torch_tensor(embeddings$args[[i]]$weights,
                                                                                                             dtype = net[[paste0("e_", i)]]$weight$dtype))
    }

    # turn-off gradient if desired
    # set weights if provided by function
    for(i in 1:length(embeddings$dims)) {
      if(!(embeddings$args[[i]]$train)) net[[paste0("e_", i)]]$weight$requires_grad = FALSE
    }

  } else {
    create_dnn <- torch::nn_module(
      classname = "DNN",
      initialize = function() {
        for(i in 1:length(layers)) {
          self[[paste0("l_",i)]] = layers[[i]]
        }
        self$has_embeddings = FALSE
        if(!is.null(fe)) self$fe = torch::nn_linear(length(fe$cols), output, bias = FALSE)
      },
      forward = function(x, return_embeddings = FALSE) {
        if(!is.null(fe)) {
          parts = split_input(x)
          x = parts[[1]]
        }
        for(i in 1:length(layers)) {
          x = self[[paste0("l_",i)]](x)
          if(return_embeddings) {
            if(i == (length(layers)-1)) {
              return(x)
            }
          }
        }
        if(!is.null(fe)) x = x + self$fe(parts[[2]])
        return(x)
      }
    )
    net <- create_dnn()
  }
  return(net)
}


build_cnn <- function(model_properties) {
  m <- model_properties$masking
  if(!is.null(m)) {
    model_properties$masking <- NULL
    return(MaskedCNN(model_properties, m))
  }
  if(!is.null(model_properties$custom)) return(build_custom(model_properties, classname = "CNN"))

  input_shape = model_properties$input
  output_shape = model_properties$output
  architecture = model_properties$architecture

  input_dim <- length(input_shape) - 1
  net_layers = list()
  counter <- 1
  flattened <- FALSE
  transfer <- FALSE
  flattened_counter = 0L
  for(layer in architecture) {
    if(inherits(layer, "transfer")) {
      if(input_dim != 2) stop("The pretrained models only work for 2D convolutions.")

      if(input_shape[1] != 3) layer$rgb <- FALSE

      transfer_model <- get_pretrained_model(layer$name, layer$pretrained, layer$rgb)

      if(!layer$rgb) replace_first_conv_layer(transfer_model, input_shape[1])

      if(layer$freeze) transfer_model <- freeze_weights(transfer_model)

      transfer <- TRUE
      input_shape <- get_transfer_output_shape(layer$name)
    } else if(inherits(layer, "conv")) {
      net_layers[[counter]] <- switch(input_dim,
                                      torch::nn_conv1d(input_shape[1], layer[["n_kernels"]], layer[["kernel_size"]], padding = layer[["padding"]], stride = layer[["stride"]], dilation = layer[["dilation"]], bias = layer[["bias"]]),
                                      torch::nn_conv2d(input_shape[1], layer[["n_kernels"]], layer[["kernel_size"]], padding = layer[["padding"]], stride = layer[["stride"]], dilation = layer[["dilation"]], bias = layer[["bias"]]),
                                      torch::nn_conv3d(input_shape[1], layer[["n_kernels"]], layer[["kernel_size"]], padding = layer[["padding"]], stride = layer[["stride"]], dilation = layer[["dilation"]], bias = layer[["bias"]]))
      counter <- counter+1

      input_shape <- get_output_shape(input_shape = input_shape,
                                      n_kernels = layer[["n_kernels"]],
                                      kernel_size = layer[["kernel_size"]],
                                      stride = layer[["stride"]],
                                      padding = layer[["padding"]],
                                      dilation = layer[["dilation"]])

      if(layer[["normalization"]]) {
        net_layers[[counter]] <- switch(input_dim,
                                        torch::nn_batch_norm1d(input_shape[1]),
                                        torch::nn_batch_norm2d(input_shape[1]),
                                        torch::nn_batch_norm3d(input_shape[1]))
        counter <- counter+1
      }

      net_layers[[counter]] <- get_activation_layer(layer[["activation"]])
      counter <- counter+1

      if(layer[["dropout"]] > 0) {
        net_layers[[counter]] <- switch(input_dim,
                                        torch::nn_dropout(layer[["dropout"]]),
                                        torch::nn_dropout2d(layer[["dropout"]]),
                                        torch::nn_dropout3d(layer[["dropout"]]))
        counter <- counter+1
      }

    } else if(inherits(layer, "maxPool")) {
      net_layers[[counter]] <- switch(input_dim,
                                      torch::nn_max_pool1d(layer[["kernel_size"]], padding = layer[["padding"]], stride = layer[["stride"]], dilation = layer[["dilation"]]),
                                      torch::nn_max_pool2d(layer[["kernel_size"]], padding = layer[["padding"]], stride = layer[["stride"]], dilation = layer[["dilation"]]),
                                      torch::nn_max_pool3d(layer[["kernel_size"]], padding = layer[["padding"]], stride = layer[["stride"]], dilation = layer[["dilation"]]))
      counter <- counter+1

      input_shape <- get_output_shape(input_shape = input_shape,
                                      n_kernels = input_shape[1],
                                      kernel_size = layer[["kernel_size"]],
                                      stride = layer[["stride"]],
                                      padding = layer[["padding"]],
                                      dilation = layer[["dilation"]])

    } else if(inherits(layer, "avgPool")) {
      net_layers[[counter]] <- switch(input_dim,
                                      torch::nn_avg_pool1d(layer[["kernel_size"]], padding = layer[["padding"]], stride = layer[["stride"]]),
                                      torch::nn_avg_pool2d(layer[["kernel_size"]], padding = layer[["padding"]], stride = layer[["stride"]]),
                                      torch::nn_avg_pool3d(layer[["kernel_size"]], padding = layer[["padding"]], stride = layer[["stride"]]))
      counter <- counter+1

      input_shape <- get_output_shape(input_shape = input_shape,
                                      n_kernels = input_shape[1],
                                      kernel_size = layer[["kernel_size"]],
                                      stride = layer[["stride"]],
                                      padding = layer[["padding"]],
                                      dilation = rep(1, input_dim))

    } else if(inherits(layer, "linear")) {
      if(!flattened) {
        net_layers[[counter]] <- torch::nn_flatten()
        flattened_counter = counter
        counter <- counter+1
        input_shape <- prod(input_shape)
        flattened <- T
      }

      net_layers[[counter]] <- torch::nn_linear(in_features = input_shape, out_features = layer[["n_neurons"]], bias = layer[["bias"]])
      input_shape <- layer[["n_neurons"]]
      counter <- counter+1

      if(layer[["normalization"]]) {
        net_layers[[counter]] <- torch::nn_batch_norm1d(layer[["n_neurons"]])

        counter <- counter+1
      }

      net_layers[[counter]] <- get_activation_layer(layer[["activation"]])
      counter <- counter+1

      if(layer[["dropout"]] > 0) {
        net_layers[[counter]] <- torch::nn_dropout(layer[["dropout"]])
        counter <- counter+1
      }
    }
  }

  if(!flattened) {
    net_layers[[counter]] <- torch::nn_flatten()
    flattened_counter = counter
    counter <- counter+1
    input_shape <- prod(input_shape)
  }

  if(!is.null(output_shape)) net_layers[[counter]] <- torch::nn_linear(in_features = input_shape, out_features = output_shape)

  self = NULL
  create_cnn <- torch::nn_module(
    classname = "CNN",
    initialize = function() {
      for(i in 1:length(net_layers)) {
        self[[paste0("l_",i)]] = net_layers[[i]]
      }
      self$flattened_counter = flattened_counter
    },
    forward = function(x, return_embeddings = FALSE) {
      for(i in 1:length(net_layers)) {
        x = self[[paste0("l_",i)]](x)
        if(return_embeddings) {
          if(i == self$flattened_counter) return(x)
        }
      }
      return(x)
    }
  )
  net <- create_cnn()

  if(transfer) {
    net <- replace_classifier(transfer_model, net)
  }

  return(net)
}

build_mmn <- function(model_properties) {
  self = NULL
  create_mmn <- torch::nn_module(
    classname = "MMN",
    initialize = function(subModules, fusion, masking) {
      self$subModules <- torch::nn_module_list(subModules)
      self$fusion <- fusion
      self$masked <- if(is.null(masking)) rep(FALSE, length(subModules)) else masking$masked
      self$pred_cols <- if(is.null(masking$pred_cols)) vector("list", length(subModules)) else masking$pred_cols
      self$n_resp <- length(masking$resp)
      if(self$n_resp > 0) {
        map <- rep(1L, masking$n_y)
        map[masking$resp] <- 1L + seq_len(self$n_resp)
        self$resp_map <- map
      }
      self$any_mask <- any(self$masked) || any(lengths(self$pred_cols) > 0) || self$n_resp > 0
    },
    # one rate p ~ U(0,1) per row: in training a masked modality, a masked predictor cell and a response given
    # as input are each hidden with probability p. A hidden or NaN unit enters as 0 plus an unknown indicator;
    # a modality is unknown when a column that is not a masked predictor is NaN.
    forward = function(input, return_embeddings = FALSE, scored = FALSE) {
      i <- 1
      fusion_input <- list()
      B <- input[[1]]$size(1)
      dev <- input[[1]]$device
      p <- if(self$training && self$any_mask) torch::torch_rand(c(B, 1L), device = dev) else NULL
      hide <- function(v) {
        unknown <- torch::torch_isnan(v)
        if(!is.null(p)) unknown <- unknown$logical_or(torch::torch_rand(v$shape, device = dev) < p)
        list(v = v$nan_to_num(0)$masked_fill(unknown, 0), unknown = unknown)
      }
      for(j in 1:length(self$subModules)) {
        x <- input[[i]]
        cols <- self$pred_cols[[j]]
        if(isTRUE(self$masked[j])) {
          if(x$is_floating_point()) {
            other <- setdiff(seq_len(x$size(2)), cols)
            base <- if(length(cols) > 0 && length(other) > 0) x$index_select(2L, torch::torch_tensor(other, dtype = torch::torch_long(), device = dev)) else x
            unknown <- torch::torch_isnan(base)$view(c(B, -1L))
            unknown <- if(length(cols) > 0 && length(other) == 0) unknown$all(2L) else unknown$any(2L)
          } else {
            unknown <- torch::torch_zeros(B, dtype = torch::torch_bool(), device = dev)
          }
          if(!is.null(p)) unknown <- unknown$logical_or((torch::torch_rand(c(B, 1L), device = dev) < p)$view(B))
        }
        if(length(cols) > 0) {
          idx <- torch::torch_tensor(cols, dtype = torch::torch_long(), device = dev)
          h <- hide(x$index_select(2L, idx))
          x <- torch::torch_cat(list(x$index_copy(2L, idx, h$v), h$unknown$to(dtype = x$dtype)), 2L)
        }
        if(isTRUE(self$masked[j]) && x$is_floating_point()) x <- x$nan_to_num(0)
        if(inherits(self$subModules[[j]], "DNN") && self$subModules[[j]]$has_embeddings) {
          out <- self$subModules[[j]](x, input[[i+1]])
          i <- i + 2
        } else {
          out <- self$subModules[[j]](x)
          i <- i + 1
        }
        if(isTRUE(self$masked[j])) {
          out <- out$masked_fill(unknown$unsqueeze(2L), 0)
          out <- list(out, unknown$unsqueeze(2L)$to(dtype = out$dtype))
        } else {
          out <- list(out)
        }
        fusion_input <- append(fusion_input, out)
      }
      r <- NULL
      if(self$n_resp > 0) {
        r <- hide(input[[i]])
        fusion_input <- append(fusion_input, list(r$v, r$unknown$to(dtype = r$v$dtype)))
      }
      out <- self$fusion(torch::torch_cat(fusion_input, dim = 2L), return_embeddings = return_embeddings)
      if(!scored || is.null(r)) return(out)
      s <- torch::torch_cat(list(torch::torch_ones(c(B, 1L), dtype = torch::torch_bool(), device = dev), r$unknown), 2L)
      list(pred = out, hidden = s$index_select(2L, torch::torch_tensor(self$resp_map, dtype = torch::torch_long(), device = dev)))
    }
  )

  subModules <- lapply(model_properties$subModules, build_model)

  fusion_input <- 0
  for(i in 1:length(subModules)) {
    if(!is.null(model_properties$subModules[[i]]$custom)) {
      # output_dim is enforced by check_custom(in_mmn = TRUE), no dummy forward necessary
      # (a dummy forward could fail for custom modules that expect non-float inputs)
      fusion_input <- fusion_input + model_properties$subModules[[i]]$custom$output_dim
    } else if(inherits(subModules[[i]], "DNN") && subModules[[i]]$has_embeddings) {
      tempX <- torch::torch_rand(c(2, model_properties$subModules[[i]]$input))
      tempZ <- lapply(model_properties$subModules[[i]]$embeddings$dims, function(x) {
        return(torch::torch_randint(1,x+1,c(2,1), dtype = torch::torch_long()))
      })
      tempZ <- torch::torch_cat(tempZ,2)
      fusion_input <- fusion_input + dim(subModules[[i]](tempX, tempZ))[2]
    } else {
      temp <- torch::torch_rand(c(2, model_properties$subModules[[i]]$input))
      fusion_input <- fusion_input + dim(subModules[[i]](temp))[2]
    }
  }

  m <- model_properties$masking
  model_properties$fusion$input <- fusion_input + sum(m$masked) + 2L * length(m$resp)

  fusion <- build_dnn(model_properties$fusion)

  net <- create_mmn(subModules, fusion, m)

  return(net)
}



