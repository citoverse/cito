get_data_loader = function(...,
                           batch_size=25L,
                           shuffle=TRUE,
                           from_folder = FALSE,
                           data_augmentation = NULL,
                           transformations = NULL,
                           num_workers = 0L,
                           num_threads = 4L) {

  # a raster reader is an external pointer that a worker process cannot use; the reader thread prefetches instead
  if(any(vapply(list(...), inherits, logical(1), "citoraster"))) num_workers = 0L
  if(from_folder | !is.null(data_augmentation)) {
    ds = cito_dataset(..., data_augmentation = data_augmentation, worker_safe = num_workers > 0L,
                      num_threads = num_threads)
  } else {
    # a tensor_dataset holds tensors, which cannot be shipped to a worker process
    num_workers = 0L
    ds <- torch::tensor_dataset(...)
  }

  if(any(vapply(list(...), inherits, logical(1), "citoraster"))) {
    dl <- torch::dataloader(ds, batch_size = batch_size, sampler = order_sampler(ds, shuffle), pin_memory = TRUE,
                            num_workers = num_workers)
  } else {
    dl <- torch::dataloader(ds, batch_size = batch_size, shuffle = shuffle, pin_memory = TRUE,
                            num_workers = num_workers)
  }

  return(dl)
}

# Assemble train (and optional validation) data loaders using cito's batch layout:
#   inputs..., [weights], target
# `inputs` is a list of model inputs: list(X) for a plain DNN/CNN, list(X, Z) when
# embeddings are used, or several inputs for a multi-modal network (mmn). An optional
# `weights` tensor is placed directly before the target, so that train_model() can
# recover it as the second-to-last batch element. `valid` is a vector of validation
# row indices, or NULL for no validation split. Data augmentation (if any) is applied
# only to the training loader, never to the validation loader.
build_loaders <- function(inputs, target, weights = NULL, valid = NULL,
                          batch_size, shuffle, from_folder = FALSE,
                          data_augmentation = NULL, num_workers = 0L, num_threads = 4L) {

  assemble <- function(idx, augment) {
    pick <- function(x) if(is.null(idx)) x else x[idx, drop = FALSE]
    parts <- lapply(inputs, pick)
    if(!is.null(weights)) parts <- c(parts, list(pick(weights)))
    parts <- c(parts, list(pick(target)))
    do.call(get_data_loader,
            c(parts, list(batch_size = batch_size, shuffle = shuffle,
                          from_folder = from_folder, data_augmentation = augment,
                          num_workers = num_workers, num_threads = num_threads)))
  }

  if(is.null(valid)) {
    return(list(train_dl = assemble(NULL, data_augmentation), valid_dl = NULL))
  }

  n_samples <- dim(target)[1]
  train <- c(1:n_samples)[-valid]
  list(train_dl = assemble(train, data_augmentation),
       valid_dl = assemble(valid, NULL))
}

# The compiled decoder dispatches on magic bytes, so the R readers must too: deciding by
# extension made an extensionless PNG readable on one path and not the other, which put the
# readability of a file at the mercy of which system library happened to be installed.
sniff_format = function(path) {
  b = readBin(path, "raw", 4L)
  if(length(b) < 4L) return("unknown")
  if(identical(b[1:3], as.raw(c(0xFF, 0xD8, 0xFF)))) return("jpeg")
  if(identical(b[1:4], as.raw(c(0x89, 0x50, 0x4E, 0x47)))) return("png")
  if(identical(b[1:2], as.raw(c(0x49, 0x49))) && b[4] == as.raw(0x00) &&
     (b[3] == as.raw(42L) || b[3] == as.raw(43L))) return("tiff")
  if(identical(b[1:2], as.raw(c(0x4D, 0x4D))) && b[3] == as.raw(0x00) &&
     (b[4] == as.raw(42L) || b[4] == as.raw(43L))) return("tiff")
  "unknown"
}

# GeoTIFF tags make libtiff warn four times per file; those are not defects and would otherwise
# drown a run over a few thousand tiles. Every other warning is left alone.
quiet_tiff = function(expr) {
  withCallingHandlers(expr, warning = function(w) {
    if(grepl("Unknown field with tag", conditionMessage(w), fixed = TRUE)) invokeRestart("muffleWarning")
  })
}

cito_dataset = torch::dataset(
  initialize = function(..., data_augmentation, worker_safe = FALSE, num_threads = 4L) {
    inputs = list(...)
    # a torch tensor is an external pointer and cannot be serialized into a callr worker,
    # so for num_workers > 0 the tensors are kept as R arrays and rebuilt per batch
    if(worker_safe) inputs = lapply(inputs, function(x) if(inherits(x, "torch_tensor")) as.array(x$cpu()) else x)
    self$inputs = inputs
    self$decoder = cito_decoder_available()
    self$num_threads = num_threads
    self$data_augmentation = data_augmentation
    self$readers = lapply(inputs, function(x) if(inherits(x, "citoraster")) new.env())
    self$order = NULL
  },
  .getbatch = function(index) {

    batch = lapply(seq_along(self$inputs), function(k) {
      x = self$inputs[[k]]
      if(inherits(x, "citoraster")) {
        return(self$read_raster(x, self$readers[[k]], index))
      } else if(inherits(x, "torch_tensor")) {
        return(x[index, drop=FALSE])
      } else if(!is.character(x)) {
        return(torch::torch_tensor(abind::asub(x, index, dims = 1, drop = FALSE)))
      } else {
        batch <- self$decode_batch(x[index])
        if(!is.null(batch)) return(batch)
        X <- lapply(x[index], function(path) {
          fmt <- sniff_format(path)
          if(fmt == "tiff") self$load_tiff(path)
          else if(fmt == "unknown") stop(paste0("File format not supported: ", path))
          else self$load_image(path, fmt)
        })
        return(torch::torch_stack(X))
      }
    })

    if(!is.null(self$data_augmentation)) {
      # one seed per sample, shared by all its images, so co-registered inputs get the same flips and rotations
      sync = !isFALSE(attr(self$data_augmentation, "sync"))
      seeds = sample.int(.Machine$integer.max, length(index))
      batch <- lapply(batch, function(x) {
        if(x$ndim < 3) return(x)
        x <- torch::torch_cat(lapply(1:(dim(x)[1]), function(i) {
          augment = function() {
            sample <- x[i, drop=FALSE]
            for(fn in self$data_augmentation) {
              sample <- fn(sample)
            }
            sample
          }
          if(sync) with_seed(seeds[i], augment()) else augment()
        }))
        return(x)
      })
    }

    return(batch)
  },
  .length = function() {
    x = self$inputs[[1]]
    if(is.character(x) || inherits(x, "citoraster")) return(length(x))
    return(dim(x)[1])
  },
  # The batch after `index` is queued before this one is collected, so it is read while this one
  # trains. A request that is not the queued batch (e.g. a single probe) is read directly.
  read_raster = function(x, st, index) {
    if(is.null(st$reader)) {
      st$reader = raster_reader(x, self$num_threads)
      # a batch prefetched for a loader that is dropped mid-epoch is collected when the loader goes
      reg.finalizer(st, function(e) if(!is.null(e$pending)) try(cito_raster_fetch(e$reader, e$pending$id), silent = TRUE))
    }
    submit = function(i) {
      o = raster_offsets(x, i)
      cito_raster_submit(st$reader, o$x0, o$y0, x$size[1], x$size[2])
    }
    if(!is.null(st$pending) && identical(st$pending$index, index)) {
      id = st$pending$id
    } else {
      if(!is.null(st$pending)) try(cito_raster_fetch(st$reader, st$pending$id), silent = TRUE)
      id = submit(index)
    }
    st$pending = NULL
    order = if(is.null(self$order)) seq_len(length(x)) else self$order
    p = match(index[length(index)], order)
    if(!is.na(p) && p < length(order)) {
      nxt = order[(p + 1L):min(length(order), p + length(index))]
      st$pending = list(index = nxt, id = submit(nxt))
    }
    buf = cito_raster_fetch(st$reader, id)
    preprocess_windows(x, torch::torch_tensor_from_buffer(buf, shape = c(length(index), x$info$bands, x$size[2], x$size[1]), dtype = "float")$clone())
  },
  # whole batch through the compiled decoder; NULL means "not applicable, use the R readers"
  decode_batch = function(paths) {
    if(!any(self$decoder)) return(NULL)
    res <- cito_decode_batch(paths, self$num_threads)
    # NULL means "the compiled path cannot read this batch", and the R readers take over.
    # A genuine read failure is reported here rather than being rediscovered by the R reader.
    if(!isTRUE(res$ok)) {
      if(isTRUE(res$fallback)) return(NULL)
      bad <- which(nzchar(res$errors))
      if(length(bad)) stop(paste0("cannot read ", paths[bad[1]], ": ", res$errors[bad[1]]))
      return(NULL)
    }
    bad <- which(nzchar(res$errors))
    if(length(bad)) stop(paste0("cannot read ", paths[bad[1]], ": ", res$errors[bad[1]]))
    dtype <- if(res$sformat == 2L) "float" else if(res$bits == 8L) "uint8" else "int16"
    # torch_tensor_from_buffer() borrows the raw vector. $to(dtype) copies only when the dtype
    # actually changes, so for a float32 file it is a no-op and the tensor would keep pointing
    # at memory R is free to collect. clone() is the only guarantee.
    t <- torch::torch_tensor_from_buffer(res$data, shape = res$dim, dtype = dtype)$clone()
    t <- t$to(dtype = torch::torch_float32())
    # torch has no uint16, so unsigned 16-bit arrives signed and the top half wraps negative
    if(res$sformat == 0L && res$bits == 16L) t <- torch::torch_where(t < 0, t + 65536, t)
    t <- t$permute(c(1, 4, 2, 3))
    # only unsigned integer samples carry an implied [0, 1] scale; float embeddings and signed
    # rasters such as elevation are physical quantities and must pass through untouched
    if(res$sformat == 0L) t <- t/(2^res$bits - 1)
    return(t)
  },
  # the reference decode. A third path through magick was tried and removed: it quantised
  # 16-bit PNG to 8 and disagreed with base_loader on grey+alpha, so which libraries happened
  # to be installed decided how many input channels a model was fitted with
  load_image = function(path, fmt) {
    # base_loader() would be the obvious call, but it dispatches on the file extension and so
    # cannot read a file the compiled path can. Reading by sniffed format keeps the two in step;
    # the 2-D expansion is what base_loader does to a greyscale image.
    img <- if(fmt == "png") png::readPNG(path) else jpeg::readJPEG(path)
    if(length(dim(img)) == 2L) img <- array(rep(img, 3L), dim = c(dim(img), 3L))
    return(torch::torch_tensor(img, torch::torch_float32())$permute(c(3, 1, 2)))
  },
  load_tiff = function(path) {
    if(!requireNamespace("tiff", quietly = TRUE)) stop("Package \"tiff\" must be installed to read .tiff files.", call. = FALSE)
    info <- quiet_tiff(tiff::readTIFF(path, info = TRUE, payload = FALSE))
    # readTIFF returns wrong pixels for separate planes without erroring (AUDIT.md A10), so this
    # refuses instead of training on them; the compiled decoder reads that layout correctly
    # readTIFF decodes subsampled YCbCr past the end of its scanline buffer: repeated reads of
    # the same file return different values, sometimes +/-Inf. Refuse rather than hand that on.
    if(isTRUE(grepl("ycbcr", paste(info$color.space, collapse = ""), ignore.case = TRUE)))
      stop(paste0(path, " is YCbCr-encoded, which tiff::readTIFF() decodes incorrectly. Install ",
                  "the libtiff development headers and reinstall cito, or rewrite the file as RGB."),
           call. = FALSE)
    if(isTRUE(info$sample.format[1] == "int"))
      stop(paste0(path, " stores signed samples, which tiff::readTIFF() rescales as if they were ",
                  "unsigned. Install the libtiff development headers and reinstall cito to read ",
                  "it with the compiled decoder."), call. = FALSE)
    if(isTRUE(info$planar.config[1] == "separate"))
      stop(paste0(path, " stores its bands as separate planes (PLANARCONFIG_SEPARATE), which the ",
                  "fallback TIFF reader decodes incorrectly. Install the libtiff development ",
                  "headers and reinstall cito to use the compiled decoder, or rewrite the file ",
                  "with pixel interleave."), call. = FALSE)
    # A modern GeoTIFF carries more than the image: overviews at reduced resolution and, in
    # essentially every COG, a 1-bit internal mask. readTIFF(all = TRUE) returns them all and
    # then fails on the mask, so cito could read neither. Genuine pages share the first
    # directory's geometry and bit depth; overviews differ in size, masks in depth.
    dirs <- quiet_tiff(tiff::readTIFF(path, info = TRUE, payload = FALSE, all = TRUE))
    keep <- which(dirs$width == dirs$width[1] & dirs$length == dirs$length[1] &
                  dirs$bits.per.sample == dirs$bits.per.sample[1])
    img_list <- quiet_tiff(tiff::readTIFF(path, all = keep))
    if(!is.list(img_list)) img_list <- list(img_list)
    img_list <- lapply(img_list, function(img) {
      img <- torch::torch_tensor(img, dtype = torch::torch_float32())
      if(img$ndim == 2) img <- img$unsqueeze(3)
      img <- img$permute(c(3, 1, 2))
    })

    if(length(img_list) == 1) img <- img_list[[1]]
    else img <- torch::torch_stack(img_list, 4) #3D object

    return(img)
  }
)

# evaluates expr with R's random number generator set to seed, and restores the generator afterwards
with_seed = function(seed, expr) {
  old = if(exists(".Random.seed", envir = globalenv(), inherits = FALSE)) get(".Random.seed", envir = globalenv()) else NULL
  on.exit(if(is.null(old)) rm(".Random.seed", envir = globalenv()) else assign(".Random.seed", old, envir = globalenv()))
  set.seed(seed)
  expr
}

check_data_augmentation <- function(data_augmentation) {
  for(i in 1:length(data_augmentation)) {
    if(is.character(data_augmentation[[i]])) {
      data_augmentation[[i]] <- switch(data_augmentation[[i]],
                                       "rotate90" = augment_rotate90,
                                       "flip" = augment_flip,
                                       "noise" = augment_noise,
                                       stop(paste0("Data augmentation function '", data_augmentation[[i]], "' not found.")))
    } else if(is.function(data_augmentation[[i]])) {
      args <- formals(data_augmentation[[i]])
      if(length(args) == 0) stop("Data augmentation function must have at least one argument.")
      has_default <- sapply(args, function(x) !is.symbol(x) || deparse(x) != "")
      required_args <- which(!has_default)
      if (length(required_args) > 1) stop("Data augmentation function must have at most one argument without a default.")
      if (length(required_args) == 1 && required_args != 1) stop("The one argument without a default must be the first argument.")
    } else {
      stop("Elements of data_augmentation must be either a function or astring corresponding to one of cito's inbuilt data augmentation functions ('rotate90', 'flip' or 'noise').")
    }
  }
  return(data_augmentation)
}

# --- Shared target (Y) validation helpers for get_loss() --------------------
# Each loss family accepts the target data in a specific format. These helpers
# hold the corresponding checkmate assertion so that it is defined once and
# reused in both a loss module's initialize() and its format_Y() method.
assert_Y_numeric <- function(Y) {
  checkmate::assert(checkmate::checkNumeric(Y, any.missing = TRUE, all.missing = FALSE),
                    checkmate::checkMatrix(Y, mode = "numeric", any.missing = TRUE, all.missing = FALSE),
                    checkmate::checkDataFrame(Y, types = "numeric", any.missing = TRUE, all.missing = FALSE))
}

assert_Y_classification <- function(Y) {
  checkmate::assert(checkmate::checkCharacter(Y, any.missing = TRUE, all.missing = FALSE),
                    checkmate::checkFactor(Y, any.missing = TRUE, all.missing = FALSE),
                    checkmate::checkMatrix(Y, mode = "character", any.missing = TRUE, all.missing = FALSE, ncols = 1),
                    checkmate::checkDataFrame(Y, types = "character", any.missing = TRUE, all.missing = FALSE, ncols = 1))
}

assert_Y_binomial <- function(Y) {
  # a 0/1 vector is one trial per observation, as in cito <= 1.1; biomod2 relies on it
  checkmate::assert(checkmate::checkIntegerish(Y, lower = 0, upper = 1, any.missing = TRUE, all.missing = FALSE),
                    checkmate::checkCharacter(Y, any.missing = TRUE, all.missing = FALSE),
                    checkmate::checkFactor(Y, any.missing = TRUE, all.missing = FALSE),
                    checkmate::checkMatrix(Y, mode = "character", any.missing = TRUE, all.missing = FALSE, ncols = 1),
                    checkmate::checkDataFrame(Y, types = "character", any.missing = TRUE, all.missing = FALSE, ncols = 1),
                    checkmate::checkMatrix(Y, mode = "integerish", any.missing = TRUE, all.missing = FALSE, min.cols = 2),
                    checkmate::checkDataFrame(Y, types = "integerish", any.missing = TRUE, all.missing = FALSE, min.cols = 2))
  if(NCOL(Y) > 1 && NCOL(Y) %% 2 != 0) stop("A binomial response is a matrix of successes and failures: the successes of all responses, then their failures in the same order, i.e. an even number of columns, not ", NCOL(Y), ".", call. = FALSE)
}

assert_Y_bernoulli <- function(Y) {
  checkmate::assert(checkmate::checkIntegerish(Y, any.missing = TRUE, all.missing = FALSE, lower = 0, upper = 1),
                    checkmate::checkMatrix(Y, mode = "integerish", any.missing = TRUE, all.missing = FALSE),
                    checkmate::checkDataFrame(Y, types = "integerish", any.missing = TRUE, all.missing = FALSE))
}

# multinomial / clogit: factor or character (1 column), or integerish (>= 2 columns)
assert_Y_counts <- function(Y) {
  checkmate::assert(checkmate::checkCharacter(Y, any.missing = TRUE, all.missing = FALSE),
                    checkmate::checkFactor(Y, any.missing = TRUE, all.missing = FALSE),
                    checkmate::checkMatrix(Y, mode = "character", any.missing = TRUE, all.missing = FALSE, ncols = 1),
                    checkmate::checkDataFrame(Y, types = "character", any.missing = TRUE, all.missing = FALSE, ncols = 1),
                    checkmate::checkMatrix(Y, mode = "integerish", any.missing = TRUE, all.missing = FALSE, min.cols = 2),
                    checkmate::checkDataFrame(Y, types = "integerish", any.missing = TRUE, all.missing = FALSE, min.cols = 2))
}

assert_Y_mvp <- function(Y) {
  checkmate::assert(checkmate::checkMatrix(Y, mode = "integerish", any.missing = TRUE, all.missing = FALSE, min.cols = 2),
                    checkmate::checkDataFrame(Y, types = "integerish", any.missing = TRUE, all.missing = FALSE, min.cols = 2))
}

# Dimension check shared by the regression-style format_Y() methods.
assert_Y_dim <- function(y_dim, ncol_Y) {
  if(y_dim != ncol_Y) {
    if(y_dim == 1) stop("Wrong dimension of provided target data. Model expects target data to be provided as a numerical vector or numerical matrix/data.frame with 1 column.")
    else stop(paste0("Wrong dimension of provided target data. Model expects target data to be provided as a numerical matrix/data.frame with ", y_dim, " columns."))
  }
}

# Rows used for the conditional effects that dnn()/cnn()/mmn() calculate after training.
# The stored array grows with n*p^2, so on wide or long data it dominates the fitted object
# and the runtime. The effects are only ever consumed as averages (feature importance, ALE),
# and a few thousand observations reproduce the full-data values to within a percent, so the
# rows are capped. Returns the fraction to pass to `subsample`, FALSE for all rows, or NA
# when the effects are too expensive to be worth calculating at all.
ce_subsample = function(ce, n, p, n_out, budget = 512*1024^2, max_rows = 5000, min_rows = 100) {
  rows = if(is.numeric(ce)) min(ce, n) else min(max_rows, n, floor(budget/(2*n_out*p^2*8)))
  if(rows < min_rows) return(if(n < min_rows) FALSE else NA)
  if(rows >= n) return(FALSE)
  rows/n
}

# the built-in likelihoods do not take a weights argument, without this check the model
# fails in the middle of the first epoch with "unused argument (weights = weights)"
assert_weights_supported = function(loss, weights) {
  if(is.null(weights)) return(invisible(NULL))
  if(is.function(loss) && "weights" %in% names(formals(custom_forward(loss)))) return(invisible(NULL))
  stop("'weights' are only supported for custom loss functions with a 'weights' argument, see the argument 'weights' in ?dnn.")
}

get_loss <- function(loss, Y, custom_parameters, baseloss = NULL, weights = NULL) {
  # The loss module's methods close over this frame, so an argument promise that is never forced
  # keeps the caller's frame alive -- and that frame holds X. A fitted model then serialises the
  # whole training set: 3.3 MB of X turned into a 4.8 MB saved object before this line existed.
  force(loss)
  force(Y)
  force(custom_parameters)
  force(baseloss)
  force(weights)
  self <- NULL
  out <- list()
  if(is.character(loss)) loss <- tolower(loss)
  if(is.character(loss) && loss == "softmax") {
    warning("loss = 'softmax' is deprecated and will be removed in a future version of 'cito'. Please use loss = 'cross-entropy' instead.")
    loss <- "cross-entropy"
  }
  if(!inherits(loss, "family") & is.character(loss)) {
    loss <- switch(loss,
                   "gaussian" = stats::gaussian(),
                   "binomial" = stats::binomial(),
                   "poisson" = stats::poisson(),
                   loss)
  }

  if(is.function(loss)) {
    if(inherits(loss, "nn_module") && !inherits(loss, "nn_module_generator"))
      stop("Give a loss module as generator, the result of torch::nn_module(), not as an instance: cito creates one per fit, also on parallel workers.", call. = FALSE)
    create_loss <- torch::nn_module(
      classname = "custom loss",
      initialize = function() {
        assert_Y_numeric(Y)

        if(inherits(loss, "nn_module")) self$module = loss()
        self$has_invlink = is.function(self$module$invlink)
        f = custom_forward(loss)
        if(is.null(formals(f)$pred) | is.null(formals(f)$true)) stop("The custom loss function (or the forward() of a loss module) has to take two arguments: \"pred\" and \"true\"")

        Y <- as.matrix(Y)
        self$y_dim = ncol(Y)
        self$responses = colnames(Y)

        if(is.null(self$module)) self$loss.fkt = loss

        if(!is.null(custom_parameters)) {
          for (name in names(custom_parameters)) {
            self[[name]] <- torch::nn_parameter(torch::torch_tensor(custom_parameters[[name]], dtype = torch::torch_float32(), requires_grad = TRUE))
          }
        }

        Y_base <- torch::torch_tensor(matrix(colMeans(Y), nrow(Y), ncol(Y), byrow = TRUE), dtype = torch::torch_float32())
        if(is.null(baseloss)) {

          if(is.null(weights)) self$baseloss <- as.numeric(self$forward(self$link(Y_base), self$format_Y(Y))$mean())
          # weights as tensor, custom loss functions receive the weights as torch tensors during training (from the dataloader batches)
          else self$baseloss <- as.numeric(self$forward(self$link(Y_base), self$format_Y(Y), torch::torch_tensor(as.matrix(weights), dtype = torch::torch_float32()))$mean())
        }
        else self$baseloss = baseloss
      },
      forward = function(pred, true, weights = NULL) {
        if(!is.null(self$module)) {
          if("weights" %in% names(formals(self$module$forward))) return(self$module(pred = pred, true = true, weights = weights))
          return(self$module(pred = pred, true = true))
        }
        # bound per call: after to(device), clone or readRDS the parameters are new tensors, and the
        # user's environment (often the global one) must not be written to
        f = self$loss.fkt
        if(length(self$parameters)) environment(f) = list2env(self$parameters, parent = environment(self$loss.fkt))
        if("weights" %in% names(formals(f))) return(f(pred=pred, true=true, weights = weights))
        else return(f(pred=pred, true=true))
        },
      link = function(x) if(is.function(self$module$link)) self$module$link(x) else x,
      invlink = function(x) if(self$has_invlink) self$module$invlink(x) else x,
      format_Y = function(Y) {
        assert_Y_numeric(Y)

        Y <- as.matrix(Y)
        assert_Y_dim(self$y_dim, ncol(Y))

        return(torch::torch_tensor(as.matrix(Y), dtype = torch::torch_float32()))
      }
    )
  } else if(inherits(loss, "family")) {
    if(loss$family == "gaussian") {
      create_loss <- torch::nn_module(
        classname = "gaussian loss",
        initialize = function() {
          assert_Y_numeric(Y)

          Y <- as.matrix(Y)
          self$y_dim <- ncol(Y)
          self$responses <- colnames(Y)

          # sd = softplus(parameter): a clamp has zero gradient outside its range, the parameter escaped it and fits went NaN
          sd_Y = apply(Y, 2, stats::sd, na.rm = TRUE)
          sd_Y[!is.finite(sd_Y) | sd_Y <= 0] = 1
          self$parameter <- torch::nn_parameter(torch::torch_tensor(matrix(ifelse(sd_Y > 20, sd_Y, log(expm1(sd_Y))), nrow = 1), dtype = torch::torch_float32()))

          if(loss$link != "identity") warning(paste0("Link '", loss$link, "' is not implemented for gaussian loss, yet. Using 'identity' link instead."))
          self$link = function(x) {x}
          self$invlink = function(x) {x}

          Y_base <- torch::torch_tensor(matrix(colMeans(Y), nrow(Y), ncol(Y), byrow = TRUE), dtype = torch::torch_float32())
          if(is.null(baseloss)) self$baseloss <- as.numeric(self$forward(self$link(Y_base), self$format_Y(Y))$mean())
          else self$baseloss = baseloss
        },
        forward = function(pred, true) {
          return(torch::distr_normal(self$invlink(pred), torch::nnf_softplus(self$parameter) + 0.0001)$log_prob(true)$negative())
        },
        parameter_link = function() {
          as.numeric((torch::nnf_softplus(self$parameter) + 0.0001)$cpu())
        },
        simulate = function(pred) response_distribution(self, pred)$r(),
        format_Y = function(Y) {
          assert_Y_numeric(Y)

          Y <- as.matrix(Y)
          assert_Y_dim(self$y_dim, ncol(Y))

          return(torch::torch_tensor(Y, dtype = torch::torch_float32()))
        }
      )
    } else if(loss$family == "poisson") {
      create_loss <- torch::nn_module(
        classname = "poisson loss",
        initialize = function() {
          assert_Y_numeric(Y)

          Y <- as.matrix(Y)
          self$y_dim <- ncol(Y)
          self$responses <- colnames(Y)

          if(loss$link == "identity") {
            self$link = function(x) {x}
            self$invlink = function(x) {x}
          } else {
            if(loss$link != "log") warning(paste0("Link '", loss$link, "' is not implemented for poisson loss, yet. Using 'log' link instead."))
            self$link = function(x) {log(x)}
            self$invlink = function(x) {torch::torch_exp(x)}
          }

          Y_base <- torch::torch_tensor(matrix(colMeans(Y), nrow(Y), ncol(Y), byrow = TRUE), dtype = torch::torch_float32())
          if(is.null(baseloss)) self$baseloss <- as.numeric(self$forward(self$link(Y_base), self$format_Y(Y))$mean())
          else self$baseloss = baseloss
        },
        forward = function(pred, true) {
          return(torch::distr_poisson(self$invlink(pred))$log_prob(true)$negative())
        },
        simulate = function(pred) response_distribution(self, pred)$r(),
        format_Y = function(Y) {
          assert_Y_numeric(Y)

          Y <- as.matrix(Y)
          assert_Y_dim(self$y_dim, ncol(Y))

          return(torch::torch_tensor(Y, dtype = torch::torch_float32()))
        }
      )
    } else if(loss$family == "binomial") {
      create_loss <- torch::nn_module(
        classname = "binomial loss",
        initialize = function() {
          assert_Y_binomial(Y)

          if(is.factor(Y)) {
            self$control_level <- levels(Y)[1]
          } else if(is.numeric(Y)) {
            self$control_level <- "0"
          } else if(is.vector(Y)) {
            self$control_level <- levels(factor(Y))[1]
          } else if(is.matrix(Y)) {
            if(is.character(Y)) self$control_level <- levels(factor(Y))[1]
            else self$control_level <- NULL
          } else if(is.data.frame(Y)) {
            if(is.character(Y[,1])) self$control_level <- levels(factor(Y[,1]))[1]
            else self$control_level <- NULL
          }

          if(!is.null(self$control_level)) self$levels <- if(is.numeric(Y)) c("0", "1") else levels(factor(if(is.data.frame(Y)) Y[,1] else Y))
          # several responses: the successes of all J responses, then their failures
          self$y_dim = max(1L, NCOL(Y) %/% 2L)
          if(self$y_dim > 1) self$responses <- if(is.null(colnames(Y))) paste0("Y", seq_len(self$y_dim)) else colnames(Y)[seq_len(self$y_dim)]
          else if(is.null(self$control_level)) self$responses <- "p(success)"
          else self$responses <- paste0("p(NOT ", self$control_level, ")")

          if(loss$link == "probit")  {
            self$link = function(x) {torch::torch_tensor(stats::binomial("probit")$linkfun(as.matrix(x$cpu())), dtype = torch::torch_float32())}
            self$invlink = function(x) {torch::torch_sigmoid(x*1.7012)}
            self$scale = 1.7012
          } else {
            if(loss$link != "logit") warning(paste0("Link '", loss$link, "' is not implemented for binomial loss, yet. Using 'logit' link instead."))
            self$link = function(x) {torch::torch_tensor(stats::binomial("logit")$linkfun(as.matrix(x$cpu())), dtype = torch::torch_float32())}
            self$invlink = function(x) {torch::torch_sigmoid(x)}
            self$scale = 1
          }

          Y_base <- as.matrix(self$format_Y(Y))
          J <- self$y_dim
          prob <- colSums(Y_base[, seq_len(J), drop = FALSE]) / (colSums(Y_base[, seq_len(J), drop = FALSE]) + colSums(Y_base[, J + seq_len(J), drop = FALSE]))
          Y_base <- torch::torch_tensor(matrix(prob, nrow(Y_base), J, byrow = TRUE), dtype = torch::torch_float32())
          if(is.null(baseloss)) self$baseloss <- as.numeric(self$forward(self$link(Y_base), self$format_Y(Y))$mean())
          else self$baseloss = baseloss
        },
        forward = function(pred, true) {
          J = self$y_dim
          s = true[, 1:J]
          f = true[, (J + 1):(2 * J)]
          n = s + f
          # log-likelihood on the logit scale: log(1 - sigmoid(eta)) underflows to -Inf at eta >= 17 in float32
          eta = pred[, 1:J] * self$scale
          nll = - torch::torch_lgamma(n + 1) + torch::torch_lgamma(s + 1) + torch::torch_lgamma(f + 1) - s * torch::nnf_logsigmoid(eta) - f * torch::nnf_logsigmoid(-eta)
          # one response: one value per row, as before; several: one per row and response
          if(J == 1) nll$view(-1) else nll
        },
        simulate = function(pred, size) response_distribution(self, pred, size)$r(),
        format_Y = function(Y) {
          assert_Y_binomial(Y)

          if(is.factor(Y) || is.vector(Y) || ncol(Y)==1) {
            if(is.null(self$control_level)) stop("Model expects target data to be provided as integerish matrix/data.frame with 2 columns (first column: #successes, second column: #failures).")
            Y <- as.integer(Y != self$control_level)
            Y <- cbind(Y,1-Y)
          }

          return(torch::torch_tensor(as.matrix(Y), dtype = torch::torch_float32()))
        }
      )
    } else {
      stop(paste0("Family '", loss$family,"' not supported."))
    }
  } else if(loss=="cross-entropy") {
    create_loss <- torch::nn_module(
      classname = "cross-entropy loss",
      initialize = function() {
        assert_Y_classification(Y)

        if(is.factor(Y)) {
          if(length(levels(Y)) != length(unique(Y))) warning("The provided factor containing the labels has levels with zero occurrences. Make sure this is intended, as for each level a node in the output layer will be created.")
        } else if(is.data.frame(Y)) {
          Y <- factor(Y[,1])
        } else {
          Y <- factor(Y)
        }

        self$responses <- levels(Y)
        self$y_dim <- length(levels(Y))

        prob <- as.vector(table(Y)/sum(table(Y)))
        Y_base <- torch::torch_tensor(matrix(prob, nrow = length(Y), ncol = length(levels(Y)), byrow = TRUE), dtype = torch::torch_float32())
        if(is.null(baseloss)) self$baseloss <- as.numeric(self$forward(self$link(Y_base), self$format_Y(Y))$mean())
        else self$baseloss = baseloss
      },
      forward = function(pred, true) {
        return(torch::nnf_cross_entropy(input = pred, target = true, reduction = "none"))
      },
      link = function(x) {log(x) + log(ncol(x))},
      invlink = function(x) {torch::nnf_softmax(x, dim = 2)},
      format_Y = function(Y) {
        assert_Y_classification(Y)

        if(is.data.frame(Y)) Y <- factor(Y[,1], self$responses)
        else Y <- factor(Y, self$responses)

        if(anyNA(Y)) stop("Unknown class labels. This probably means that new provided target data (e.g. for continued training) includes class labels that did not exist in the data used for the initial training.\n
                          If this was intended, make sure to provide the target data for the initial training as factor that includes all required class labels as level, even those with zero occurrences in the initial data.")
        return(torch::torch_tensor(as.integer(Y), dtype = torch::torch_long()))
      }
    )
  } else if(loss=="bernoulli") {
    create_loss <- torch::nn_module(
      classname = "bernoulli loss",
      initialize = function() {
        assert_Y_bernoulli(Y)

        Y <- as.matrix(Y)
        if(!all(Y %in% c(0,1))) stop("Model expects target data to be provided as integerish vector/matrix/data.frame containing only zeroes and ones.")
        self$y_dim <- ncol(Y)
        self$responses <- colnames(Y)

        Y_base <- torch::torch_tensor(matrix(colMeans(Y), nrow(Y), ncol(Y), byrow = TRUE), dtype = torch::torch_float32())
        if(is.null(baseloss)) self$baseloss <- as.numeric(self$forward(self$link(Y_base), self$format_Y(Y))$mean())
        else self$baseloss = baseloss
      },
      forward = function(pred, true) {
        return(torch::distr_bernoulli(probs = torch::torch_sigmoid(pred))$log_prob(true)$negative())
      },
      simulate = function(pred) response_distribution(self, pred)$r(),
      link = function(x) {torch::torch_tensor(stats::binomial("logit")$linkfun(as.matrix(x$cpu())), dtype = torch::torch_float32())},
      invlink = function(x) {torch::torch_sigmoid(x)},
      format_Y = function(Y) {
        assert_Y_bernoulli(Y)

        Y <- as.matrix(Y)
        if((ncol(Y) != self$y_dim) || (!all(Y %in% c(0,1)))) {
          if(self$y_dim == 1) stop("Model expects target data to be provided as integerish vector or matrix/data.frame with 1 column, containing only zeroes and ones.")
          else stop(paste0("Model expects target data to be provided as integerish matrix/data.frame with ", self$y_dim, " columns containing only zeroes and ones."))
        }

        return(torch::torch_tensor(Y, dtype = torch::torch_float32()))
      }
    )
  } else if(loss=="mse") {
    create_loss <- torch::nn_module(
      classname = "mean squared error loss",
      initialize = function() {
        assert_Y_numeric(Y)

        Y <- as.matrix(Y)
        self$y_dim <- ncol(Y)
        self$responses <- colnames(Y)

        Y_base <- torch::torch_tensor(matrix(colMeans(Y), nrow(Y), ncol(Y), byrow = TRUE), dtype = torch::torch_float32())
        if(is.null(baseloss)) self$baseloss <- as.numeric(self$forward(self$link(Y_base), self$format_Y(Y))$mean())
        else self$baseloss = baseloss
      },
      forward = function(pred, true) {
        return(torch::nnf_mse_loss(input = pred, target = true, reduction = "none"))
      },
      link = function(x) {x},
      invlink = function(x) {x},
      format_Y = function(Y) {
        assert_Y_numeric(Y)

        Y <- as.matrix(Y)
        assert_Y_dim(self$y_dim, ncol(Y))

        return(torch::torch_tensor(Y, dtype = torch::torch_float32()))
      }
    )
  } else if(loss=="mae") {
    create_loss <- torch::nn_module(
      classname = "mean absolute error loss",
      initialize = function() {
        assert_Y_numeric(Y)

        Y <- as.matrix(Y)
        self$y_dim <- ncol(Y)
        self$responses <- colnames(Y)

        Y_base <- torch::torch_tensor(matrix(colMeans(Y), nrow(Y), ncol(Y), byrow = TRUE), dtype = torch::torch_float32())
        if(is.null(baseloss)) self$baseloss <- as.numeric(self$forward(self$link(Y_base), self$format_Y(Y))$mean())
        else self$baseloss = baseloss
      },
      forward = function(pred, true) {
        return(torch::nnf_l1_loss(input = pred, target = true, reduction = "none"))
      },
      link = function(x) {x},
      invlink = function(x) {x},
      format_Y = function(Y) {
        assert_Y_numeric(Y)

        Y <- as.matrix(Y)
        assert_Y_dim(self$y_dim, ncol(Y))

        return(torch::torch_tensor(Y, dtype = torch::torch_float32()))
      }
    )
  } else if(loss == "multinomial") {
    create_loss <- torch::nn_module(
      classname = "multinomial loss",
      initialize = function() {
        assert_Y_counts(Y)

        if(is.factor(Y)) {
          if(length(levels(Y)) != length(unique(Y))) warning("The provided factor containing the labels has levels with zero occurrences. Make sure this is intended, as for each level a node in the output layer will be created.")
          self$responses <- levels(Y)
        } else if(is.vector(Y)) {
          self$responses <- levels(factor(Y))
        } else if(is.matrix(Y)) {
          if(is.character(Y)) self$responses <- levels(factor(Y))
          else self$responses <- colnames(Y)
        } else if(is.data.frame(Y)) {
          if(is.character(Y[,1])) self$responses <- levels(factor(Y[,1]))
          else self$responses <- colnames(Y)
        }

        if(is.null(self$responses)) self$y_dim <- ncol(Y)
        else self$y_dim <- length(self$responses)

        Y_base <- self$format_Y(Y)
        Y_base <- Y_base$mean(1)$expand(dim(Y_base))
        if(is.null(baseloss)) self$baseloss <- as.numeric(self$forward(self$link(Y_base), self$format_Y(Y))$mean())
        else self$baseloss = baseloss
      },
      forward = function(pred, true) {
        n = torch::torch_sum(true, 2)
        p = torch::nnf_softmax(pred, dim = 2)
        log_p = torch::torch_log(p)
        log_p[true == 0 & log_p == -Inf] = 0

        nll = - torch::torch_lgamma(n + 1) + torch::torch_lgamma(true + 1)$sum(2) - (log_p * true)$sum(2)
        #nll = nll/n # normalize
        return(nll)
      },
      link = function(x) {log(x) + log(ncol(x))},
      invlink = function(x) {torch::nnf_softmax(x, dim = 2)},
      format_Y = function(Y) {
        assert_Y_counts(Y)

        if(is.factor(Y) || is.vector(Y) || ncol(Y)==1) {
          if(is.null(self$responses)) stop(paste0("Model expects target data to be provided as integerish matrix/data.frame with ", self$y_dim, " columns."))
          if(is.data.frame(Y)) Y <- factor(Y[,1], levels = self$responses)
          else Y <- factor(Y, levels = self$responses)
          if(anyNA(Y)) stop("Unknown class labels. This probably means that new provided target data (e.g. for continued training) includes class labels that did not exist in the data used for the initial training.\n
                          If this was intended, make sure to provide the target data for the initial training as factor that includes all required class labels as level, even those with zero occurrences in the initial data.")

          return(torch::torch_tensor(torch::nnf_one_hot(torch::torch_tensor(Y, dtype = torch::torch_long())), dtype = torch::torch_float32()))
        } else {
          if(!is.null(self$responses) && all(self$responses %in% colnames(Y))) {
            return(torch::torch_tensor(as.matrix(Y[, self$responses]), dtype = torch::torch_float32()))
          } else{
            if(self$y_dim != ncol(Y)) stop(paste0("Model expects target data to be provided as integerish matrix/data.frame with ", self$y_dim, " columns."))
            return(torch::torch_tensor(as.matrix(Y), dtype = torch::torch_float32()))
          }
        }
      }
    )
  } else if(loss == "mvp") {
    create_loss <- torch::nn_module(
      classname = "multivariate probit loss",
      initialize = function() {
        assert_Y_mvp(Y)
        Y <- as.matrix(Y)
        if(!all(Y %in% c(0,1))) stop("Model expects target data to be provided as integerish matrix/data.frame containing only zeroes and ones.")

        self$y_dim <- ncol(Y)
        self$responses <- colnames(Y)

        df = floor(ncol(Y)/2)
        self$parameter <- torch::nn_parameter(torch::torch_tensor(matrix(stats::runif(ncol(Y)*df, -0.001, 0.001), ncol(Y), df), requires_grad = TRUE))

        Y_base <- torch::torch_tensor(matrix(colMeans(Y), nrow(Y), ncol(Y), byrow = TRUE), dtype = torch::torch_float32())
        if(is.null(baseloss)) self$baseloss <- as.numeric(self$forward(self$link(Y_base), self$format_Y(Y))$mean())
        else self$baseloss = baseloss
      },
      forward = function(pred, true) {
        noise = torch::torch_randn(list(100L, nrow(pred), ncol(self$parameter)), device = self$parameter$device)
        E = torch::torch_sigmoid((torch::torch_einsum("ijk, lk -> ijl", list(noise, self$parameter))+pred)*1.7012)*0.999999+0.0000005
        logprob = log(E)*true + log(1.0-E)*(1.0-true)
        logprob = logprob$sum(3)
        maxlogprob = torch::torch_amax(logprob, dim = 1)
        Eprob = (exp(logprob-maxlogprob))$mean(dim = 1)
        # unreduced, one value per observation: train_model() reduces with $mean()
        return(-log(Eprob) - maxlogprob)
      },
      link = function(x) {torch::torch_tensor(stats::binomial("probit")$linkfun(as.matrix(x$cpu())), dtype = torch::torch_float32())},
      # the marginal occurrence probability: z ~ N(0, I) is integrated out, P = Phi(eta / sqrt(1 + |L_j|^2))
      invlink = function(x) {torch::torch_sigmoid(x$div((self$parameter$detach()$to(device = x$device)$pow(2)$sum(2) + 1)$sqrt())*1.7012)},
      format_Y = function(Y) {
        assert_Y_mvp(Y)
        Y <- as.matrix(Y)
        if(!all(Y %in% c(0,1))) stop(paste0("Model expects target data to be provided as integerish matrix/data.frame with ", self$y_dim, " columns containing only zeroes and ones."))
        if(!is.null(self$responses) && all(self$responses %in% colnames(Y))) {
          return(torch::torch_tensor(Y[, self$responses], dtype = torch::torch_float32()))
        } else{
          if(self$y_dim != ncol(Y)) stop(paste0("Model expects target data to be provided as integerish matrix/data.frame with ", self$y_dim, " columns containing only zeroes and ones."))
          return(torch::torch_tensor(Y, dtype = torch::torch_float32()))
        }
      }
    )
  } else if(loss == "clogit") {
    create_loss <- torch::nn_module(
      classname = "conditional binomial loss",
      initialize = function() {
        assert_Y_counts(Y)

        if(is.factor(Y)) {
          self$responses <- levels(Y)
        } else if(is.vector(Y)) {
          self$responses <- levels(factor(Y))
        } else if(is.matrix(Y)) {
          if(is.character(Y)) self$responses <- levels(factor(Y))
          else {
            if(!all(Y %in% c(0,1))) stop("Model expects target data to be provided as factor, character vector, character matrix/data.frame with 1 column or integerish matrix/data.frame containing only zeroes and ones.")
            self$responses <- colnames(Y)
          }
        } else if(is.data.frame(Y)) {
          if(is.character(Y[,1])) self$responses <- levels(factor(Y[,1]))
          else {
            if(!all(as.matrix(Y) %in% c(0,1))) stop("Model expects target data to be provided as factor, character vector, character matrix/data.frame with 1 column or integerish matrix/data.frame containing only zeroes and ones.")
            self$responses <- colnames(Y)
          }
        }

        if(is.null(self$responses)) self$y_dim <- ncol(Y)
        else self$y_dim <- length(self$responses)

        Y_base <- self$format_Y(Y)
        Y_base <- Y_base$mean(1)$expand(dim(Y_base))
        if(is.null(baseloss)) self$baseloss <- as.numeric(self$forward(self$link(Y_base), self$format_Y(Y))$mean())
        else self$baseloss = baseloss
      },
      forward = function(pred, true) {
        return(torch::distr_bernoulli(probs = torch::nnf_softmax(pred, dim = 2))$log_prob(true)$negative())
      },
      link = function(x) {log(x) + log(ncol(x))},
      invlink = function(x) {torch::nnf_softmax(x, dim = 2)},
      format_Y = function(Y) {
        assert_Y_counts(Y)

        if(is.factor(Y) || is.vector(Y) || ncol(Y)==1) {
          if(is.null(self$responses)) stop(paste0("Model expects target data to be provided as integerish matrix/data.frame with ", self$y_dim, " columns containing only zeroes and ones."))
          if(is.data.frame(Y)) Y <- factor(Y[,1], levels = self$responses)
          else Y <- factor(Y, levels = self$responses)
          if(anyNA(Y)) stop("Unknown class labels. This probably means that new provided target data (e.g. for continued training) includes class labels that did not exist in the data used for the initial training.\n
                                                If this was intended, make sure to provide the target data for the initial training as factor that includes all required class labels as level, even those with zero occurrences in the initial data.")
          return(torch::torch_tensor(torch::nnf_one_hot(torch::torch_tensor(Y, dtype = torch::torch_long())), dtype = torch::torch_float32()))
        } else {
          Y <- as.matrix(Y)
          if(!all(Y %in% c(0,1))) {
            if(is.null(self$responses)) stop(paste0("Model expects target data to be provided as integerish matrix/data.frame with ", self$y_dim, " columns containing only zeroes and ones."))
            else stop(paste0("Model expects target data to be provided as factor, character vector, character matrix/data.frame with 1 column or integerish matrix/data.frame with ", self$y_dim, " columns containing only zeroes and ones."))
          }
          if(!is.null(self$responses) && all(self$responses %in% colnames(Y))) {
            return(torch::torch_tensor(Y[, self$responses], dtype = torch::torch_float32()))
          } else {
            if(self$y_dim != ncol(Y)) {
              if(is.null(self$responses)) stop(paste0("Model expects target data to be provided as integerish matrix/data.frame with ", self$y_dim, " columns containing only zeroes and ones."))
              else stop(paste0("Model expects target data to be provided as factor, character vector, character matrix/data.frame with 1 column or integerish matrix/data.frame with ", self$y_dim, " columns containing only zeroes and ones."))
            }
            return(torch::torch_tensor(Y, dtype = torch::torch_float32()))
          }
        }
      }
    )
  } else if(loss == "nbinom") {
    create_loss <- torch::nn_module(
      classname = "negative binomial loss",
      initialize = function() {
        assert_Y_numeric(Y)

        Y <- as.matrix(Y)
        self$y_dim <- ncol(Y)
        self$responses <- colnames(Y)
        self$parameter = torch::nn_parameter(torch::torch_tensor(rep(0.5, ncol(Y)), requires_grad=TRUE))

        Y_base <- torch::torch_tensor(matrix(colMeans(Y), nrow(Y), ncol(Y), byrow = TRUE), dtype = torch::torch_float32())
        if(is.null(baseloss)) self$baseloss <- as.numeric(self$forward(self$link(Y_base), self$format_Y(Y))$mean())
        else self$baseloss = baseloss
      },
      forward = function(pred, true) {
        eps = 0.0001
        pred = torch::torch_exp(pred)
        theta_tmp = 1.0/(torch::nnf_softplus(self$parameter)+eps)
        probs = torch::torch_clamp(1.0 - theta_tmp/(theta_tmp+pred), 0.0+eps, 1.0-eps)
        total_count = theta_tmp
        value = true
        logits = torch::torch_log(probs) - torch::torch_log1p(-probs)
        log_unnormalized_prob <- total_count * torch::torch_log(torch::torch_sigmoid(-logits)) + value * torch::torch_log(torch::torch_sigmoid(logits))
        log_normalization <- -torch::torch_lgamma(total_count + value) + torch::torch_lgamma(1 + value) + torch::torch_lgamma(total_count)
        log_normalization <- torch::torch_where(total_count + value == 0, torch::torch_tensor(0, dtype = log_normalization$dtype, device = self$parameter$device), log_normalization)
        return(-(log_unnormalized_prob - log_normalization))
      },
      link = function(x) {log(x)},
      invlink = function(x) {torch::torch_exp(x)},
      format_Y = function(Y) {
        assert_Y_numeric(Y)

        Y <- as.matrix(Y)
        assert_Y_dim(self$y_dim, ncol(Y))

        return(torch::torch_tensor(Y, dtype = torch::torch_float32()))
      },
      parameter_link = function() {
        as.numeric((1.0/(torch::nnf_softplus(self$parameter)+0.0001))$cpu())
      },
      simulate = function(pred) response_distribution(self, pred)$r()
    )
  } else {
    stop("Loss not implemented.")
  }

  return(create_loss())
}

get_activation_layer <- function(activation) {
  return(switch(tolower(activation),
                "relu" = torch::nn_relu(),
                "leaky_relu" = torch::nn_leaky_relu(),
                "tanh" = torch::nn_tanh(),
                "elu" = torch::nn_elu(),
                "rrelu" = torch::nn_rrelu(),
                "prelu" = torch::nn_prelu(),
                "softplus" = torch::nn_softplus(),
                "celu" = torch::nn_celu(),
                "selu" = torch::nn_selu(),
                "gelu" = torch::nn_gelu(),
                "relu6" = torch:: nn_relu6(),
                "sigmoid" = torch::nn_sigmoid(),
                "softsign" = torch::nn_softsign(),
                "hardtanh" = torch::nn_hardtanh(),
                "tanhshrink" = torch::nn_tanhshrink(),
                "softshrink" = torch::nn_softshrink(),
                "hardshrink" = torch::nn_hardshrink(),
                "log_sigmoid" = torch::nn_log_sigmoid(),
                stop(paste0(activation, " as an activation function is not supported"))
  ))
}

get_var_names <- function(formula, data){
  X_helper <- stats::model.matrix(formula,data[1,])
  var_names <- c()
  for(i in seq_len(ncol(data))){
    if(colnames(data)[i]%in%colnames(X_helper)){
      var_names<- append(var_names, colnames(data)[i])

    }else if (is.factor(data[,i])){
      count <- startsWith(colnames(X_helper),colnames(data)[i])
      count <- sum(count, na.rm = TRUE) + 1
      if(count >= nlevels(data[,i])){
        var_names<- append(var_names, colnames(data)[i])

      }
    }
  }
  return(var_names)
}

get_output_shape <- function(input_shape, n_kernels, kernel_size, stride, padding, dilation) {
  input_shape[1] <- n_kernels
  for(i in 2:length(input_shape)) {
    l <- input_shape[i] + 2*padding[i-1]
    k <- kernel_size[i-1] + (kernel_size[i-1]-1)*(dilation[i-1]-1)
    s <- stride[i-1]
    input_shape[i] <- floor((l-k)/s)+1
  }
  return(input_shape)
}

adjust_architecture <- function(architecture, input_dim) {

  adjusted_architecture <- list()
  for(layer in architecture) {
    if(class(layer)[1] %in% c("avgPool", "maxPool")) {
      if(is.null(layer$stride)) layer$stride <- layer$kernel_size
    }

    if(input_dim != 1) {
      if(class(layer)[1] %in% c("conv", "avgPool", "maxPool")) {
        if(length(layer$kernel_size) == 1) layer$kernel_size <- rep(layer$kernel_size, input_dim)
        if(length(layer$stride) == 1) layer$stride <- rep(layer$stride, input_dim)
        if(length(layer$padding) == 1) layer$padding <- rep(layer$padding, input_dim)
      }

      if(class(layer)[1] %in% c("conv", "maxPool")) {
        if(length(layer$dilation) == 1) layer$dilation <- rep(layer$dilation, input_dim)
      }
    }
    adjusted_architecture <- append(adjusted_architecture, list(layer))
  }
  class(adjusted_architecture) <- "citoarchitecture"
  return(adjusted_architecture)
}

#Output shapes of the avgpool layers right before the classifier
get_transfer_output_shape <- function(name) {
  return(switch(name,
                "alexnet" = c(256, 6, 6),
                "inception_v3" = c(2048, 1, 1),
                "mobilenet_v2" = c(1280, 1, 1),
                "resnet101" = c(2048, 1, 1),
                "resnet152" = c(2048, 1, 1),
                "resnet18" = c(512, 1, 1),
                "resnet34" = c(512, 1, 1),
                "resnet50" = c(2048, 1, 1),
                "resnext101_32x8d" = c(2048, 1, 1),
                "resnext50_32x4d" = c(2048, 1, 1),
                "vgg11" = c(512, 7, 7),
                "vgg11_bn" = c(512, 7, 7),
                "vgg13" = c(512, 7, 7),
                "vgg13_bn" = c(512, 7, 7),
                "vgg16" = c(512, 7, 7),
                "vgg16_bn" = c(512, 7, 7),
                "vgg19" = c(512, 7, 7),
                "vgg19_bn" = c(512, 7, 7),
                "wide_resnet101_2" = c(2048, 1, 1),
                "wide_resnet50_2" = c(2048, 1, 1),
                stop(paste0(name, " not supported."))))
}

# Load the pretrained models.
# In inception_v3 the auxiliary part is omitted since we don't use it and the input transformation is moved to the forward function (if pretrained=TRUE)
# In mobilenet_v2 the global average pool is moved from the forward function to a module, so the last 2 modules of all models are avgpool and classifier, respectively.
get_pretrained_model <- function(transfer, pretrained, rgb) {
  if(transfer == "inception_v3") {
    inception_v3 <- torchvision::model_inception_v3(pretrained = pretrained)


    forward <- deparse(inception_v3$.forward)[1:2]
    if(pretrained & rgb) {
      forward <- c(forward, deparse(inception_v3$.transform_input)[c(4:9)], "        x <- torch::torch_cat(list(x_ch0, x_ch1, x_ch2), 2)")
    }

    forward <- c(forward, deparse(inception_v3$.forward)[c(3:17, 24:30)], "    x", "}")

    torch_model <- torch::nn_module(
      classname = "inception_v3",
      initialize = function(inception_v3) {
        for (child in names(inception_v3$children)) {
          if(child != "AuxLogits") {
            eval(parse(text=paste0("self$", child, " <- inception_v3$", child)))
          }
        }
      },
      forward = eval(parse(text=forward)),
      transform_input = pretrained
    )(inception_v3)

  } else if(transfer == "mobilenet_v2") {
    mobilenet_v2 <- torchvision::model_mobilenet_v2(pretrained = pretrained)

    forward <- deparse(mobilenet_v2$forward)
    forward[4] <- "    x <- self$avgpool(x)"

    torch_model <- torch::nn_module(
      classname = "mobilenet_v2",
      initialize = function(mobilenet_v2) {
        self$features <- mobilenet_v2$features
        self$avgpool <- torch::nn_adaptive_avg_pool2d(c(1, 1))
        self$classifier <- mobilenet_v2$classifier
      },
      forward = eval(parse(text=forward))
    )(mobilenet_v2)

  } else {
    eval(parse(text = paste0("torch_model <- torchvision::model_", transfer, "(pretrained = pretrained)")))
  }
  return(torch_model)
}

replace_first_conv_layer <- function(torch_model, in_channels) {
  tmp <- "torch_model"
  children <- NULL
  while(TRUE) {
    eval(parse(text = paste0("children <- names(", tmp, "$children)")))
    if(is.null(children)) stop("Could not find first convolutional layer of pretrained model. Pls report this to the developers of 'cito'.")
    tmp <- paste0(tmp, "$'", children[1], "'")
    module <- eval(parse(text = tmp))
    if(inherits(module, "nn_conv2d")) {
      out_channels <- module$out_channels
      kernel_size <- module$kernel_size
      stride <- module$stride
      padding <- module$padding
      dilation <- module$dilation
      bias <- ifelse(is.null(module$bias), FALSE, TRUE)
      groups <- module$groups
      padding_mode = module$padding_mode

      new_layer <- torch::nn_conv2d(in_channels = in_channels,
                                    out_channels = out_channels,
                                    kernel_size = kernel_size,
                                    stride = stride,
                                    padding = padding,
                                    dilation = dilation,
                                    groups = groups,
                                    bias = bias,
                                    padding_mode = padding_mode)

      # Initialize bias
      if(bias) new_layer$bias$set_data(module$bias)
      # Initialize weights
      avg_weights <- torch::torch_mean(module$weight, dim = 2L, keepdim = TRUE)
      new_layer$weight$set_data(avg_weights$'repeat'(c(1,in_channels,1,1)))

      eval(parse(text = paste0(tmp, "<- new_layer")))

      break
    }
  }
}

replace_classifier <- function(transfer_model, cito_model) {

  forward <- deparse(transfer_model$forward)
  # Rebuild the forward but add a return_embeddings argument (the pretrained models'
  # own forward only takes `x`), forwarding it to the cito classifier head, which
  # already supports it. This keeps predict(..., return_embeddings = ...) working for
  # transfer-learning models, consistent with the non-transfer CNN.
  forward <- c("function (x, return_embeddings = FALSE) ",
               forward[2:(which(grepl("flatten", forward))-1)],
               "    x <- self$classifier(x, return_embeddings = return_embeddings)", "    x", "}")

  net <- torch::nn_module(
    initialize = function(transfer_model, cito_model) {
      for (child in names(transfer_model$children)[-length(transfer_model$children)]) {
        eval(parse(text=paste0("self$", child, " <- transfer_model$", child)))
      }
      self$classifier <- cito_model
    },
    forward = eval(parse(text=forward))
  )

  return(net(transfer_model, cito_model))
}

freeze_weights <- function(transfer_model) {
  for(parameter in transfer_model$parameters) {
    parameter$requires_grad_(FALSE)
  }
  return(transfer_model)
}

#Is this still used?
re_init = function(param, param_r) {
  pointer_check <- tryCatch(torch::as_array(param), error = function(e) e)

  if(inherits(pointer_check,"error")){
    param = torch::torch_tensor(param_r)
  }
  return(param)
}

# binomial and bernoulli have one column per response, which.max over it gave every row the same class (#137)
class_prediction = function(loss, pred) {
  # the masked loss of a response with NA or given as input wraps the loss that defines the classes
  if(inherits(loss, "masked_loss")) loss = loss$inner
  if(inherits(loss, c("mean squared error loss", "mean absolute error loss", "gaussian loss", "poisson loss", "negative binomial loss")))
    stop("type = 'class' is only available for classification losses (cross-entropy, binomial, bernoulli, multinomial, clogit, mvp).", call. = FALSE)
  if(inherits(loss, c("binomial loss", "bernoulli loss", "multivariate probit loss"))) {
    lv = loss$levels
    if(is.null(lv) && !is.null(loss$control_level) && loss$control_level != "0")
      stop("The class labels are not stored in models fitted with cito <= 1.2, use type = 'response' or refit the model.", call. = FALSE)
    if(is.null(lv)) lv = c("0", "1")
    if(ncol(pred) > 1) return((pred >= 0.5) * 1L)
    return(stats::setNames(factor(lv[(pred[, 1] >= 0.5) + 1L], levels = lv), rownames(pred)))
  }
  if(ncol(pred) == 1) stop("type = 'class' needs one output per class, or a binomial, bernoulli or mvp loss.", call. = FALSE)
  responses = if(is.null(loss$responses)) seq_len(ncol(pred)) else loss$responses
  stats::setNames(factor(responses[apply(pred, 1, which.max)], levels = responses), rownames(pred))
}

# the response distribution of the likelihood losses at the response-scale mean mu, one column per response;
# binomial on the scale of proportions, with the number of trials per row in size
response_distribution = function(loss, mu, size = NULL) {
  loss = cell_loss(loss)
  assert_likelihood(loss)
  mu = as.matrix(mu)
  n = length(mu)
  par = if(inherits(loss, c("gaussian loss", "negative binomial loss"))) loss$parameter_link()[col(mu)]
  as_mu = function(x) matrix(x, nrow(mu), ncol(mu), dimnames = dimnames(mu))
  d = switch(class(loss)[1],
    "gaussian loss" = list(r = function() stats::rnorm(n, mu, par), var = par^2, q = function(p) stats::qnorm(p, mu, par)),
    "poisson loss" = list(r = function() stats::rpois(n, mu), var = mu, q = function(p) stats::qpois(p, mu)),
    "negative binomial loss" = list(r = function() stats::rnbinom(n, size = par, mu = mu), var = mu + mu^2 / par,
                                    q = function(p) stats::qnbinom(p, size = par, mu = mu)),
    "bernoulli loss" = list(r = function() stats::rbinom(n, 1, mu), var = mu * (1 - mu), q = function(p) stats::qbinom(p, 1, mu)),
    "binomial loss" = list(r = function() stats::rbinom(n, size, mu) / size, var = mu * (1 - mu) / size,
                           q = function(p) stats::qbinom(p, size, mu) / size))
  if(inherits(loss, "binomial loss") && !(length(size) %in% c(nrow(mu), length(mu)))) stop("For the binomial loss, give the number of trials of every row of newdata in 'size' (a vector, or a matrix with one column per response).", call. = FALSE)
  list(r = function() as_mu(d$r()), var = as_mu(d$var), q = function(p) as_mu(d$q(p)))
}

# a masked dnn() scores hidden cells through a wrapper; the likelihood is that of the wrapped loss
cell_loss = function(loss) if(inherits(loss, "masked_loss")) loss$inner else loss

custom_forward = function(loss) if(inherits(loss, "nn_module_generator")) loss()$forward else loss

# a custom loss without inverse link predicts the link scale also for type = "response" (#165)
invlink_state = new.env()
response_invlink = function(loss) {
  inner = cell_loss(loss)
  if(inherits(inner, "custom loss") && !isTRUE(inner$has_invlink) && !isTRUE(invlink_state$quiet))
    warning(structure(class = c("cito_identity_invlink", "warning", "condition"), list(call = NULL,
      message = "The custom loss has no inverse link, so type = \"response\" returns the same values as type = \"link\". Give the loss as an nn_module with an invlink() method to get predictions on the response scale, see ?dnn.")))
  loss$invlink
}

# the methods of a bootstrapped model warn once and silence the warnings of the replicates until they return
quiet_invlink = function(quiet) {
  old = isTRUE(invlink_state$quiet)
  invlink_state$quiet = quiet
  old
}

# one warning for all replicates of a bootstrapped model
once_identity_invlink = function(expr) {
  seen = FALSE
  withCallingHandlers(expr, cito_identity_invlink = function(w) if(seen) invokeRestart("muffleWarning") else seen <<- TRUE)
}

assert_likelihood = function(loss) {
  if(!inherits(cell_loss(loss), c("gaussian loss", "poisson loss", "negative binomial loss", "bernoulli loss", "binomial loss")))
    stop("This requires a loss that corresponds to a likelihood (gaussian, poisson, nbinom, bernoulli or binomial).", call. = FALSE)
}

replicate_converged = function(models) vapply(models, function(m) isTRUE(m$successfull == 1), logical(1))

# after fitting or continuing a bootstrap: TRUE only if every replicate converged, and say how many did not
bootstrap_status = function(models) {
  ok = replicate_converged(models)
  if(!all(ok)) warning(paste0(sum(!ok), " of ", length(ok), " bootstrap models did not converge (loss NA or training cancelled). ",
                              "predict(), summary() and the xAI functions use the converged ones only."), call. = FALSE)
  all(ok)
}

# dropping diverged replicates is not random, so the warning says the uncertainty is conditional on convergence (#145)
converged_models = function(object, min = 1L) {
  ok = replicate_converged(object$models)
  if(sum(ok) < min) stop(paste0(sum(ok), " of ", length(ok), " bootstrap models converged, at least ", min, " needed."), call. = FALSE)
  if(!all(ok)) warning(paste0("Based on ", sum(ok), " of ", length(ok), " bootstrap models, the others did not converge (loss NA or training cancelled). ",
                              "Standard errors and p-values are conditional on convergence."), call. = FALSE)
  stats::setNames(lapply(object$models, replicate_data), paste0("replicate_", seq_along(ok)))[ok]
}

# a replicate keeps only its row indices and an environment with the data, which all replicates share and saveRDS() writes once
slim_replicate = function(m, indices, source) {
  m$data = m$data[setdiff(names(m$data), c("X", "Y", "data", "Z", "weights", "original"))]
  m$data$indices = indices
  m$data$source = source
  m$call[[1]] = quote(dnn)
  m$call$data = quote(data[indices, ])
  if(!is.null(m$call$weights)) m$call$weights = quote(weights[indices, , drop = FALSE])
  m
}

data_source = function(data) list2env(list(data = data[c("data", "X", "Y", "Z", "weights")]), parent = emptyenv())

replicate_data = function(m) {
  if(is.null(m$data$source) || !is.null(m$data$X)) return(m)
  i = m$data$indices
  d = m$data$source$data
  m$data$X = d$X[i, , drop = FALSE]
  m$data$Y = d$Y[i, , drop = FALSE]
  m$data$data = d$data[i, , drop = FALSE]
  if(!is.null(d$Z)) m$data$Z = d$Z[i, , drop = FALSE]
  if(!is.null(d$weights)) m$data$weights = d$weights[i, , drop = FALSE]
  m$data$original = d[c("data", "X", "Y", "Z")]
  m
}

# classed, so that tuning and bootstrapping can muffle it and report a count instead
loss_na_warning = function(model, inputs, y) {
  tabular = function(t) inherits(t, "torch_tensor") && t$dim() == 2 && t$is_floating_point()
  x = Find(tabular, inputs)
  scale_of = function(t, nm, prefix) {
    if(!tabular(t)) return(NULL)
    m = as.matrix(t$cpu())
    stats::setNames(pmax(apply(m, 2, stats::sd), abs(colMeans(m))), if(length(nm) == ncol(m)) nm else paste0(prefix, seq_len(ncol(m))))
  }
  s = sort(c(scale_of(x, colnames(model$data$X), "predictor "), scale_of(y, model$loss$responses, "response ")), decreasing = TRUE)
  s = s[is.finite(s)][seq_len(min(3, sum(is.finite(s))))]
  diagnosis = if(length(s)) paste0(" Largest sd or |mean| in the last batch: ", paste0(names(s), " (", signif(s, 3), ")", collapse = ", "), ".") else ""
  msg = paste0("Loss is NA or infinite, training stopped. Likely causes are numeric predictors or a response on a large scale (cito does not scale them, see ?scale) ",
               "or a learning rate too high for the optimizer (lr = ", model$training_properties$lr, ").", diagnosis,
               " See vignette('B-Training_neural_networks') for help.")
  structure(class = c("cito_loss_na", "warning", "condition"), list(message = msg, call = NULL))
}

# the scheduler's state_dict() keeps lr_lambda functions, which have no place in a saved model
scheduler_state = function(scheduler) {
  if(is.null(scheduler)) return(NULL)
  state = scheduler$state_dict()
  state[!vapply(state, function(x) is.function(x) || (is.list(x) && any(vapply(x, is.function, logical(1)))), logical(1))]
}

# NULL when the stored optimizer state can be resumed, otherwise the reason why not
optimizer_state_problem = function(model, parameters, previous_ok, epochs) {
  state = model$optimizer_state
  if(is.null(state)) return("the model stores no optimizer state (fitted with cito <= 1.2)")
  if(!previous_ok) return("the previous training did not converge")
  if(!identical(state$config, model$training_properties[c("optimizer", "lr", "lr_scheduler")], ignore.environment = TRUE)) return("'lr', 'optimizer' or 'lr_scheduler' was changed")
  if(!identical(state$shapes, lapply(parameters, dim))) return("the parameters of the model changed")
  s = state$scheduler
  if(!is.null(s$total_steps) && s$total_steps - s$last_epoch < epochs) return("the one-cycle schedule has fewer steps left than epochs")
  NULL
}

# check_model() only rebuilds dead pointers, so continue_training() would otherwise train the caller's modules (#146)
own_modules = function(model) {
  model$net = model$net$clone(deep = TRUE)
  model$loss = model$loss$clone(deep = TRUE)
  model
}

# check if model is loaded and if current parameters are the desired ones
check_model <- function(object) {

  # models fitted with cito <= 1.1 have no version field and store the epoch as an integer,
  # their weights cannot be loaded into the current model objects
  if(is.null(object$version) || numeric_version(object$version) < "1.2") {
    stop("The model was fitted with cito <= 1.1 and is not compatible with the current version. Please refit the model or install the cito version it was fitted with.")
  }

  if(!inherits(object, c("citodnn", "citocnn", "citommn"))) stop("model not of class citodnn, citocnn or citommn")
  object = replicate_data(object)

  pointer_check_net <- tryCatch(object$net$state_dict(), error = function(e) e)
  pointer_check_loss <- tryCatch(object$loss$state_dict(), error = function(e) e)
  if(inherits(pointer_check_net, "error") || inherits(pointer_check_loss, "error")) {
    # net was deserialized (e.g. readRDS) and holds invalid pointers, rebuild it from
    # model_properties, the state dict is then loaded below into the fresh net
    object$net = build_model(object)
    object$loaded_model_epoch <- "none"
  }

  # the net is shared between copies of the model object, so the loaded epoch is recorded on the net itself
  loaded = if(is.null(object$net$cito_loaded_epoch)) object$loaded_model_epoch else object$net$cito_loaded_epoch
  if(loaded != object$use_model_epoch) {

    if(object$use_model_epoch == "best") {
      object$net$load_state_dict(torch::torch_load(object$best_epoch_net_state_dict))
      object$loss$load_state_dict(torch::torch_load(object$best_epoch_loss_state_dict))
    } else if(object$use_model_epoch == "last") {
      object$net$load_state_dict(torch::torch_load(object$last_epoch_net_state_dict))
      object$loss$load_state_dict(torch::torch_load(object$last_epoch_loss_state_dict))
    } else {
      stop("'object$use_model_epoch' must be either 'best' or 'last'.")
    }

    object$loaded_model_epoch <- object$use_model_epoch
    object$net$cito_loaded_epoch = object$use_model_epoch
  }

  # effects stored from the weights of the other epoch are recomputed by the methods that need them
  if(!is.null(object$conditional_effects$epoch) && object$conditional_effects$epoch != object$use_model_epoch) object$conditional_effects = NULL

  object$net$eval()
  object$loss$eval()

  return(object)
}


# normalize the custom argument of dnn()/cnn() to list(module=, args=, output_dim=) or list(serialized=, output_dim=)
# and check for unsupported combinations with e()
check_custom = function(custom, Z_args = NULL, in_mmn = FALSE) {

  if(inherits(custom, "nn_module_generator")) {
    custom = list(module = custom, args = list())
  } else if(inherits(custom, "nn_module")) {
    # instantiated modules cannot be re-instantiated for saveRDS/readRDS, serialize them instead
    custom = list(serialized = torch::torch_serialize(custom))
  } else if(is.list(custom)) {
    # lists can be already normalized when dnn()/cnn() is re-called internally (bootstrapping, tuning)
    if(is.null(custom$serialized)) {
      if(is.null(custom$module) || !inherits(custom$module, "nn_module_generator")) stop("custom$module must be an nn_module generator, see ?torch::nn_module.")
      if(is.null(custom$args)) custom$args = list()
      if(!is.list(custom$args)) stop("custom$args must be a list of arguments passed to the initialize method of custom$module.")
    }
    if(!is.null(custom$output_dim)) checkmate::qassert(custom$output_dim, "X1[1,)")
  } else {
    stop("custom must be an nn_module generator, an instantiated nn_module, or a list(module = generator, args = list(...), output_dim = integer).")
  }

  if(in_mmn && is.null(custom$output_dim)) stop("Custom modules used within mmn() must specify output_dim, e.g. dnn(..., custom = list(module = your_module, args = list(...), output_dim = 10L)).")

  if(!is.null(Z_args)) {
    for(a in Z_args) {
      if(!is.null(a$weights) || !isTRUE(a$train) || a$lambda > 0) stop("e(weights=), e(train=FALSE), and e(lambda>0) are not supported in combination with custom modules. Handle embedding initialization and regularization inside your custom module.")
    }
  }

  return(custom)
}


# fit-time check that a custom module returns the output dimension expected by the loss
check_custom_output = function(net, model_properties, loss_obj = NULL) {
  dummy_X = torch::torch_rand(c(2L, model_properties$input))
  if(isTRUE(net$has_embeddings)) {
    dummy_Z = torch::torch_ones(c(2L, length(model_properties$embeddings$dims)), dtype = torch::torch_long())
    out = tryCatch(net(dummy_X, dummy_Z), error = function(e) e)
  } else {
    out = tryCatch(net(dummy_X), error = function(e) e)
  }
  if(inherits(out, "error")) stop(paste0("The custom module failed on a dummy forward pass with input of shape (2, ", paste(model_properties$input, collapse = ", "), "): ", conditionMessage(out)))
  if(length(dim(out)) != 2 || dim(out)[2] != model_properties$output) stop(paste0("The custom module returns output of shape (", paste(dim(out), collapse = ", "), ") but the loss expects (n, ", model_properties$output, ")."))

  # common pitfall: the loss functions expect predictions on the link scale (e.g. logits),
  # applying softmax/sigmoid/exp in forward prevents the model from converging properly
  if(inherits(loss_obj, "cross-entropy loss")) {
    out_r = torch::as_array(out)
    if(all(out_r >= 0) && all(out_r <= 1) && all(abs(rowSums(out_r) - 1) < 1e-4)) {
      warning("The output of the custom module looks like probabilities (softmax applied in forward?). The cross-entropy loss expects predictions on the link scale (logits, i.e. the raw output of the last linear layer), softmax is applied internally by the loss (and by predict(..., type = 'response')). Remove the softmax from the forward method.")
    }
  }
  invisible(NULL)
}




check_call_config <- function(mc, variable ,standards, dim = 1, check_var = FALSE, verbose = FALSE){
  value <- NULL
  if(variable %in% names(mc)){
    if(dim ==1){
      eval(parse(text = paste0("value  <- mc$",variable)))
    }else{
      eval(parse(text= paste0("value <- tryCatch(as.numeric(eval(mc$",variable,")), error = function(err)
              print(\"must be numeric input\")) ")))
    }

    if(!isFALSE(check_var)) checkmate::qassert(value,check_var)

  } else{
    value <- unlist(standards[which(names(standards) == variable)])
  }

  if(verbose) cat( paste0(variable,": [", paste(value, collapse = ", "),"] \n"))
  return(value)
}


check_listable_parameter <- function(parameter, check, vname = checkmate::vname(parameter)) {
  checkmate::qassert(parameter, c(check, "l+"), vname)
  if(inherits(parameter, "list")) {
    for (i in names(parameter)) {
      checkmate::qassert(parameter[[i]], check, paste0(vname, "$", i))
    }
  }
}

# torch's thread pools do not survive fork(): a forked child (mclapply, future::multicore) deadlocks in a multi-threaded
# op unless it runs single-threaded, and in any backward pass once the parent has trained (#134, mlverse/torch#1044)
fork_state = new.env()
in_fork = function() .Platform$OS.type == "unix" && utils::getFromNamespace("isChild", "parallel")()
fork_threads = function() if(in_fork()) torch::torch_set_num_threads(1L)

# before a backward pass: training and the analytical conditional effects
fork_autograd = function() {
  fork_threads()
  if(in_fork() && !is.null(fork_state$autograd) && fork_state$autograd != Sys.getpid())
    stop("Training and conditional effects in a forked process (parallel::mclapply(), future::multicore) deadlock once the parent R session has trained a model or computed conditional effects. ",
         "Use a PSOCK cluster (parallel::makePSOCKcluster(), future::multisession), callr, or the parallel options of cito (bootstrap_parallel, config_tuning(parallel = )).", call. = FALSE)
  fork_state$autograd = Sys.getpid()
}

check_device = function(device) {
  fork_threads()
  if(device == "cuda"){
    if (torch::cuda_is_available()) {
      device <- torch::torch_device("cuda")}
    else{
      warning("No cuda device detected, device is set to cpu")
      device <- torch::torch_device("cpu")
    }

  } else if(device == "mps") {
    if (torch::backends_mps_is_available()) {
      device <- torch::torch_device("mps")}
    else{
      warning("No mps device detected, device is set to cpu")
      device <- torch::torch_device("cpu")
    }
  } else {
    if(device != "cpu") warning(paste0("device ",device," not known, device is set to cpu"))
    device <- torch::torch_device("cpu")
  }
  return(device)
}

# newdata gets the conversions get_X_Y() applied to the training data: ordered predictors become
# their integer codes on the training levels, characters become factors
prepare_newdata = function(object, data) {
  if(!is.data.frame(data)) data = data.frame(data)
  lvls = object$data$ordered_lvls
  for(v in intersect(names(lvls), names(data))) {
    if(is.factor(data[[v]]) || is.character(data[[v]])) data[[v]] = match(as.character(data[[v]]), lvls[[v]])
  }
  # models fitted before the levels were stored
  if(is.null(lvls)) {
    resp = if(length(object$old_formula) == 3) all.vars(object$old_formula[[2]])
    ord = sapply(data, is.ordered) & !(names(data) %in% resp)
    data[ord] = lapply(data[ord], as.integer)
  }
  char_cols = sapply(data, is.character)
  data[char_cols] = lapply(data[char_cols], as.factor)
  data
}

# codes of the e() variables on the levels seen at fit, not on the levels of newdata
embedding_codes = function(object, data) {
  do.call(cbind, lapply(object$Z_formula, function(term) {
    lv = object$data$Zlevels[[term]]
    if(is.null(lv)) {
      if(!is.factor(data[[term]])) stop(paste0(term, " must be factor."))
      return(as.integer(data[[term]]))
    }
    code = match(as.character(data[[term]]), lv)
    unknown = unique(as.character(data[[term]])[is.na(code) & !is.na(data[[term]])])
    if(length(unknown)) stop(paste0("Levels of ", term, " not seen during training: ", paste(unknown, collapse = ", ")))
    code
  }))
}

# taken and adopted from lme4:::RHSForm
LHSForm = function (form, as.form = FALSE)
{
  rhsf <- form[[2]]
  if (as.form)
    stats::reformulate(deparse(rhsf))
  else rhsf
}

cast_to_r_keep_dim = function(x) {
  d = dim(x)
  if(length(d) == 1) return(as.numeric(x$cpu()))
  else return(as.matrix(x$cpu()))
}

get_X_Y = function(formula, X, Y, data) {
  ordered_lvls = NULL
  fe = NULL

  if(!is.null(X)) {
    if(!is.null(Y)) {
      if(!is.matrix(Y)) Y <- data.frame(Y)
      if(ncol(Y) == 1) {
        if(is.null(colnames(Y))) colnames(Y) <- "Y"
        formula <- stats::formula(paste0(colnames(Y), " ~ ."))
      } else {
        # cbind(s, size - s) leaves the second column without a name
        blank = if(is.null(colnames(Y))) rep(TRUE, ncol(Y)) else colnames(Y) == ""
        colnames(Y)[blank] = paste0("Y", which(blank))
        formula <- stats::formula(paste0("cbind(", paste(colnames(Y), collapse=","), ") ~ ."))
      }
      data <- cbind(data.frame(Y), data.frame(X))
    } else {
      formula <- stats::formula("~ .")
      data <- data.frame(X)
    }
    formula <- formula(stats::terms.formula(formula, data = data))
    old_formula = formula

    Specials = NULL
  } else if(!is.null(formula)) {
    # without data, the variables come from the formula's environment, as in lm(); everything downstream needs a data frame (#69)
    data <- if(is.null(data)) stats::get_all_vars(formula) else data.frame(data)
    old_formula = formula
    fe = split_fe(formula)
    formula = fe$formula
    parsed_formula = splitForm(formula)
    formula = parsed_formula$fixedFormula
    Specials = list(terms = parsed_formula$reTrmFormulas, types = parsed_formula$reTrmClasses, args = parsed_formula$reTrmAddArgs)
    if(!is.null(fe$expr) && !is.null(data)) {
      # "." expands to the variables that are not fixed effects; with none left it is dropped
      data_dot = data[, setdiff(names(data), fe$vars), drop = FALSE]
      if(length(setdiff(names(data_dot), if(length(formula) == 3) all.vars(formula[[2]]))) == 0) formula = drop_dot(formula)
      formula <- formula(stats::terms.formula(formula, data = data_dot))
    } else {
      formula <- formula(stats::terms.formula(formula, data = data))
    }
    if(!is.null(fe$expr)) {
      both = intersect(c(all.vars(formula[[length(formula)]]), unlist(lapply(Specials$terms, all.vars))), fe$vars)
      if(length(both)) stop(paste0("Variables must enter either the DNN or fe(), not both: ", paste(both, collapse = ", ")))
      if(length(attr(stats::terms(formula), "term.labels")) == 0 && is.null(Specials$terms)) stop("fe() needs at least one other predictor or e() term; for a purely linear model use glm().")
      formula <- stats::update.formula(formula, stats::as.formula(paste("~ . +", deparse1(fe$expr))))
    }
    formula <- stats::update.formula(formula, ~ . + 1)
  } else {
    stop("Either formula (and data) or X (and Y) have to be specified.")
  }

  if(!is.null(data)) {
    char_cols <- sapply(data, is.character)
    data[,char_cols] <- lapply(data[,char_cols,drop=F], as.factor)

    # only predictors: an ordered response stays a factor for the classification losses
    ordered_cols = sapply(data, is.ordered) & !(names(data) %in% if(length(formula) == 3) all.vars(formula[[2]]))
    if(any(ordered_cols)) {
      message("Ordered factors are transformed into integers.")
      ordered_lvls = lapply(data[, ordered_cols, drop = FALSE], levels)
      data[, ordered_cols] = sapply(data[, ordered_cols, drop = FALSE], as.integer)
    }

  }

  tmp <- stats::model.matrix(formula, data)
  X <- tmp[, -1, drop=FALSE]
  attr(X, "assign") <- attr(tmp, "assign")[-1]
  Y <- stats::model.response(stats::model.frame(formula, data))

  # model.matrix()/model.frame() drop rows containing NAs (default na.omit),
  # so X and Y may have fewer rows than the original `data`. Keep `data` in sync
  # with the observations actually used, otherwise every downstream consumer
  # (predict, permutation importance, conditional effects, ALE, out-of-bag, ...)
  # that mixes `data` with X/Y will misalign and, for losses like cross-entropy,
  # fail with a batch_size mismatch.
  if(!is.null(rownames(X)) && nrow(data) != nrow(X)) {
    data <- data[rownames(X), , drop = FALSE]
  }

  fixed_effects = NULL
  if(!is.null(fe$expr)) {
    # a term belongs to fe() iff all its variables do; labels can differ in order (Precp:Temp vs Temp:Precp)
    labels = attr(stats::terms(formula), "term.labels")
    is_fe = sapply(labels, function(l) all(all.vars(str2lang(l)) %in% fe$vars))
    n_fe = length(attr(stats::terms(stats::as.formula(paste("~", deparse1(fe$expr)))), "term.labels"))
    if(sum(is_fe) != n_fe) stop("Could not match the terms of fe() to the model matrix.")
    cols = which(is_fe[attr(X, "assign")])
    fixed_effects = c(list(cols = cols, names = colnames(X)[cols]), fe$args)
  }

  if(is.null(Specials$terms)) {
    out = list(X = X, Y = Y, formula = formula, data = data, Z = NULL, Z_terms = NULL)
  } else {
    terms = sapply(Specials$terms, as.character)

    Zlvls =
      sapply(terms, function(i) {
        if(!is.factor(data[,i])) stop("Embeddings must be passed as factor/categorical feature.")
        return(nlevels(data[,i]))
      })
    Z =
      lapply(terms, function(i) {
        return(as.integer(data[,i]))
      })
    Z = do.call(cbind, Z)
    colnames(Z) = terms
    out = list(X = X, Y = Y, formula = formula, data = data, Z = Z, Z_terms = terms, Z_args = Specials$args, Zlvls = Zlvls,
               Zlevels = lapply(stats::setNames(terms, terms), function(i) levels(data[,i])))
  }
  out$ordered_lvls = ordered_lvls
  out$old_formula = old_formula
  out$fe = fixed_effects
  return(out)
}

drop_dot = function(formula) {
  replace = function(e) {
    if(identical(e, as.name("."))) return(1)
    if(is.call(e)) for(i in seq_along(e)[-1]) e[[i]] = replace(e[[i]])
    return(e)
  }
  formula[[length(formula)]] = replace(formula[[length(formula)]])
  return(formula)
}

# Pulls the one fe(...) term out of the right-hand side: the remaining formula, the fixed-effects expression,
# its variables and the evaluated fe() settings
split_fe = function(formula) {
  walk = function(e) {
    if(is.call(e) && identical(e[[1]], as.name("(")) && length(e) == 2) return(walk(e[[2]]))
    if(is.call(e) && identical(e[[1]], as.name("-")) && length(e) == 3) {
      if(length(walk(e[[3]])$fe)) stop("fe() cannot be subtracted.")
      l = walk(e[[2]])
      return(list(rest = if(is.null(l$rest)) call("-", e[[3]]) else call("-", l$rest, e[[3]]), fe = l$fe))
    }
    if(is.call(e) && identical(e[[1]], as.name("+")) && length(e) == 3) {
      l = walk(e[[2]])
      r = walk(e[[3]])
      rest = if(is.null(l$rest)) r$rest else if(is.null(r$rest)) l$rest else call("+", l$rest, r$rest)
      return(list(rest = rest, fe = c(l$fe, r$fe)))
    }
    if(is.call(e) && (identical(e[[1]], as.name("fe")) || identical(e[[1]], quote(cito::fe)))) return(list(rest = NULL, fe = list(e)))
    return(list(rest = e, fe = NULL))
  }
  w = walk(formula[[length(formula)]])
  if(length(w$fe) == 0) return(list(formula = formula))
  if(length(w$fe) > 1) stop("Use one fe() term with all fixed effects in it, e.g. fe(Temp + Precp).")
  args = as.list(w$fe[[1]])[-1]
  unnamed = if(is.null(names(args))) rep(TRUE, length(args)) else names(args) == ""
  if(sum(unnamed) != 1) stop("fe() takes the fixed effects as its first argument, e.g. fe(Temp + Precp, lambda = 0.01).")
  formula[[length(formula)]] = if(is.null(w$rest)) 1 else w$rest
  return(list(formula = formula, expr = args[unnamed][[1]], vars = all.vars(args[unnamed][[1]]),
              args = do.call(fe, lapply(args[!unnamed], eval, envir = environment(formula)))))
}

# rows held out for validation once, before resampling, so that no replicate validates on rows it trained on
bootstrap_validation = function(validation, blocks, n) {
  if(length(validation) > 1) {
    if(any(validation > n)) stop("Validation indices mustn't exceed the number of samples.", call. = FALSE)
    return(sort(unique(validation)))
  }
  if(validation == 0) return(integer(0))
  held = if(is.null(blocks)) sample(n, round(validation * n)) else which(blocks %in% sample(unique(blocks), max(1, round(validation * length(unique(blocks))))))
  # a replicate takes validation indices only as a vector of at least two
  if(length(held) == 1) stop("validation = ", validation, " holds out one row of the bootstrapped model; use a larger fraction or at least two validation indices.", call. = FALSE)
  sort(held)
}

bootstrap_rows = function(blocks, n, held) {
  pool = setdiff(seq_len(n), held)
  if(is.null(blocks)) return(pool[sample.int(length(pool), replace = TRUE)])
  lvls = unique(blocks[pool])
  unlist(lapply(sample(lvls, length(lvls), replace = TRUE), function(lvl) intersect(which(blocks == lvl), pool)))
}

replicate_validation = function(indices, held) if(length(held)) length(indices) - length(held) + seq_along(held) else 0
