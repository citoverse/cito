metric_losses = list(
  auc = c("bernoulli", "binomial", "mvp"),
  logloss = c("bernoulli", "binomial", "mvp"),
  tjur = c("bernoulli", "binomial", "mvp"),
  accuracy = c("cross-entropy", "multinomial", "clogit", "bernoulli", "binomial"),
  rmse = c("gaussian", "mse", "mae", "poisson", "nbinom"),
  r2 = c("gaussian", "mse", "mae"),
  spearman = c("poisson", "nbinom")
)

# binary metrics read a binomial proportion as presence when it is at least 0.5
metric_functions = list(
  auc = function(p, y) {
    y = y >= 0.5
    n1 = sum(y)
    n0 = sum(!y)
    if(n1 == 0 || n0 == 0) return(NA_real_)
    (sum(rank(p)[y]) - n1 * (n1 + 1) / 2) / (n1 * n0)
  },
  logloss = function(p, y) {
    p = pmin(pmax(p, 1e-7), 1 - 1e-7)
    -mean(y * log(p) + (1 - y) * log(1 - p))
  },
  tjur = function(p, y) {
    y = y >= 0.5
    if(all(y) || !any(y)) return(NA_real_)
    mean(p[y]) - mean(p[!y])
  },
  accuracy = function(p, y) mean((p >= 0.5) == (y >= 0.5)),
  rmse = function(p, y) sqrt(mean((p - y)^2)),
  r2 = function(p, y) 1 - sum((y - p)^2) / sum((y - mean(y))^2),
  spearman = function(p, y) suppressWarnings(stats::cor(p, y, method = "spearman"))
)

loss_name = function(loss) {
  if(is.function(loss)) return("custom")
  if(inherits(loss, "family")) return(loss$family)
  if(tolower(loss) == "softmax") "cross-entropy" else tolower(loss)
}

# built-in names become closures over name and loss, so they survive saveRDS and reach bootstrap workers
check_metrics = function(metrics, loss) {
  checkmate::assert(checkmate::checkNull(metrics), checkmate::checkCharacter(metrics, min.len = 1, any.missing = FALSE),
                    checkmate::checkList(metrics, types = c("character", "function"), min.len = 1))
  if(is.null(metrics)) return(NULL)
  metrics = as.list(metrics)
  nm = if(is.null(names(metrics))) rep("", length(metrics)) else names(metrics)
  nm[nm == ""] = vapply(metrics[nm == ""], function(m) if(is.character(m)) m else NA_character_, character(1))
  if(anyNA(nm) || anyDuplicated(nm)) stop("Every function in 'metrics' needs a name, and the names must be unique.", call. = FALSE)
  lname = loss_name(loss)
  out = lapply(metrics, function(m) {
    if(is.function(m)) return(m)
    checkmate::assert_choice(m, names(metric_losses), .var.name = "metrics")
    if(!lname %in% metric_losses[[m]]) {
      ok = names(Filter(function(l) lname %in% l, metric_losses))
      stop(sprintf("Metric '%s' is not available for the loss '%s' (available: %s). Give a function(pred, true) instead.",
                   m, lname, if(length(ok)) paste(ok, collapse = ", ") else "none"), call. = FALSE)
    }
    builtin_metric(m, lname)
  })
  stats::setNames(out, nm)
}

builtin_metric = function(name, loss) {
  force(name)
  force(loss)
  function(pred, true) {
    if(loss %in% c("cross-entropy", "multinomial", "clogit")) {
      obs = if(ncol(true) == 1) true[, 1] else max.col(true, ties.method = "first")
      return(mean(max.col(pred, ties.method = "first") == obs))
    }
    if(loss == "binomial") {
      J = ncol(pred)
      true = true[, seq_len(J), drop = FALSE] / (true[, seq_len(J), drop = FALSE] + true[, J + seq_len(J), drop = FALSE])
    }
    vapply(seq_len(ncol(pred)), function(j) {
      ok = !is.na(true[, j])
      metric_functions[[name]](pred[ok, j], true[ok, j])
    }, numeric(1))
  }
}

# predictions on the response scale and targets of one batch, as R matrices with NA for unobserved cells
metric_batch = function(model, output, target) {
  p = if(is.list(output)) output$pred else output
  p = torch::with_no_grad(model$loss$invlink(p$detach()))
  true = matrix(as.array(target$cpu()), nrow = target$size(1))
  true[is.nan(true)] = NA
  # a response given as input is scored only where it was hidden; shown cells would make the metric optimistic
  if(is.list(output)) true[!matrix(as.array(output$hidden$cpu()), nrow = nrow(true))] = NA
  list(pred = matrix(as.array(p$cpu()), nrow = p$size(1)), true = true)
}

metric_rows = function(metrics, batches, epoch, set, responses) {
  pred = do.call(rbind, lapply(batches, function(b) b$pred))
  true = do.call(rbind, lapply(batches, function(b) b$true))
  do.call(rbind, lapply(names(metrics), function(m) {
    v = as.numeric(metrics[[m]](pred, true))
    resp = if(length(v) == length(responses)) responses else as.character(seq_along(v))
    if(length(v) == 1) data.frame(epoch = epoch, set = set, metric = m, response = "mean", value = v)
    else data.frame(epoch = epoch, set = set, metric = m, response = c(resp, "mean"), value = c(v, mean(v, na.rm = TRUE)))
  }))
}

metric_text = function(metrics, epoch, sep = ": ") {
  if(is.null(metrics)) return("")
  m = metrics[metrics$epoch == epoch & metrics$response == "mean", , drop = FALSE]
  if(nrow(m) == 0) return("")
  paste0(", ", paste0(m$set, " ", m$metric, sep, sprintf("%.3f", m$value), collapse = ", "))
}

print_metrics = function(metrics, epoch) {
  if(is.null(metrics)) return(invisible(NULL))
  cat("Metrics at epoch ", epoch, sub("^, ", ": ", metric_text(metrics, epoch, " ")), "\n", sep = "")
}

# the epoch whose weights the model uses: the best one is chosen on the validation loss if there is one, as in train_model()
used_epoch = function(model) {
  l = model$losses
  if(model$use_model_epoch != "best") return(max(which(!is.na(l$train_l))))
  which.min(if(all(is.na(l$valid_l))) l$train_l else l$valid_l)
}

# redrawn every epoch: base graphics cannot go back to the loss panel of a layout and extend it
visualize_with_metrics = function(model, epoch, main) {
  old = graphics::par(mfrow = c(1, 2))
  on.exit(graphics::par(old))
  visualize.training(model$losses, epoch, main = main, new = TRUE, baseline = model$training_properties$baseloss)
  m = model$metrics[model$metrics$response == "mean", , drop = FALSE]
  keys = unique(m[c("set", "metric")])
  ylim = suppressWarnings(range(m$value, finite = TRUE))
  if(!all(is.finite(ylim))) ylim = c(0, 1)
  graphics::plot(c(), c(), xlim = c(1, nrow(model$losses)), ylim = ylim, main = "Metrics", xlab = "epoch", ylab = "metric", las = 1)
  for(i in seq_len(nrow(keys))) {
    k = m[m$set == keys$set[i] & m$metric == keys$metric[i], ]
    graphics::lines(k$epoch, k$value, type = "b", pch = 19, col = i, lty = if(keys$set[i] == "valid") 1 else 2)
  }
  graphics::legend("topright", legend = paste(keys$set, keys$metric), col = seq_len(nrow(keys)),
                   lty = ifelse(keys$set == "valid", 1, 2), cex = 0.8, bty = "n")
}
