#!/usr/bin/env Rscript
# S4 cross-check from the locked S3 FFDM tables. Base R only.
# run.py checks local input hashes before invoking this script.
# Only pair and higher-level aggregates are written, in a fresh scratch directory.
options(warn = 2L, digits = 17L)
args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(args) == 2L)
src <- normalizePath(file.path(args[1], "private"), mustWork = TRUE)
out <- normalizePath(args[2], mustWork = TRUE)
stopifnot(dir.exists(src), dir.exists(out), length(list.files(out, all.files = TRUE, no.. = TRUE)) == 0L)
tol <- 1e-8
load_table <- function(name, fields) {
    x <- read.csv(file.path(src, paste0(name, ".csv")), stringsAsFactors = FALSE)
    stopifnot(identical(names(x), fields))
    x
}

# Within each tied score block the selected fraction is the fraction of
# positions in the block's inclusive rank interval that fit in positions 1:K.
select <- function(keys, first_yes, second_yes, first_score) {
    n <- length(keys)
    f <- first_yes
    a <- !f & second_yes
    K <- sum(a)
    b <- numeric(n)
    edge <- logical(n)
    m <- r <- 0L
    if (K > 0L) {
        ranks <- -first_score[!f]
        lo <- rank(ranks, ties.method = "min")
        hi <- rank(ranks, ties.method = "max")
        b[!f] <- pmax(0, pmin(hi, K) - lo + 1) / (hi - lo + 1)
        edge[!f] <- lo <= K & hi >= K
        m <- sum(edge)
        r <- K - sum(hi < K)
        stopifnot(m >= r, r > 0, all(b[edge] == r / m))
    }
    stopifnot(all(b >= 0 & b <= 1), abs(sum(b) - K) <= tol,
              all(!a[f]), all(b[f] == 0), identical(f | a, f | second_yes))
    list(key = keys, f = f, a = a, b = b, edge = edge,
         n = n, N = sum(!f), K = K, m = m, r = r)
}

# Synthetic boundary checks use no outcome information.
dummy <- function(f, s, x) select(seq_along(x), as.logical(f), as.logical(s), x)
stopifnot(identical(dummy(c(1,0,0,0), c(0,0,0,1), c(201,9,9,0))$b,
                    c(0,0.5,0.5,0)),
          dummy(c(1,1), c(1,0), c(110,NA))$K == 0,
          dummy(c(0,0), c(0,0), c(0,0))$m == 0,
          all(dummy(c(0,0), c(1,1), c(0,0))$b == 1))

dec <- load_table("decisions", c("arm","reader_panel","source_case_group","reader_key",
                                 "case_key","recall_source","score"))
elig <- load_table("eligibility", c("arm","case_key"))
main <- "screeningLowP"
other <- c("screeningMedP","screeningHighP","challengeMedP","challengeHighP")
stopifnot(nrow(dec) == 10183L, setequal(unique(dec$arm), c(main, other)),
          !anyNA(elig), !anyDuplicated(elig),
          !anyNA(dec[names(dec) != "score"]),
          !anyDuplicated(dec[c("arm","reader_key","case_key")]),
          all(dec$recall_source %in% 1:2),
          all(dec$score[dec$recall_source == 2] %in% 0:100),
          all(dec$score[dec$recall_source == 1] %in% c(101:201, NA)))
dec$source_case_group <- NULL

# Match within assigned panels, then intersect actual FFDM observations.
build <- function(scenario) {
    arm <- if (scenario %in% other) scenario else main
    eligible <- elig$case_key[elig$arm == arm]
    x <- dec[dec$arm == arm & dec$case_key %in% eligible, ]
    stopifnot(length(unique(x$reader_key)) == 20L, setequal(x$reader_panel, 1:4))
    ans <- list()
    for (g in 1:4) {
        p <- x[x$reader_panel == g, ]
        readers <- sort(unique(p$reader_key), method = "radix")
        stopifnot(length(readers) == 5L)
        if (scenario == "complete") {
            counts <- table(p$case_key)
            p <- p[as.character(p$case_key) %in% names(counts)[counts == length(readers)], ]
        }
        if (scenario == "nozero")
            p <- p[!(p$recall_source == 2 & p$score == 0), ]
        if (scenario == "noupper")
            p <- p[!(p$recall_source == 1 & (is.na(p$score) | p$score == 201)), ]
        by_reader <- split(p, p$reader_key)
        for (ij in combn(readers, 2, simplify = FALSE)) {
            d <- by_reader[[ij[1]]]
            e <- by_reader[[ij[2]]]
            keys <- sort(intersect(d$case_key, e$case_key))
            if (!length(keys)) next
            d <- d[match(keys, d$case_key), ]
            e <- e[match(keys, e$case_key), ]
            u <- select(keys, d$recall_source == 1, e$recall_source == 1, d$score)
            v <- select(keys, e$recall_source == 1, d$recall_source == 1, e$score)
            stopifnot(identical(u$f | u$a, v$f | v$a))
            ans[[length(ans) + 1L]] <- c(list(panel = g, i = ij[1], j = ij[2]), u)
            ans[[length(ans) + 1L]] <- c(list(panel = g, i = ij[2], j = ij[1]), v)
        }
    }
    ans
}
plans <- c("main","complete","nozero","noupper",other)
locked <- setNames(lapply(plans, build), plans)
locked$ref365 <- locked$main
stopifnot(all(lengths(locked) == 80L), identical(locked$main, locked$nozero))
lockBinding("locked", environment())
rm(dec, elig)

# Joined only after constructing all nine scenarios. Both horizons are
# complete in this archive, so the 455-day counterpart of ref365 is main.
ref <- load_table("reference", c("case_key","cancer455","cancer365"))
stopifnot(!anyDuplicated(ref$case_key), !anyNA(ref),
          all(ref$cancer455 %in% 0:1), all(ref$cancer365 %in% 0:1))
score <- function(scenario) {
    Y <- if (scenario == "ref365") ref$cancer365 else ref$cancer455
    A <- B <- integer()
    kept <- readers <- list()
    rows <- list()
    for (x in locked[[scenario]]) {
        y <- Y[match(x$key, ref$case_key)] == 1
        stopifnot(!anyNA(y))
        C <- sum(y)
        first <- sum(x$f & y)
        addA <- sum(x$a & y)
        addB <- sum(x$b[y])
        shared <- sum(x$b[y & x$a])
        shared0 <- sum(x$b[!y & x$a])
        edgeC <- sum(x$edge & y)
        prior <- sum(!x$edge & x$b == 1 & y)
        bMin <- prior + max(0L, x$r - x$m + edgeC)
        bMax <- prior + min(x$r, edgeC)
        stopifnot(bMin <= addB + tol, bMax >= addB - tol,
                  abs(addA - addB + sum(x$a[!y]) - sum(x$b[!y])) <= tol,
                  abs(addB - prior - x$r * edgeC / max(1, x$m)) <= tol)
        d <- low <- high <- NA_real_
        if (C > 0L) {
            kept[[length(kept) + 1L]] <- x$key
            readers[[length(readers) + 1L]] <- c(x$i, x$j)
            A <- union(A, x$key[y & x$a > x$b])
            B <- union(B, x$key[y & x$b > x$a])
            d <- 100 * (mean((x$f | x$a)[y]) - mean((x$f + x$b)[y]))
            low <- 100 * (addA - bMax) / C
            high <- 100 * (addA - bMin) / C
            stopifnot(abs(d - 100 * (addA - addB) / C) <= tol,
                      low <= d + tol, high >= d - tol)
        }
        rows[[length(rows) + 1L]] <- data.frame(
            scenario = scenario, panel = x$panel, i = x$i, j = x$j, n = x$n,
            C = C, N = x$N, K = x$K, m = x$m, r = x$r, c = edgeC,
            first_cancer = first, a_cancer = addA, b_cancer = addB,
            both_cancer = shared, both_noncancer = shared0, d = d, low = low, high = high)
    }
    pairs <- do.call(rbind, rows)
    stopifnot(!anyDuplicated(pairs[c("panel","i","j")]))
    stats <- data.frame(scenario = scenario,
                        cases = length(unique(unlist(kept))),
                        readers = length(unique(unlist(readers))),
                        pairs = sum(pairs$C > 0), D = length(union(A, B)),
                        D_A = length(A), D_B = length(B),
                        delta = if (length(kept)) mean(pairs$d[pairs$C > 0]) else NA_real_)
    list(pairs = pairs, stats = stats)
}
res <- lapply(names(locked), score)
pairs <- do.call(rbind, lapply(res, "[[", "pairs"))
stats <- do.call(rbind, lapply(res, "[[", "stats"))
primary <- pairs[pairs$scenario == "main" & pairs$C > 0, ]
stopifnot(nrow(primary) == 80L, sum(primary$n) == 13792L, sum(primary$C) == 1460L)
without <- function(kind, ids) {
    do.call(rbind, lapply(ids, function(id) {
        keep <- if (kind == "panel") primary$panel != id else primary$i != id & primary$j != id
        data.frame(kind = kind, id = as.character(id),
                   delta = if (any(keep)) mean(primary$d[keep]) else NA_real_)
    }))
}
influence <- rbind(without("reader", sort(unique(c(primary$i, primary$j)))),
                   without("panel", sort(unique(primary$panel))))
stopifnot(nrow(influence) == 24L)
write.csv(pairs, file.path(out, "pairs.csv"), row.names = FALSE, na = "")
write.csv(stats, file.path(out, "summary.csv"), row.names = FALSE, na = "")
write.csv(influence, file.path(out, "influence.csv"), row.names = FALSE, na = "")
