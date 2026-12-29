# lavaan references for ordinal CFA (WLSMV) and multi-group CFA. Run in this folder: Rscript ref_cfa_ordinal_groups.R
library(lavaan); library(jsonlite)
pe <- function(f) { p <- parameterEstimates(f, standardized = TRUE); as.data.frame(p[, intersect(c("lhs","op","rhs","group","est","se","std.all"), names(p))]) }
fm <- function(f) as.list(unclass(fitMeasures(f)))
out <- list(version = as.character(packageVersion("lavaan")))

bfi <- read.csv("bfi25.csv")
items <- c("A2","A3","A4","A5","E1","E2","E3","E4")
m <- "Agree =~ A2 + A3 + A4 + A5\nExtra =~ E1 + E2 + E3 + E4"
f <- cfa(m, data = bfi[, items], ordered = items, estimator = "WLSMV")
out$ord <- list(fit = fm(f), pe = pe(f), n = nobs(f), polychoric = unclass(lavInspect(f, "sampstat")$cov))
bin <- as.data.frame(lapply(bfi[, items], function(x) as.integer(x > 3)))
f <- cfa(m, data = bin, ordered = items, estimator = "WLSMV")
out$binary <- list(fit = fm(f), pe = pe(f), n = nobs(f))

hs <- read.csv("hs.csv"); if (is.null(hs$school)) hs$school <- lavaan::HolzingerSwineford1939$school
write.csv(hs[, c("school", paste0("x", 1:9))], "hs_school.csv", row.names = FALSE)
m <- "visual =~ x1 + x2 + x3\ntextual =~ x4 + x5 + x6\nspeed =~ x7 + x8 + x9"
eq <- list(configural = "", metric = "loadings", scalar = c("loadings","intercepts"), strict = c("loadings","intercepts","residuals"))
hsna <- hs; hsna$x2[seq(3, 301, 11)] <- NA; hsna$x7[seq(5, 301, 17)] <- NA
for (set in c("ML","MLR","FIML")) {
  d <- if (set == "FIML") hsna else hs
  fits <- lapply(eq, function(e) cfa(m, data = d, group = "school", group.equal = e, estimator = if (set == "ML") "ML" else "MLR",
                                     missing = if (set == "FIML") "fiml" else "listwise", group.label = c("Grant-White","Pasteur")))
  l <- if (set == "ML") lavTestLRT(fits[[1]], fits[[2]], fits[[3]], fits[[4]]) else
       lavTestLRT(fits[[1]], fits[[2]], fits[[3]], fits[[4]], method = "satorra.bentler.2001")
  out[[paste0("mg_", set)]] <- list(fits = lapply(fits, fm), pe = lapply(fits, pe), lrt = as.data.frame(l))
}
write_json(out, "ref_cfa_ordinal_groups.json", digits = 10, auto_unbox = TRUE, na = "null")
