suppressMessages(library(jsonlite)); mt <- mtcars; vs <- c("drat","qsec","wt","hp"); cr <- list()
for (i in 1:3) for (j in (i+1):4) for (m in c("pearson","spearman")) { ct <- suppressWarnings(cor.test(mt[[vs[i]]], mt[[vs[j]]], method=m, exact=FALSE)); cr[[paste(m,vs[i],vs[j],sep="_")]] <- list(r=unname(ct$estimate), p=ct$p.value) }
write_json(list(corr=cr), "ref_b1b.json", digits=NA, auto_unbox=TRUE)
