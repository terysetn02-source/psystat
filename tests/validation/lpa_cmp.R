suppressMessages({library(mclust);library(jsonlite)})
idx <- fromJSON("st_index.json"); rows <- list()
for (key in names(idx)) { sp <- strsplit(key,"|",fixed=TRUE)[[1]]; nm <- sp[1]; k <- as.integer(sp[2]); z <- as.matrix(read.csv(paste0(nm,".csv")))
 for (si in 0:(idx[[key]]-1)) { cl <- scan(sprintf("st_%s_%d_%d.csv",nm,k,si),quiet=TRUE)
  for (mod in c("EII","VII","EEI","VVI","EEE","VVV")) {
   m <- try(suppressWarnings(me(z, modelName=mod, z=unmap(cl, groups=1:k), control=emControl(tol=c(1e-12,1e-12), itmax=c(20000,20000)))), silent=TRUE)
   ll <- if (inherits(m,"try-error") || is.null(m$loglik) || !is.finite(m$loglik)) NA else m$loglik
   rows[[length(rows)+1]] <- data.frame(ds=nm,k=k,start=si,model=mod,ll=ll, npar=if(is.na(ll)) NA else nMclustParams(mod,ncol(z),k)) } } }
write.csv(do.call(rbind,rows), "mclust_me.csv", row.names=FALSE)
