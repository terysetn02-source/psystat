suppressMessages({library(jsonlite);library(forecast);library(mclust);library(qgraph);library(psych)})
R <- list()
# CATPCA: USArrests numeric
us <- USArrests; write.csv(us,"usarrests.csv",row.names=FALSE); p <- prcomp(us,scale.=TRUE)
R$pca_us <- list(eig=p$sdev^2, load1=abs(as.numeric(p$rotation[,1]*p$sdev[1])), load2=abs(as.numeric(p$rotation[,2]*p$sdev[2])))
# Forecast: WWWusage and Nile
for (nm in c("WWWusage","Nile")) { x <- get(nm); write.csv(data.frame(t=seq_along(x), y=as.numeric(x)), paste0(tolower(nm),".csv"), row.names=FALSE)
  f <- ets(x, model="AAN", damped=FALSE); fc <- forecast(f, 6, level=95); acc <- accuracy(f)
  R[[paste0("ets_",nm)]] <- list(alpha=unname(f$par["alpha"]), beta=unname(f$par["beta"]), fc=as.numeric(fc$mean), lo=as.numeric(fc$lower), hi=as.numeric(fc$upper), rmse=unname(acc[,"RMSE"]), mae=unname(acc[,"MAE"]), mase=unname(acc[,"MASE"]), lb_p=Box.test(residuals(f),lag=10,type="Ljung-Box")$p.value) }
# LPA datasets
write.csv(scale(iris[,1:4]),"iris_z.csv",row.names=FALSE); bn <- banknote; write.csv(scale(bn[,-1]),"banknote_z.csv",row.names=FALSE)
mods <- c("EII","VII","EEI","VVI","EEE","VVV")
for (nm in c("iris","banknote")) { z <- as.matrix(read.csv(paste0(nm,"_z.csv"))); b <- mclustBIC(z,G=2:5,modelNames=mods,verbose=FALSE); m <- as.data.frame(unclass(b)); m$k <- 2:5; R[[paste0("bic_",nm)]] <- m }
# SNA bfi
bf <- na.omit(bfi[,1:25]); write.csv(bf,"bfi25_complete.csv",row.names=FALSE); Rr <- cor(bf)
for (g in c(0.5)) { W <- EBICglasso(Rr,n=nrow(bf),gamma=g,returnAllResults=TRUE); w <- W$optnet; diag(w) <- 0; write.table(w,sprintf("r_bfi_ebic_%s.csv",g),sep=",",row.names=FALSE,col.names=FALSE); R$sna <- list(lambda=W$lambda[which.min(W$ebic)], nedges=sum(w[upper.tri(w)]!=0)) }
Pi <- solve(Rr); pc <- -Pi/sqrt(outer(diag(Pi),diag(Pi))); diag(pc) <- 0; write.table(pc,"r_bfi_pcor.csv",sep=",",row.names=FALSE,col.names=FALSE)
write_json(R,"ref_b2h.json",digits=NA,auto_unbox=TRUE); cat("ok\n")
