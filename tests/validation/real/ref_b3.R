suppressMessages({library(lavaan);library(psych);library(GPArotation);library(jsonlite)})
R <- list()
hs <- HolzingerSwineford1939[,c(paste0("x",1:9))]; write.csv(hs,"hs.csv",row.names=FALSE)
write.csv(lavaan::Demo.growth[,c("t1","t2","t3","t4")],"demogrowth.csv",row.names=FALSE)
write.csv(PoliticalDemocracy,"polidem.csv",row.names=FALSE)
m <- 'visual =~ x1+x2+x3
textual =~ x4+x5+x6
speed =~ x7+x8+x9'
for (cfg in list(c("MLR","fiml"),c("MLR","lw"),c("ML","lw"))) { est<-cfg[1]; ms<-cfg[2]; f <- if (ms=="fiml") cfa(m,hs,estimator=est,missing="fiml") else cfa(m,hs,estimator=est)
 fm <- fitMeasures(f,"all"); pe <- parameterEstimates(f,standardized=TRUE); tag <- paste(est,ms,sep="_"); write.csv(data.frame(name=names(fm),value=as.numeric(fm)),sprintf("ref_hs_%s_fit.csv",tag),row.names=FALSE); write.csv(pe,sprintf("ref_hs_%s_pe.csv",tag),row.names=FALSE) }
mg <- 'i =~ 1*t1+1*t2+1*t3+1*t4
s =~ 0*t1+1*t2+2*t3+3*t4'
f <- growth(mg, Demo.growth, estimator="MLR", missing="fiml"); fm <- fitMeasures(f,"all"); write.csv(data.frame(name=names(fm),value=as.numeric(fm)),"ref_growth_fit.csv",row.names=FALSE); write.csv(parameterEstimates(f,standardized=TRUE),"ref_growth_pe.csv",row.names=FALSE)
# EFA on bfi (listwise)
bf <- na.omit(bfi[,1:25]); 
for (cfg in list(c("minres","oblimin"),c("ml","promax"),c("pa","varimax"),c("minres","varimax"))) { fa1 <- suppressWarnings(fa(bf,nfactors=5,fm=cfg[1],rotate=cfg[2],use="complete.obs")); L <- unclass(fa1$loadings); write.csv(data.frame(item=rownames(L),L,h2=fa1$communality),sprintf("ref_efa_%s_%s.csv",cfg[1],cfg[2]),row.names=FALSE)
 if (!is.null(fa1$Phi)) write.csv(fa1$Phi,sprintf("ref_efaphi_%s_%s.csv",cfg[1],cfg[2]),row.names=FALSE); write.csv(data.frame(ss=fa1$Vaccounted["SS loadings",]),sprintf("ref_efass_%s_%s.csv",cfg[1],cfg[2]),row.names=FALSE) }
k <- KMO(cor(bf)); b <- cortest.bartlett(cor(bf),n=nrow(bf)); R$efa_assump <- list(kmo=k$MSA, bart_chi=b$chisq, bart_df=b$df, n=nrow(bf))
write_json(R,"ref_b3.json",digits=NA,auto_unbox=TRUE); cat("ok\n")
