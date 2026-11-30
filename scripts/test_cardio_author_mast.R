.libPaths(c(normalizePath('.external_envs/cardio_author_R_library'),.libPaths()))
suppressPackageStartupMessages(library(MAST))
source('scripts/cardio_author_mast_helpers.R')
set.seed(20261103)
y<-matrix(rexp(400),nrow=4);y[sample(length(y),80)]<-0
programs<-paste0('K60_',1:4);rownames(y)<-programs
d<-data.frame(wellKey=paste0('cell',1:100),condition=factor(rep(c('negative-control','TEST'),each=50),levels=c('negative-control','TEST')),lane=factor(rep(1:5,20)))
sca<-FromMatrix(y,cData=d,fData=data.frame(primerid=programs,row.names=programs),check_sanity=FALSE)
z<-suppressWarnings(zlm(~condition+lane,sca,silent=TRUE,parallel=FALSE))
dt<-suppressWarnings(summary(z,doLRT='conditionTEST',parallel=FALSE)$datatable)
result<-extract_mast_target(dt,'conditionTEST',programs)
stopifnot(nrow(result)==4,!anyDuplicated(result$program_id),all(is.finite(result$log2FC)),all(is.finite(result$p_value)))
f<-as.data.frame(dt);f<-f[f$component=='logFC'&f$contrast=='conditionTEST',]
stopifnot(all.equal(result$log2FC,f$coef[match(result$program_id,f$primerid)],tolerance=0)==TRUE)
cat('PASS: actual R MAST4 programs, nuisance lane contrasts excluded, one row per program\n')
