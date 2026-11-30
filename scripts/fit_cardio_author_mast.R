# Minimal faithful MAST fitting driver; target chunks are resumable.
args <- commandArgs(trailingOnly=TRUE)
proc <- args[1]; out <- args[2]; worker <- as.integer(args[3]); workers <- as.integer(args[4])
.libPaths(c(normalizePath('.external_envs/cardio_author_R_library',mustWork=FALSE),.libPaths()))
suppressPackageStartupMessages(library(MAST))
source('scripts/cardio_author_mast_helpers.R')
options(mc.cores=1)
meta <- read.delim(file.path(proc,'mast_metadata.tsv'),stringsAsFactors=FALSE)
programs <- readLines(file.path(proc,'program_ids.txt'))
con <- file(file.path(proc,'author_log2_programs.float64'),'rb')
y <- matrix(readBin(con,what='double',n=nrow(meta)*length(programs),size=8,endian='little'),ncol=nrow(meta),byrow=FALSE)
close(con);rownames(y)<-programs
targets<-read.delim(file.path(proc,'mast_targets.tsv'),stringsAsFactors=FALSE)$target
dir.create(file.path(out,'mast_chunks'),recursive=TRUE,showWarnings=FALSE)
fit_one <- function(indices,target,split) {
  d<-meta[indices,,drop=FALSE]
  condition<-factor(ifelse(d$target=='negative-control','negative-control',target))
  condition<-relevel(condition,'negative-control')
  if (sum(condition!= 'negative-control')<5 || length(unique(d$lane[condition!='negative-control']))<2) {
    return(data.frame(target=target,split=split,program_id=programs,log2FC=NA_real_,p_value=NA_real_,ci_lo=NA_real_,ci_hi=NA_real_,status='insufficient_split',n_target=sum(condition!='negative-control'),n_control=sum(condition=='negative-control')))
  }
  cd<-data.frame(wellKey=paste0('cell',seq_along(indices)),condition=condition,lane=factor(d$lane),stringsAsFactors=FALSE)
  sca<-FromMatrix(y[,indices,drop=FALSE],cData=cd,fData=data.frame(primerid=programs,row.names=programs),check_sanity=FALSE)
  z<-suppressWarnings(zlm(~condition + lane,sca,silent=TRUE,parallel=FALSE))
  target_contrast<-paste0('condition',target)
  dt<-suppressWarnings(summary(z,doLRT=target_contrast,parallel=FALSE)$datatable)
  result<-extract_mast_target(dt,target_contrast,programs)
  result$target<-target;result$split<-split;result$status<-ifelse(is.finite(result$log2FC)&is.finite(result$p_value),'ok','nonfinite_or_absent_MAST_component')
  result$n_target<-sum(condition!='negative-control');result$n_control<-sum(condition=='negative-control')
  result
}
safe_fit<-function(indices,target,split) tryCatch(fit_one(indices,target,split),error=function(e) data.frame(target=target,split=split,program_id=programs,log2FC=NA_real_,p_value=NA_real_,ci_lo=NA_real_,ci_hi=NA_real_,status=paste0('error:',conditionMessage(e)),n_target=sum(meta$target[indices]!='negative-control'),n_control=sum(meta$target[indices]=='negative-control')))
for (i in seq_along(targets)) {
  if ((i-1) %% workers != worker) next
  dest<-file.path(out,'mast_chunks',sprintf('%05d.tsv',i))
  if (file.exists(dest)) next
  target<-targets[i];idx<-which(meta$target %in% c('negative-control',target))
  results<-list(safe_fit(idx,target,'all'),safe_fit(idx[meta$lane[idx] %% 2==1],target,'odd'),safe_fit(idx[meta$lane[idx] %% 2==0],target,'even'))
  result<-do.call(rbind,results)
  temp<-paste0(dest,'.part');write.table(result,temp,sep='\t',row.names=FALSE,quote=TRUE,na='NA');file.rename(temp,dest)
  cat(format(Sys.time()),i,length(targets),target,'done\n');flush.console()
}
if (worker==0) {
  dest<-file.path(out,'control_null.tsv')
  if (!file.exists(dest)) {
    idx<-which(meta$target=='negative-control');meta$target[idx[meta$control_hash_half[idx]==1]]<-'CONTROL_HASH_HALF'
    result<-safe_fit(idx,'CONTROL_HASH_HALF','null')
    write.table(result,dest,sep='\t',row.names=FALSE,quote=TRUE,na='NA')
  }
  writeLines(capture.output(sessionInfo()),file.path(out,'R_sessionInfo.txt'))
}
